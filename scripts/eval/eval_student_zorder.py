#!/usr/bin/env python3
"""Table 2c & Figure 1c: Volumetric craniocaudal z-order interventions on the 3D student.

Evaluates the distilled 3D student under four test-time z-axis order conditions
(native, reversed, 8-block permuted, and randomly shuffled slices) on the same
CT volumes and reports.

Usage:
    python scripts/eval/eval_student_zorder.py \
        --teacher-config configs/stage1/dinov2_cont20.yaml \
        --teacher-checkpoint runs/stage1/dinov2_cont2/best.pt \
        --student-checkpoint runs/stage2/dinov2_global/best.pt \
        --mlarray-root data/ct_rate_mlarray \
        --out outputs/student_zorder.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from mlarray import MLArray
from torch.amp import autocast
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate_report import build_clip_ct_rate_loaders
from any2primus.data.resample import (
    center_crop_or_pad,
    normalize_image_intensity,
    resample_to_target_spacing,
)
from any2primus.data.transforms import norm_for_backbone
from any2primus.model.clip import PrimusGlobalCLIP
from any2primus.utils import compute_retrieval_metrics, format_retrieval_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_teacher_resolution import embed_native, embed_text
from precompute_teacher_targets import build_clip, preprocess_raw_ct_slices



def zorder_permutation(d: int, mode: str, n_blocks: int, seed: int) -> np.ndarray:
    """Return an index array of length d realising the named z-axis condition."""
    idx = np.arange(d)
    if mode == "native":
        return idx
    if mode == "reversed":
        return idx[::-1].copy()
    if mode == "shuffled":
        rng = np.random.default_rng(seed)
        return rng.permutation(d)
    if mode == "blocked":
        rng = np.random.default_rng(seed)
        bounds = np.linspace(0, d, n_blocks + 1, dtype=int)
        chunks = [idx[bounds[i]:bounds[i + 1]] for i in range(n_blocks)]
        order = rng.permutation(n_blocks)
        return np.concatenate([chunks[i] for i in order])
    raise ValueError(mode)


class Resample2mmVolumes(torch.utils.data.Dataset):
    """Rebuilds the winning student arm's input volume from raw .mla: 2mm
    isotropic resample -> center-crop/pad to `crop_size` -> HU clip -> linear
    rescale (bit-exact reuse of scripts/resample_student_volumes.py's recipe;
    that cache was deleted from $DATA_DIR after feature extraction, so this
    rebuilds it on the fly -- same approach already used for the E3 zero-shot
    eval). `zmode` permutes the resampled D axis before crop/pad."""

    def __init__(self, imgs_dir, files, target_spacing, crop_size, hu_clip, norm_range,
                 zmode: str, n_blocks: int, seed: int):
        self.imgs_dir = Path(imgs_dir)
        self.files = files
        self.target_spacing = target_spacing
        self.crop_size = crop_size
        self.hu_min, self.hu_max = hu_clip
        self.norm_range = norm_range
        self.zmode = zmode
        self.n_blocks = n_blocks
        self.seed = seed

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.imgs_dir / self.files[idx]
        try:
            mla = MLArray.load(str(path))
            volume = mla.to_numpy().astype(np.float32)      # (H, W, D), raw HU
            volume = volume.transpose(2, 0, 1)               # -> (D, H, W)
            spacing = list(mla.spacing)
            spacing = [spacing[2], spacing[0], spacing[1]]    # (H,W,D)->(D,H,W)
            resampled = resample_to_target_spacing(volume, spacing, self.target_spacing)
            perm = zorder_permutation(resampled.shape[0], self.zmode, self.n_blocks, self.seed)
            resampled = resampled[perm]
            cropped = center_crop_or_pad(resampled, self.crop_size, self.hu_min)
            normed = normalize_image_intensity(
                cropped, clip_range=(self.hu_min, self.hu_max), norm_range=self.norm_range)
            ok = True
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] resample failed on {self.files[idx]}: {e}", flush=True)
            normed = np.zeros(self.crop_size, dtype=np.float32)
            ok = False
        return idx, torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float32)), ok


def _identity_collate(batch):
    return batch[0]


@torch.no_grad()
def embed_student(model, files, imgs_dir, target_spacing, crop_size, hu_clip, norm_range,
                   zmode, n_blocks, seed, device, batch_size, num_workers,
                   cache_path: Path | None = None):
    """Resumable per-CONDITION cache: if `cache_path` already holds a complete
    result for this zmode, skip recomputation entirely. Each condition on the
    full 1,516-volume pool costs ~10-30 CPU-bound minutes (SimpleITK resample
    over NFS); losing all 4 conditions to one crash near the end of the run
    (observed: a silent SIGKILL 85% through the LAST of 4 conditions, no
    Python traceback -- consistent with a system-level OOM, not a CUDA one)
    is exactly the failure this guards against."""
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        print(f"  [{zmode}] loaded cached embeddings from {cache_path}", flush=True)
        return torch.from_numpy(cached["embs"]), cached["ok_mask"]

    ds = Resample2mmVolumes(imgs_dir, files, target_spacing, crop_size, hu_clip, norm_range,
                            zmode, n_blocks, seed)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=1, shuffle=False, num_workers=num_workers, collate_fn=_identity_collate)
    N = len(files)
    embs = np.zeros((N, model.proj_dim), dtype=np.float32)
    ok_mask = np.zeros((N,), dtype=bool)
    buf_idx, buf_vol = [], []

    def flush():
        if not buf_idx:
            return
        x = torch.stack(buf_vol, 0).unsqueeze(1).to(device)  # (B, 1, D, H, W)
        with autocast("cuda"):
            emb = model.encode_image(x)
        for j, i in enumerate(buf_idx):
            embs[i] = emb[j].float().cpu().numpy()
        buf_idx.clear()
        buf_vol.clear()

    for idx, vol, ok in tqdm(loader, total=N, desc=f"student[{zmode}]"):
        if ok:
            buf_idx.append(idx)
            buf_vol.append(vol)
            ok_mask[idx] = True
        if len(buf_idx) >= batch_size:
            flush()
    flush()
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp.npz")
        np.savez(tmp, embs=embs, ok_mask=ok_mask)
        tmp.rename(cache_path)  # atomic: a kill mid-savez never leaves a corrupt "complete" file
        print(f"  [{zmode}] cached embeddings -> {cache_path}", flush=True)
    return torch.from_numpy(embs), ok_mask


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-config", required=True)
    ap.add_argument("--teacher-checkpoint", required=True)
    ap.add_argument("--student-checkpoint", required=True)
    ap.add_argument("--mlarray-root", required=True)
    ap.add_argument("--target-spacing", default="2.0,2.0,2.0")
    ap.add_argument("--crop-size", default="160,160,160")
    ap.add_argument("--hu-clip", default="-1000,200")
    ap.add_argument("--norm-range", default="-1,1")
    ap.add_argument("--n-blocks", type=int, default=8,
                    help="number of contiguous chunks for the 'blocked' condition")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="'test' (default): official upstream valid partition, safe "
                         "across clusters -- see eval_teacher_isotropic_resample.py's "
                         "module docstring for why 'val' is unsafe here.")
    ap.add_argument("--also-teacher", action="store_true",
                    help="also feed each z-permutation through the TEACHER "
                         "(sanity check of the provable invariance in F2; slow, off "
                         "by default since the result is a mathematical certainty)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.teacher_config) as f:
        tcfg = yaml.safe_load(f)
    ds_cfg = dict(tcfg["dataset"])
    ds_cfg["root_dir"] = args.mlarray_root
    if args.max_samples is not None:
        ds_cfg["max_val_samples"] = args.max_samples
    img_size = ds_cfg["img_size"]
    num_slices = ds_cfg["num_slices"]
    target_spacing = tuple(float(s) for s in args.target_spacing.split(","))
    crop_size = tuple(int(s) for s in args.crop_size.split(","))
    hu_clip = tuple(float(s) for s in args.hu_clip.split(","))
    norm_range = tuple(float(s) for s in args.norm_range.split(","))

    device = torch.device("cuda")
    torch.backends.cudnn.enabled = False

    print("Building teacher + text embeddings for the eval pool...", flush=True)
    teacher = build_clip(tcfg, args.teacher_checkpoint, device)
    loaders = build_clip_ct_rate_loaders(
        mlarray_root=ds_cfg["root_dir"], batch_size=args.batch_size, num_slices=num_slices,
        img_size=img_size, num_workers=args.num_workers, hu_preset=ds_cfg.get("hu_preset", "lung"),
        max_train_samples=0, max_val_samples=ds_cfg.get("max_val_samples"),
        text_field=ds_cfg.get("text_field", "findings_impression"), img_augment=False,
        text_augment=False, distributed=False, scan_texts=ds_cfg.get("scan_texts", True),
        cache_dir=None, gpu_preprocess=True, include_test=True,
    )
    _, val_loader, test_loader = loaders
    eval_loader = test_loader if args.split == "test" else val_loader
    files = list(eval_loader.dataset.files)
    N = len(files)
    print(f"'{args.split}' pool: {N} volumes", flush=True)

    teacher_norm = ds_cfg.get("normalization") or norm_for_backbone(
        tcfg["model"].get("backbone_name", "")
    )
    hu_preset = ds_cfg.get("hu_preset", "multi")
    native_embs, texts = embed_native(
        teacher, eval_loader, device, img_size, hu_preset=hu_preset, normalization=teacher_norm
    )
    assert len(texts) == N
    txt_embs = embed_text(teacher, texts, device)
    print(format_retrieval_table(
        compute_retrieval_metrics(native_embs, txt_embs),
        title="teacher, native slice sampling (sanity check)"), flush=True)

    print("Building student (bare Primus image encoder, no text tower needed --"
          " scoring against the teacher's own text embeddings)...", flush=True)
    student, meta = PrimusGlobalCLIP.from_distilled_checkpoint(
        args.student_checkpoint, input_shape=crop_size)
    student = student.to(device).eval()
    print(f"  loaded student ({meta})", flush=True)

    conditions = ["native", "reversed", "blocked", "shuffled"]
    results = {"split": args.split, "n_volumes": N, "n_blocks": args.n_blocks,
              "seed": args.seed, "student": {}, "teacher": {}}

    cache_dir = Path(args.out).parent / "embed_cache"
    for zmode in conditions:
        s_embs, ok_mask = embed_student(
            student, files, eval_loader.dataset.imgs_dir, target_spacing, crop_size, hu_clip,
            norm_range, zmode, args.n_blocks, args.seed, device, args.batch_size, args.num_workers,
            cache_path=cache_dir / f"student_{zmode}.npz")
        keep = np.where(ok_mask)[0]
        m = compute_retrieval_metrics(s_embs[keep], txt_embs[keep])
        results["student"][zmode] = m
        print(format_retrieval_table(m, title=f"STUDENT, z-order = {zmode}"), flush=True)

    if args.also_teacher:
        for zmode in conditions:
            ds = Resample2mmVolumes(eval_loader.dataset.imgs_dir, files, target_spacing,
                                    crop_size, hu_clip, norm_range, zmode, args.n_blocks, args.seed)
            # Teacher slices its OWN 96 index-linspace positions straight from the
            # permuted D axis, at native resolution -- reuse the raw (unnormalised)
            # array before HU-clip, so the teacher windows the same raw HU it always
            # would. Cheap: re-run resample+permutation without the norm step.
            embs = []
            for i in tqdm(range(N), desc=f"teacher[{zmode}]"):
                mla = MLArray.load(str(eval_loader.dataset.imgs_dir / files[i]))
                vol = mla.to_numpy().astype(np.float32).transpose(2, 0, 1)
                spacing = list(mla.spacing); spacing = [spacing[2], spacing[0], spacing[1]]
                resampled = resample_to_target_spacing(vol, spacing, [1.0, 1.0, 1.0])
                perm = zorder_permutation(resampled.shape[0], zmode, args.n_blocks, args.seed)
                resampled = resampled[perm]
                sel = np.linspace(0, resampled.shape[0] - 1, num_slices, dtype=int)
                raw = torch.from_numpy(np.ascontiguousarray(resampled[sel], dtype=np.float32))
                x = preprocess_raw_ct_slices(
                    raw[None].to(device), img_size, hu_preset, teacher_norm
                )
                with torch.no_grad(), autocast("cuda"):
                    emb = teacher.encode_image(x)
                embs.append(emb.float().cpu())
            t_embs = torch.cat(embs, 0)
            m = compute_retrieval_metrics(t_embs, txt_embs)
            results["teacher"][zmode] = m
            print(format_retrieval_table(m, title=f"TEACHER (sanity), z-order = {zmode}"),
                  flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}", flush=True)
    print("\nSUMMARY (student mean_R@1 per condition):")
    for zmode in conditions:
        print(f"  {zmode:<10s} {results['student'][zmode]['mean_R@1']:.3f}")


if __name__ == "__main__":
    main()
