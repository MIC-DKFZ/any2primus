#!/usr/bin/env python3
"""Table 2b: Evaluate the Stage 1 2D slice teacher on native 1-mm vs student 2-mm input.

Usage:
    python scripts/eval/eval_teacher_resolution.py \
        --config configs/stage1/dinov2_cont20.yaml \
        --checkpoint runs/stage1/dinov2_cont2/best.pt \
        --mlarray-root data/ct_rate_mlarray \
        --out outputs/teacher_resolution.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from mlarray import MLArray
from torch.amp import autocast
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate_report import build_clip_ct_rate_loaders
from any2primus.data.resample import resample_to_target_spacing
from any2primus.data.transforms import norm_for_backbone
from any2primus.utils import compute_retrieval_metrics, format_retrieval_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
from precompute_teacher_targets import build_clip, preprocess_raw_ct_slices



class IsotropicRawSlices(torch.utils.data.Dataset):
    """Reads the SAME files (SAME order) as the teacher's own val split, but
    resamples each whole volume to `target_spacing` mm isotropic BEFORE
    index-linspace-sampling `num_slices` axial slices -- everything downstream
    (windowing, resize, model) is byte-identical to the native path."""

    def __init__(self, imgs_dir, files, target_spacing, num_slices):
        self.imgs_dir = Path(imgs_dir)
        self.files = files
        self.target_spacing = target_spacing
        self.num_slices = num_slices

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.imgs_dir / self.files[idx]
        try:
            mla = MLArray.load(str(path))
            volume = mla.to_numpy().astype(np.float32)      # (H, W, D), raw HU
            volume = volume.transpose(2, 0, 1)               # -> (D, H, W)
            spacing = list(mla.spacing)                      # matches to_numpy()'s own axis order
            spacing = [spacing[2], spacing[0], spacing[1]]   # (H,W,D)->(D,H,W), same convention as
                                                              # scripts/resample_student_volumes.py
            resampled = resample_to_target_spacing(volume, spacing, self.target_spacing)
            d = resampled.shape[0]
            sel = np.linspace(0, d - 1, self.num_slices, dtype=int)
            raw = np.ascontiguousarray(resampled[sel], dtype=np.float32)
            ok = True
        except Exception as e:  # noqa: BLE001
            print(f"  [warn] isotropic resample failed on {self.files[idx]}: {e}", flush=True)
            raw = np.zeros((self.num_slices, 4, 4), dtype=np.float32)
            ok = False
        return idx, torch.from_numpy(raw), ok


def _identity_collate(batch):
    return batch[0]  # batch_size=1 always; DataLoader just gives worker parallelism


@torch.no_grad()
def embed_native(model, eval_loader, device, img_size, hu_preset="multi", normalization=None):
    """Recompute the teacher's OWN native-sampling embeddings (sanity check
    against the documented ~20.75 reference) and collect matched report
    texts, in the SAME deterministic file order `eval_loader.dataset.files`
    uses -- the order the isotropic pass below reuses verbatim."""
    embs, texts = [], []
    for x, batch_texts in tqdm(eval_loader, desc="native (sanity check)"):
        # Native CT in-plane H/W varies across volumes (clip_collate keeps raw
        # slices as a list, not a stacked tensor, for exactly this reason);
        # preserve the established per-volume-resize pattern from
        # precompute_clip.py's own --gpu-preprocess path.
        x = torch.cat(
            [
                preprocess_raw_ct_slices(
                    raw[None].to(device), img_size, hu_preset, normalization
                )
                for raw in x
            ],
            dim=0,
        )
        with autocast("cuda"):
            emb = model.encode_image(x)
        embs.append(emb.float().cpu())
        texts.extend(batch_texts)
    return torch.cat(embs, 0), texts


@torch.no_grad()
def embed_text(model, texts, device, batch_size=32):
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        enc = model.text_tower.tokenize(chunk)
        ids = enc["input_ids"].to(device)
        am = enc["attention_mask"].to(device)
        with autocast("cuda"):
            emb = model.encode_text(ids, am)
        embs.append(emb.float().cpu())
    return torch.cat(embs, 0)


@torch.no_grad()
def embed_isotropic(model, files, imgs_dir, target_spacing, num_slices, device, img_size,
                     num_workers, out_path, hu_preset="multi", normalization=None):
    """Resumable: `out_path` accumulates one row per file; a walltime kill and
    resubmit of the identical command skips every already-attempted row."""
    N = len(files)
    embs = np.zeros((N, model.proj_dim), dtype=np.float32)
    done = np.zeros((N,), dtype=bool)
    if out_path.exists():
        prev = np.load(out_path)
        n_prev = len(prev["done"])
        embs[:n_prev] = prev["embs"][:n_prev]
        done[:n_prev] = prev["done"][:n_prev]
        print(f"resume: {int(done.sum())}/{N} isotropic embeddings already computed "
              f"(from {out_path})", flush=True)

    remaining = [i for i in range(N) if not done[i]]
    if remaining:
        ds = IsotropicRawSlices(imgs_dir, files, target_spacing, num_slices)
        sub = torch.utils.data.Subset(ds, remaining)
        loader = torch.utils.data.DataLoader(
            sub, batch_size=1, shuffle=False, num_workers=num_workers,
            collate_fn=_identity_collate,
        )
        last_save = time.time()
        for idx, raw, ok in tqdm(loader, total=len(remaining), desc="isotropic"):
            if ok:
                x = preprocess_raw_ct_slices(
                    raw.unsqueeze(0).to(device), img_size, hu_preset, normalization
                )
                with autocast("cuda"):
                    emb = model.encode_image(x)
                embs[idx] = emb.squeeze(0).float().cpu().numpy()
            done[idx] = True  # mark attempted either way; failed rows keep an
                               # all-zero embedding and are excluded below
            if time.time() - last_save > 60:
                np.savez(out_path, embs=embs, done=done)
                last_save = time.time()
        np.savez(out_path, embs=embs, done=done)
    return torch.from_numpy(embs), done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="the TEACHER's own training config (backbone/dataset params)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--mlarray-root", required=True,
                    help="override dataset.root_dir -- the checkpoint's own saved config "
                         "usually points at a different cluster's filesystem path")
    ap.add_argument("--target-spacing", default="2.0,2.0,2.0",
                    help="D,H,W isotropic mm spacing (matches the winning student arm)")
    ap.add_argument("--num-slices", type=int, default=None,
                    help="default: the teacher's own training num_slices (96)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=None,
                    help="debug/smoke: cap the eval pool size (before text-dedup)")
    ap.add_argument("--split", default="test", choices=["test", "val"],
                    help="'test' (default): official upstream CT-RATE valid partition, "
                         "safe across clusters. 'val': train_clip.py's own patient-held-out "
                         "pool -- diagnostic only, see module docstring for why it disagreed "
                         "with the documented 20.745 reference on this cluster.")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--isotropic-cache", default=None,
                    help="resumable .npz for isotropic embeddings; "
                         "default: alongside --out")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ds_cfg = dict(cfg["dataset"])
    ds_cfg["root_dir"] = args.mlarray_root
    if args.max_samples is not None:
        ds_cfg["max_val_samples"] = args.max_samples
    img_size = ds_cfg["img_size"]
    num_slices = args.num_slices or ds_cfg["num_slices"]
    target_spacing = tuple(float(s) for s in args.target_spacing.split(","))

    device = torch.device("cuda")
    torch.backends.cudnn.enabled = False  # cuDNN/driver mismatch on this cluster (see precompute_clip.py)

    model = build_clip(cfg, args.checkpoint, device)

    print(f"Building '{args.split}' split via build_clip_ct_rate_loaders "
          f"(NOT the CLI string 'valid' precompute_clip.py uses -- see module docstring); "
          f"max_val_samples={ds_cfg.get('max_val_samples')}", flush=True)
    loaders = build_clip_ct_rate_loaders(
        mlarray_root=ds_cfg["root_dir"],
        batch_size=args.batch_size,
        num_slices=num_slices,
        img_size=img_size,
        num_workers=args.num_workers,
        hu_preset=ds_cfg.get("hu_preset", "lung"),
        max_train_samples=0,  # skip building the train loader entirely
        max_val_samples=ds_cfg.get("max_val_samples"),
        text_field=ds_cfg.get("text_field", "findings_impression"),
        img_augment=False,
        text_augment=False,
        distributed=False,
        scan_texts=ds_cfg.get("scan_texts", True),
        cache_dir=None,        # force a fresh scan; avoid any stale file-list
                               # cache keyed under a different split string
        gpu_preprocess=True,   # return_raw_slices=True -> (raw_native_slices, text)
        include_test=True,     # always build both; pick the one --split asked for
    )
    _, val_loader, test_loader = loaders
    eval_loader = test_loader if args.split == "test" else val_loader
    eval_ds = eval_loader.dataset
    files = list(eval_ds.files)
    N = len(files)
    print(f"'{args.split}' pool: {N} volumes (deduplicated unique reports)", flush=True)

    teacher_norm = ds_cfg.get("normalization") or norm_for_backbone(
        cfg["model"].get("backbone_name", "")
    )
    hu_preset = ds_cfg.get("hu_preset", "multi")
    native_embs, texts = embed_native(
        model, eval_loader, device, img_size, hu_preset=hu_preset, normalization=teacher_norm
    )
    assert len(texts) == N, f"native pass returned {len(texts)} rows, expected {N}"
    txt_embs = embed_text(model, texts, device)

    native_metrics = compute_retrieval_metrics(native_embs, txt_embs)
    print(format_retrieval_table(
        native_metrics, title="NATIVE sampling (sanity check vs. documented ~20.75)"),
        flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iso_cache = (Path(args.isotropic_cache) if args.isotropic_cache
                 else out_path.with_suffix(".isotropic_cache.npz"))

    iso_embs, iso_done = embed_isotropic(
        model, files, eval_ds.imgs_dir, target_spacing, num_slices, device, img_size,
        args.num_workers, iso_cache, hu_preset=hu_preset, normalization=teacher_norm,
    )
    # Rows that failed isotropic resampling keep an all-zero embedding, which
    # would corrupt cosine similarity -- drop them from BOTH sides before
    # scoring so the metric is computed over a strictly paired, valid subset.
    valid_mask = iso_done & (np.linalg.norm(iso_embs.numpy(), axis=1) > 1e-6)
    n_dropped = N - int(valid_mask.sum())
    if n_dropped:
        print(f"  [warn] {n_dropped}/{N} volumes failed isotropic resampling; "
              f"excluded from the isotropic retrieval metric", flush=True)
    keep = np.where(valid_mask)[0]
    iso_metrics = compute_retrieval_metrics(iso_embs[keep], txt_embs[keep])
    print(format_retrieval_table(
        iso_metrics,
        title=f"ISOTROPIC {target_spacing[0]}mm resample, {num_slices} slices (T1)"),
        flush=True)

    result = {
        "split": args.split,
        "n_volumes": N,
        "n_dropped_isotropic": n_dropped,
        "target_spacing_mm": list(target_spacing),
        "num_slices": num_slices,
        "native": native_metrics,
        "isotropic": iso_metrics,
        "delta_mean_R@1_isotropic_minus_native": (
            iso_metrics["mean_R@1"] - native_metrics["mean_R@1"]
        ),
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nWrote {out_path}", flush=True)
    print(f"\nSUMMARY: native mean_R@1={native_metrics['mean_R@1']:.3f}  "
          f"isotropic mean_R@1={iso_metrics['mean_R@1']:.3f}  "
          f"delta={result['delta_mean_R@1_isotropic_minus_native']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
