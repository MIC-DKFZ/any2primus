#!/usr/bin/env python3
"""
Precompute & cache CLIP teacher (AnyMC3DCLIP image tower) embeddings for
feature-distillation into a compact 3D student.

For each sample we store, to a local cache dir:
  vol_{idx:06d}.npy   fp16  (S, H, W) single-channel student volume (channel 0,
                            resized in-plane to out_hw) — identical windowing to
                            what the teacher saw.
and a sidecar  meta_{split}.npz  with arrays:
  embs     (N, P)  L2-normalised CLIP *image* embeddings — the distillation target
  txt_embs (N, P)  L2-normalised CLIP *text*  embeddings — for retrieval eval
                   (written for the valid split only)
  labels   (N, C)  zeros placeholder (the report dataset carries no class labels;
                   kept so CachedVolumeDataset, which requires it, still loads)
  files    (N,)    source .mla filename

The student volume is derived from the teacher tensor's channel 0 (the lung
window under the multi-window preset), so the single-channel student and the
3-channel teacher see the same slice sampling / in-plane resize.

Resumable: existing vol files are skipped and embeddings are recomputed only for
missing rows (a row of all-zeros marks "not yet computed").

With --dense-grid-size G, the same teacher forward additionally stores
dense_{idx:06d}.npy as fp16 (G,G,G,D) final-layer DINO patch targets.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.amp import autocast
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate_report import MLArrayCTRateReportDataset, clip_collate
from any2primus.data.transforms import (
    HU_WINDOWS,
    MULTI_WINDOW_SETS,
    norm_for_backbone,
    resolve_norm,
)
from any2primus.model import AnyMC3DCLIP
from any2primus.utils import (
    compute_retrieval_metrics,
    format_retrieval_table,
    pool_dense_patch_tokens,
)

# Survive transient NFS interrupted-writes (OSError 512) in print/tqdm on cluster.

NUM_CLASSES = 18  # placeholder label width (report dataset has no class labels)



def preprocess_raw_ct_slices(
    raw: torch.Tensor,
    img_size: int,
    hu_preset: str = "multi",
    normalization: str | None = None,
) -> torch.Tensor:
    """GPU window, resize, and backbone-normalize fp16 HU slices."""
    if raw.ndim != 4:
        raise ValueError(f"expected raw HU slices (B,S,H,W), got {raw.shape}")
    if hu_preset not in MULTI_WINDOW_SETS:
        raise ValueError(
            f"GPU raw preprocessing needs a three-channel HU preset, got {hu_preset!r}"
        )
    raw = raw.float()
    channels = []
    for preset in MULTI_WINDOW_SETS[hu_preset]:
        center, width = HU_WINDOWS[preset]
        lo = center - width / 2.0
        channels.append((raw.clamp(lo, lo + width) - lo) / width)
    x = torch.stack(channels, dim=2)  # (B,S,3,H,W)
    b, slices, channels, height, width = x.shape
    x = F.interpolate(
        x.reshape(b * slices, channels, height, width),
        size=(img_size, img_size),
        mode="bilinear",
        align_corners=False,
    ).reshape(b, slices, channels, img_size, img_size)
    norm_mean, norm_std = resolve_norm(normalization)
    mean = norm_mean.to(device=x.device).view(1, 1, 3, 1, 1)
    std = norm_std.to(device=x.device).view(1, 1, 3, 1, 1)
    return ((x - mean) / std).half()

def build_clip(cfg: dict, ckpt_path: str, device) -> AnyMC3DCLIP:
    m = cfg["model"]
    ds = cfg["dataset"]
    model = AnyMC3DCLIP(
        backbone_name=m["backbone_name"],
        text_model_name=m.get("text_model_name", "cxr_bert"),
        proj_dim=m.get("proj_dim", 512),
        objective=m.get("objective", "siglip"),
        lora_rank=m.get("lora_rank", 8),
        lora_alpha=m.get("lora_alpha", 16.0),
        text_lora_rank=m.get("text_lora_rank", 8),
        text_lora_alpha=m.get("text_lora_alpha", 16.0),
        num_views=m.get("num_views", 1),
        pretrained=False,          # all weights come from the checkpoint
        text_pretrained=False,     # (no HF download needed on offline compute nodes)
        img_size=ds["img_size"],
        text_max_length=m.get("text_max_length", 256),
        text_pool=m.get("text_pool", "auto"),
        text_instruction=m.get("text_instruction"),
        pooling=m.get("pooling", "native"),
        lora_pool=m.get("lora_pool", False),
        full_finetune=m.get("full_finetune", False),
        full_finetune_blocks=m.get("full_finetune_blocks", 0),
        lora_last_n_blocks=m.get("lora_last_n_blocks"),
        lora_block_indices=m.get("lora_block_indices"),
        full_finetune_patch_embed=m.get("full_finetune_patch_embed", False),
        full_finetune_norm=m.get("full_finetune_norm", False),
        lora_patch_embed=m.get("lora_patch_embed", True),
        lora_targets=m.get("lora_targets", "attention"),
        lora_dropout=m.get("lora_dropout", 0.0),
    ).to(device)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(state, strict=False)
    ep = ck.get("epoch", "?")
    best = ck.get("best", ck.get("val_metrics", {}).get("mean_R@1", "?"))
    print(f"Loaded CLIP teacher from {ckpt_path} (epoch {ep}, best mean_R@1={best}); "
          f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    if missing:
        print(f"  first missing keys: {missing[:6]}", flush=True)
    model.eval()
    return model


def build_report_dataset(
    ds_cfg, split, max_samples, file_list_cache_dir, num_slices=None, gpu_preprocess=False,
    no_dedup_valid=False, normalization: str | None = None,
):
    dedup = split == "valid" and not no_dedup_valid
    # The CLI uses train/valid to match the cache layout, while the report
    # dataset uses train/val/test.
    dataset_split = (
        "val" if split == "valid" and ds_cfg.get("transport_internal_val", False)
        else "test" if split == "valid"
        else "train"
    )
    return MLArrayCTRateReportDataset(
        ds_cfg["root_dir"],
        split=dataset_split,
        num_slices=num_slices if num_slices is not None else ds_cfg["num_slices"],
        img_size=ds_cfg["img_size"],
        augment=False,                       # deterministic teacher targets
        hu_preset=ds_cfg.get("hu_preset", "lung"),
        max_samples=max_samples,
        text_field=ds_cfg.get("text_field", "findings_impression"),
        text_augment=False,
        scan_texts=True,
        dedup_text=dedup,
        cache_dir=file_list_cache_dir,       # reuse the deterministic file list
        normalization=normalization,
        return_raw_slices=gpu_preprocess,
    )                                        # (avoids a per-shard GPFS scan storm)


def verify_teacher_valid_retrieval(
    metrics: dict[str, float],
    n_samples: int,
    *,
    min_auc: float = 0.70,
    allow_degraded: bool = False,
) -> None:
    """Fail loudly before marking a valid cache complete if the teacher collapsed.

    A normalization or preprocessing mismatch (e.g. ImageNet norm fed to a
    SigLIP2 backbone trained on [-1, 1]) can collapse global image embeddings
    while leaving dense targets finite; catching near-chance retrieval AUC here
    prevents poisoning downstream distillation runs.
    """
    if allow_degraded or n_samples < 64:
        return
    mean_auc = float(metrics.get("mean_auc", 0.0))
    if mean_auc < min_auc:
        raise RuntimeError(
            f"Teacher self-retrieval collapsed on valid (mean_auc={mean_auc:.4f} < {min_auc:.2f}, "
            f"mean_R@1={metrics.get('mean_R@1', 0.0):.2f}%, n={n_samples}); refusing to write "
            f".complete. Check input normalization / checkpoint config or pass "
            f"--allow-degraded-teacher if this is intentional."
        )


def merge_shards(args, ds_cfg):
    """Assemble the per-shard meta_{split}.shardKofW.npz files (written by the
    sharded workers) into a single meta_{split}.npz + .complete sentinel, then
    print the teacher self-retrieval ceiling on valid. Single-process, cheap."""
    W = args.num_shards
    cache_root = Path(args.cache_dir)
    shard_paths = [cache_root / f"meta_{args.split}.shard{k}of{W}.npz" for k in range(W)]
    missing = [p for p in shard_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"merge: missing shard metas: {missing}")

    shards = [np.load(p, allow_pickle=True) for p in shard_paths]
    N = max(int(d["lo"]) + int(d["embs"].shape[0]) for d in shards)
    P = shards[0]["embs"].shape[1]
    C = shards[0]["labels"].shape[1]
    has_txt = any("txt_embs" in d for d in shards)

    embs = np.zeros((N, P), dtype=np.float32)
    labels = np.zeros((N, C), dtype=np.float32)
    files = np.empty((N,), dtype=object)
    txt = np.zeros((N, P), dtype=np.float32) if has_txt else None
    for d in shards:
        lo = int(d["lo"])
        r = int(d["embs"].shape[0])
        embs[lo:lo + r] = d["embs"]
        labels[lo:lo + r] = d["labels"]
        files[lo:lo + r] = d["files"]
        if txt is not None and "txt_embs" in d:
            txt[lo:lo + r] = d["txt_embs"]

    meta_path = cache_root / f"meta_{args.split}.npz"
    kw = {"embs": embs, "labels": labels, "files": files}
    if txt is not None:
        kw["txt_embs"] = txt
    np.savez(meta_path, **kw)
    print(f"merge: wrote {meta_path} ({N} rows from {W} shards); "
          f"mean_norm={np.linalg.norm(embs, axis=1).mean():.3f}", flush=True)
    if getattr(args, "dense_grid_size", 0) and args.dense_grid_size > 0:
        # dense_{idx:06d}.npy are written directly to the shared cache dir per
        # row during the sharded precompute (like vol_*.npy) -- nothing to
        # merge, just verify no shard left a gap before trusting the cache.
        dense_dir = cache_root / args.split
        missing_dense = [i for i in range(N) if not (dense_dir / f"dense_{i:06d}.npy").exists()]
        if missing_dense:
            raise RuntimeError(f"merge: {len(missing_dense)}/{N} dense targets missing "
                               f"(first few: {missing_dense[:8]}) -- a shard likely "
                               f"crashed before finishing; resubmit that pshard")
        (dense_dir / ".dense_complete").write_text(f"{N}\n")
        print(f"merge: verified {N}/{N} dense targets present", flush=True)
    if getattr(args, "dense_teacher_layer", 0) > 0:
        layer = args.dense_teacher_layer
        middle_dir = cache_root / args.split
        missing_middle = [
            i for i in range(N)
            if not (middle_dir / f"dense_l{layer}_{i:06d}.npy").exists()
        ]
        if missing_middle:
            raise RuntimeError(
                f"merge: {len(missing_middle)}/{N} layer-{layer} targets missing"
            )
        (middle_dir / f".dense_l{layer}_complete").write_text(f"{N}\n")
        print(f"merge: verified {N}/{N} layer-{layer} dense targets present", flush=True)
    if txt is not None:
        m = compute_retrieval_metrics(torch.from_numpy(embs), torch.from_numpy(txt))
        print(format_retrieval_table(m, title="TEACHER self-retrieval on cached valid"),
              flush=True)
        verify_teacher_valid_retrieval(
            m, N, allow_degraded=getattr(args, "allow_degraded_teacher", False)
        )
    (cache_root / args.split / ".complete").write_text(f"{N}\n")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--dataset-root", default=None, help="Optional override for dataset.root_dir from --config")
    ap.add_argument(
        "--internal-valid",
        action="store_true",
        help="use the fixed internal validation partition instead of the official test split.",
    )
    ap.add_argument("--split", required=True, choices=["train", "valid"])
    ap.add_argument("--full-valid-pool", action="store_true",
                    help="for --split valid, keep every official row without report deduplication.")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out-hw", type=int, default=160, help="in-plane size for student vol")
    ap.add_argument("--num-slices", type=int, default=None,
                    help="override the config's dataset.num_slices.")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--gpu-preprocess", action="store_true",
                    help="return sampled fp16 HU slices from workers and perform "
                         "windowing/resizing/normalization on the GPU.")
    ap.add_argument("--file-list-cache-dir", default=None,
                    help="dir holding the deterministic report file-list JSON.")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--merge", action="store_true",
                    help="assemble per-shard metas into meta_{split}.npz + .complete.")
    ap.add_argument("--scan-only", action="store_true",
                    help="build the dataset file-list cache and exit before loading the model.")
    ap.add_argument("--dense-grid-size", type=int, default=0,
                    help="if >0, pool final teacher patch tokens to a GxGxG grid and store dense_{idx}.npy fp16 targets.")
    ap.add_argument("--dense-teacher-layer", type=int, default=0,
                    help="if >0, additionally cache this 1-indexed teacher ViT block as dense_lL_{idx}.npy.")
    ap.add_argument(
        "--skip-student-volumes",
        action="store_true",
        help="cache teacher global/text/dense targets without writing teacher-preprocessed vol_*.npy inputs.",
    )
    ap.add_argument(
        "--force-norm", default=None, choices=["imagenet", "siglip"],
        help="override the auto-selected (norm_for_backbone) normalization for both CPU and GPU paths.",
    )
    ap.add_argument(
        "--allow-degraded-teacher", action="store_true",
        help="write .complete even if valid teacher self-retrieval AUC collapses below 0.70.",
    )
    args = ap.parse_args()
    if args.dense_teacher_layer > 0 and args.dense_grid_size <= 0:
        ap.error("--dense-teacher-layer requires --dense-grid-size > 0")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    ds_cfg = dict(cfg["dataset"])
    if args.dataset_root:
        ds_cfg["root_dir"] = args.dataset_root
    if args.internal_valid:
        ds_cfg["transport_internal_val"] = True
    teacher_norm = (
        args.force_norm
        or ds_cfg.get("normalization")
        or norm_for_backbone(cfg["model"].get("backbone_name", ""))
    )
    print(f"Teacher input normalization: {teacher_norm}", flush=True)

    if args.merge:
        merge_shards(args, ds_cfg)
        return

    if args.scan_only:
        ds = build_report_dataset(ds_cfg, args.split, args.max_samples,
                                  args.file_list_cache_dir, args.num_slices,
                                  no_dedup_valid=args.full_valid_pool,
                                  normalization=teacher_norm)
        print(f"scan-only {args.split}: {len(ds)} files, cache seeded.", flush=True)
        return

    device = torch.device("cuda")
    # torch bundles a cuDNN that mismatches the cluster CUDA drivers → disable it
    # (throughput here is NFS I/O-bound, not compute-bound).
    torch.backends.cudnn.enabled = False

    cache_dir = Path(args.cache_dir) / args.split
    cache_dir.mkdir(parents=True, exist_ok=True)

    ds = build_report_dataset(ds_cfg, args.split, args.max_samples,
                              args.file_list_cache_dir, args.num_slices, args.gpu_preprocess,
                              no_dedup_valid=args.full_valid_pool,
                              normalization=teacher_norm)
    N = len(ds)

    W = max(1, args.num_shards)
    if W > 1:
        per = -(-N // W)                          # ceil
        lo = args.shard_id * per
        hi = min(N, lo + per)
        sub = torch.utils.data.Subset(ds, list(range(lo, hi)))
        meta_path = Path(args.cache_dir) / f"meta_{args.split}.shard{args.shard_id}of{W}.npz"
        print(f"{args.split}: shard {args.shard_id}/{W} → global rows [{lo},{hi}) "
              f"of {N} → cache {cache_dir}", flush=True)
    else:
        lo, hi = 0, N
        sub = ds
        meta_path = Path(args.cache_dir) / f"meta_{args.split}.npz"
        print(f"{args.split}: {N} samples → cache {cache_dir}", flush=True)

    model = build_clip(cfg, args.ckpt, device)
    P = model.proj_dim
    tokenize = model.text_tower.tokenize

    # Full-length arrays indexed by GLOBAL row; a shard only fills [lo,hi).
    embs_all = np.zeros((N, P), dtype=np.float32)      # image embeddings (target)
    txt_all = np.zeros((N, P), dtype=np.float32)       # text embeddings (valid eval)
    labels_all = np.zeros((N, NUM_CLASSES), dtype=np.float32)  # placeholder
    files_all = np.array(ds.files, dtype=object)

    def _write_meta():
        if W > 1:
            kw = {
                "embs": embs_all[lo:hi],
                "labels": labels_all[lo:hi],
                "files": files_all[lo:hi],
                "lo": lo,
            }
            if args.split == "valid":
                kw["txt_embs"] = txt_all[lo:hi]
        else:
            kw = {
                "embs": embs_all[:hi],
                "labels": labels_all[:hi],
                "files": files_all[:hi],
            }
            if args.split == "valid":
                kw["txt_embs"] = txt_all[:hi]
        np.savez(meta_path, **kw)

    # Resume: preload this shard's prior meta so a walltime-killed pass reuses
    # computed rows (rows are stored [lo:hi]; place them back at their global idx).
    merged_meta_path = Path(args.cache_dir) / f"meta_{args.split}.npz"
    resume_meta_path = meta_path
    if not resume_meta_path.exists() and merged_meta_path.exists():
        resume_meta_path = merged_meta_path
    if resume_meta_path.exists():
        try:
            prev = np.load(resume_meta_path, allow_pickle=True)
            off = int(prev["lo"]) if "lo" in prev else 0
            r = int(prev["embs"].shape[0])
            expected_files = files_all[off:off + r]
            if "files" in prev and not np.array_equal(prev["files"], expected_files):
                raise ValueError("existing metadata file order differs from current dataset; "
                                 "refusing to attach dense targets to the wrong volumes")
            embs_all[off:off + r] = prev["embs"]
            if "txt_embs" in prev:
                txt_all[off:off + r] = prev["txt_embs"]
            print(f"Resume: preloaded {r} prior rows from {resume_meta_path}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"Resume: could not load prior meta ({e}); recomputing all", flush=True)

    # Skip a completed contiguous prefix before workers decode any .mla files.
    start = lo
    while start < hi:
        complete = bool(embs_all[start].any())
        if not args.skip_student_volumes:
            complete &= (cache_dir / f"vol_{start:06d}.npy").exists()
        if args.dense_grid_size > 0:
            complete &= (cache_dir / f"dense_{start:06d}.npy").exists()
        if args.dense_teacher_layer > 0:
            complete &= (
                cache_dir / f"dense_l{args.dense_teacher_layer}_{start:06d}.npy"
            ).exists()
        if args.split == "valid":
            complete &= bool(txt_all[start].any())
        if not complete:
            break
        start += 1
    if start > lo:
        print(f"Resume: skipping {start - lo} decoded rows; first missing={start}",
              flush=True)
    sub = torch.utils.data.Subset(ds, range(start, hi))
    loader = torch.utils.data.DataLoader(
        sub, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=clip_collate,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    idx = start
    global_match = []
    for bi, (x, texts) in enumerate(tqdm(loader, desc=f"clip/{args.split}[{args.shard_id}/{W}]")):
        bs = len(x) if isinstance(x, list) else x.shape[0]
        vol_files = [cache_dir / f"vol_{idx + b:06d}.npy" for b in range(bs)]
        dense_files = [cache_dir / f"dense_{idx + b:06d}.npy" for b in range(bs)]
        middle_files = [
            cache_dir / f"dense_l{args.dense_teacher_layer}_{idx + b:06d}.npy"
            for b in range(bs)
        ]
        rows_known = bool(np.all(embs_all[idx:idx + bs].any(axis=1)))
        txt_known = (args.split != "valid"
                     or bool(np.all(txt_all[idx:idx + bs].any(axis=1))))
        dense_known = (
            args.dense_grid_size <= 0
            or all(f.exists() for f in dense_files)
        )
        middle_known = (
            args.dense_teacher_layer <= 0 or all(f.exists() for f in middle_files)
        )
        volumes_known = args.skip_student_volumes or all(f.exists() for f in vol_files)
        if rows_known and dense_known and middle_known and volumes_known:
            idx += bs
            continue
        if args.gpu_preprocess:
            # Native CT H/W varies; preserve the established per-volume resize.
            x = torch.cat([
                preprocess_raw_ct_slices(
                    raw[None].to(device, non_blocking=True),
                    ds_cfg["img_size"],
                    ds_cfg.get("hu_preset", "multi"),
                    teacher_norm,
                )
                for raw in x
            ], dim=0)
        else:
            x = x.to(device, non_blocking=True)
        dense_np = middle_np = None
        with autocast("cuda"):
            if args.dense_teacher_layer > 0:
                volume_emb, patch_tokens, middle_tokens = (
                    model.image_tower.encode_volume_with_intermediate_patches(
                        x, args.dense_teacher_layer
                    )
                )
            else:
                volume_emb, _, patch_tokens = model.image_tower.encode_volume(x)
            img_emb = F.normalize(model.image_proj(volume_emb), dim=-1).float()
            if args.dense_grid_size > 0:
                if patch_tokens is None:
                    raise ValueError("dense targets need teacher patch tokens; "
                                     "MuRF teachers currently return no patch grid")
                dense = pool_dense_patch_tokens(patch_tokens, args.dense_grid_size)
                dense_np = dense.half().cpu().numpy()
            if args.dense_teacher_layer > 0:
                middle = pool_dense_patch_tokens(middle_tokens, args.dense_grid_size)
                middle_np = middle.half().cpu().numpy()
            if args.split == "valid" and not txt_known:
                enc = tokenize(texts)
                ids = enc["input_ids"].to(device)
                am = enc["attention_mask"].to(device)
                # MultiTaskAnyMC3D has no encode_text() convenience method (only
                # AnyMC3DCLIP does) -- inline the same text_tower->text_proj->
                # normalize steps so this works for either teacher arch.
                txt_feat = model.text_tower(ids, am)
                txt_emb = F.normalize(model.text_proj(txt_feat.float()), dim=-1)
                txt_all[idx:idx + bs] = txt_emb.float().cpu().numpy()

        if rows_known:
            reference = torch.from_numpy(embs_all[idx:idx + bs]).to(img_emb)
            match = F.cosine_similarity(img_emb, reference, dim=-1)
            global_match.extend(match.cpu().tolist())
        embs_all[idx:idx + bs] = img_emb.cpu().numpy()

        # student volume: channel 0 (lung window), resize in-plane 224 -> out_hw
        # x: (bs, S, 3, H, W) -> (bs, S, out_hw, out_hw)
        vol = None
        if not args.skip_student_volumes:
            vol_tensor = x[:, :, 0]  # (bs, S, H, W)
            S = vol_tensor.shape[1]
            vol_tensor = vol_tensor.reshape(
                bs * S, 1, vol_tensor.shape[2], vol_tensor.shape[3]
            )
            vol_tensor = F.interpolate(
                vol_tensor,
                size=(args.out_hw, args.out_hw),
                mode="bilinear",
                align_corners=False,
            )
            vol = (
                vol_tensor.reshape(bs, S, args.out_hw, args.out_hw)
                .cpu()
                .numpy()
                .astype(np.float16)
            )
        for b in range(bs):
            f = cache_dir / f"vol_{idx + b:06d}.npy"
            if vol is not None and not f.exists():
                np.save(f, vol[b])
            if dense_np is not None:
                np.save(dense_files[b], dense_np[b])
            if middle_np is not None:
                np.save(middle_files[b], middle_np[b])
        idx += bs
        if (bi + 1) % 200 == 0:
            _write_meta()  # periodic checkpoint of targets

    _write_meta()

    norms = np.linalg.norm(embs_all[lo:hi], axis=1)
    print(f"CLIP image embeddings on {args.split} shard {args.shard_id}/{W} "
          f"({hi - lo} rows): dim={P} mean_norm={norms.mean():.3f}", flush=True)
    if global_match:
        match = np.asarray(global_match)
        print(f"Existing global-target match: mean_cos={match.mean():.6f} "
              f"min_cos={match.min():.6f}", flush=True)
        if match.mean() < 0.999:
            raise RuntimeError("recomputed global targets do not match the existing cache")
    if args.dense_grid_size > 0:
        missing_dense = [
            i for i in range(lo, hi)
            if not (cache_dir / f"dense_{i:06d}.npy").exists()
        ]
        if missing_dense:
            raise RuntimeError(f"dense precompute incomplete; first missing rows: "
                               f"{missing_dense[:8]}")
        marker = (f".dense_complete_shard{args.shard_id}of{W}"
                  if W > 1 else ".dense_complete")
        (cache_dir / marker).write_text(f"{idx}\n")
    if args.dense_teacher_layer > 0:
        layer = args.dense_teacher_layer
        missing_middle = [
            i for i in range(lo, hi)
            if not (cache_dir / f"dense_l{layer}_{i:06d}.npy").exists()
        ]
        if missing_middle:
            raise RuntimeError(
                f"layer-{layer} dense precompute incomplete; first: {missing_middle[:8]}"
            )
        marker = (
            f".dense_l{layer}_complete_shard{args.shard_id}of{W}"
            if W > 1 else f".dense_l{layer}_complete"
        )
        (cache_dir / marker).write_text(f"{idx}\n")

    if W > 1:
        (cache_dir / f".complete_shard{args.shard_id}of{W}").write_text(f"{idx}\n")
    else:
        if args.split == "valid":
            # Sanity: teacher self-retrieval on this exact cached pool — the ceiling
            # the distilled student is compared against.
            m = compute_retrieval_metrics(torch.from_numpy(embs_all[:idx]),
                                          torch.from_numpy(txt_all[:idx]))
            print(format_retrieval_table(m, title="TEACHER self-retrieval on cached valid"),
                  flush=True)
            verify_teacher_valid_retrieval(
                m, idx, allow_degraded=args.allow_degraded_teacher
            )
        (cache_dir / ".complete").write_text(f"{idx}\n")


if __name__ == "__main__":
    main()
