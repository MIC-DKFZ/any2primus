#!/usr/bin/env python3
"""
Build an ALTERNATIVE PrimusV3S student cache using physical-spacing resample +
standard HU-clip normalisation (any2primus/data/resample.py), instead of the
current multi-window/slice-subsample preprocessing.

Only the STUDENT's input volume changes here — the CLIP teacher's distillation
target (image embeddings) and the retrieval-eval target (text embeddings) do
NOT depend on this preprocessing at all, so this script reuses them VERBATIM
from an existing cache (built by precompute_clip.py for the same TAG/split)
instead of re-running the expensive DINOv2-L teacher forward pass. This is a
cheap, CPU-only (SimpleITK) pass over the same file list.

For each row (same order as the source cache's `files` array) we store:
  vol_{idx:06d}.npy   fp16  (D, H, W) single-channel volume: raw HU resampled
                            to --target-spacing mm isotropic, center-crop/pad
                            to --crop-size, then HU-clipped + linearly
                            rescaled to --norm-range (default (-1, 1)).
and copies meta_{split}.npz verbatim from --src-cache-dir (embs/txt_embs/
labels/files unchanged).

Resumable: existing vol files are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from mlarray import MLArray
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from any2primus.data.resample import (
    center_crop_or_pad,
    normalize_image_intensity,
    resample_to_target_spacing,
)



class RawVolumeDataset(Dataset):
    """Loads the raw HU volume + spacing for each file in `files`, in order."""

    def __init__(self, imgs_dir: Path, files: list[str]):
        self.imgs_dir = imgs_dir
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx: int):
        path = self.imgs_dir / self.files[idx]
        try:
            mla = MLArray.load(str(path))
            volume = mla.to_numpy().astype(np.float32)  # (H, W, D), raw HU
            volume = volume.transpose(2, 0, 1)  # -> (D, H, W)
            spacing = list(mla.spacing)  # matches array's OWN axis order (isotropic in practice)
            # mla.spacing may be given in (H,W,D)-equivalent axis order matching to_numpy();
            # transpose spacing the same way we transposed the array (H,W,D)->(D,H,W).
            spacing = [spacing[2], spacing[0], spacing[1]]
        except Exception as e:  # noqa: BLE001
            # A corrupted/unreadable .mla file (e.g. blosc2 decode failure) would
            # otherwise kill the whole DataLoader worker and abort the job over a
            # single bad row; signal failure with volume=None and let the main
            # loop write the same zeros placeholder it already uses for
            # compute-time failures (batch_size=1 + _identity_collate below pass
            # None through untouched).
            print(f"  [warn] failed to load {self.files[idx]}: {e}", flush=True)
            volume = None
            spacing = [1.0, 1.0, 1.0]
        return idx, volume, np.asarray(spacing, dtype=np.float64)


def _identity_collate(batch):
    return batch[0]  # batch_size=1 always; DataLoader just gives worker parallelism


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlarray-root", required=True)
    ap.add_argument("--src-cache-dir", required=True,
                    help="existing precompute_clip.py cache (same TAG) to reuse "
                         "teacher embeddings/labels/files from.")
    ap.add_argument("--out-cache-dir", required=True)
    ap.add_argument("--split", required=True, choices=["train", "valid"])
    ap.add_argument("--target-spacing", default="2.0,2.0,2.0",
                    help="comma-separated target isotropic spacing in mm (D,H,W order).")
    ap.add_argument("--crop-size", default="160,160,160",
                    help="comma-separated fixed output grid (D,H,W) after "
                         "center-crop/pad at the target spacing.")
    ap.add_argument("--hu-clip", default="-1000,200",
                    help="HU clip range passed to normalize_image_intensity.")
    ap.add_argument("--norm-range", default="-1,1",
                    help="output normalisation range passed to normalize_image_intensity.")
    ap.add_argument("--store-hu", action="store_true",
                    help="store the resampled+cropped volume as int16 HU clipped to "
                         "--hu-clip (no intensity normalisation) so the training "
                         "dataset can apply any HU window(s) on the fly; air padding "
                         "= hu_min. Use e.g. --hu-clip=-1024,1500.")
    ap.add_argument("--save-crop-box", action="store_true",
                    help="also write box_{idx}.npy: (3,2) float32 [lo,hi) extent of the "
                         "crop as a fraction of the resampled scan per axis (<0 / >1 = "
                         "padding). distill_train --dense-crop-align uses it to cut the "
                         "full-scan teacher dense grid down to what the student sees.")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=2,
                    help="batches prefetched per worker (ignored with zero workers)")
    # --- multi-job sharding: split the file list into contiguous shards, one
    #     per (CPU-only) job. vol_*.npy use the GLOBAL row index so shards
    #     never collide writing into the SAME shared cache dir -- unlike
    #     precompute_clip.py's DINOv2 embeddings, there is nothing per-shard to
    #     merge here (no new embeddings are computed), so shards need no
    #     merge step; --finalize just copies meta_{split}.npz + writes the
    #     split-level .complete sentinel once every shard's files exist.
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--finalize", action="store_true",
                    help="verify all N vol files exist, copy meta_{split}.npz "
                         "verbatim from --src-cache-dir, and write the "
                         "split-level .complete sentinel. Run once after all "
                         "shards finish; no data processing, just I/O.")
    args = ap.parse_args()
    if args.num_workers < 0:
        raise ValueError("--num-workers must be non-negative")
    if args.num_workers and args.prefetch_factor < 1:
        raise ValueError("--prefetch-factor must be at least one when using workers")

    target_spacing = [float(s) for s in args.target_spacing.split(",")]
    crop_size = tuple(int(s) for s in args.crop_size.split(","))
    hu_min, hu_max = (float(s) for s in args.hu_clip.split(","))
    norm_min, norm_max = (float(s) for s in args.norm_range.split(","))
    pad_value_hu = hu_min  # "air" — normalises to norm_min after clipping

    src_meta_path = Path(args.src_cache_dir) / f"meta_{args.split}.npz"
    src_meta = np.load(src_meta_path, allow_pickle=True)
    files = list(src_meta["files"])
    N = len(files)
    print(f"{args.split}: {N} files (from {src_meta_path}), "
          f"target_spacing={target_spacing} crop_size={crop_size} "
          f"hu_clip=({hu_min},{hu_max}) norm_range=({norm_min},{norm_max})", flush=True)

    out_dir = Path(args.out_cache_dir)
    vol_dir = out_dir / args.split
    vol_dir.mkdir(parents=True, exist_ok=True)

    if args.finalize:
        missing = [i for i in range(N) if not (vol_dir / f"vol_{i:06d}.npy").exists()]
        if missing:
            raise FileNotFoundError(f"finalize: {len(missing)}/{N} vol files missing "
                                    f"(first few: {missing[:5]}) -- not all shards finished")
        out_meta_path = out_dir / f"meta_{args.split}.npz"
        if not out_meta_path.exists():
            kw = {k: src_meta[k] for k in src_meta.files}
            np.savez(out_meta_path, **kw)
            print(f"copied meta_{args.split}.npz verbatim from {src_meta_path}", flush=True)
        (vol_dir / ".complete").write_text(f"{N}\n")
        print(f"resample/{args.split} finalize done: {N} volumes -> {vol_dir}", flush=True)
        return

    W = max(1, args.num_shards)
    if W > 1:
        per = -(-N // W)  # ceil
        lo, hi = args.shard_id * per, min(N, (args.shard_id + 1) * per)
        row_range = range(lo, hi)
        print(f"{args.split}: shard {args.shard_id}/{W} -> global rows [{lo},{hi}) of {N}",
              flush=True)
    else:
        row_range = range(N)

    sub_files = [files[i] for i in row_range]
    ds = RawVolumeDataset(Path(args.mlarray_root) / "imgs", sub_files)
    loader_kwargs = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": args.num_workers,
        "collate_fn": _identity_collate,
    }
    if args.num_workers:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(ds, **loader_kwargs)

    def fallback_volume():
        if args.store_hu:
            return np.full(crop_size, hu_min, dtype=np.int16)  # air
        return np.zeros(crop_size, dtype=np.float16)

    def crop_box(shape):
        # center_crop_or_pad's start offset, expressed in source-scan fractions.
        box = []
        for src, dst in zip(shape, crop_size):
            start = (src - dst) // 2 if src >= dst else -((dst - src) // 2)
            box.append((start / src, (start + dst) / src))
        return np.asarray(box, dtype=np.float32)

    for local_idx, volume, spacing in tqdm(loader, total=len(sub_files),
                                           desc=f"resample/{args.split}[{args.shard_id}/{W}]"):
        idx = row_range[local_idx]
        out_path = vol_dir / f"vol_{idx:06d}.npy"
        if out_path.exists():
            continue
        # np.save always appends .npy if the given name doesn't already end in
        # it, so the temp name must end in .npy too or np.save silently writes
        # to a different path than tmp_path.
        tmp_path = vol_dir / f".tmp_vol_{idx:06d}.npy"
        box = np.asarray([[0.0, 1.0]] * 3, dtype=np.float32)  # fallback rows: whole scan
        if volume is None:
            print(f"  [warn] row {idx} ({files[idx]}) failed to load; writing zeros", flush=True)
            np.save(tmp_path, fallback_volume())
        else:
            try:
                resampled = resample_to_target_spacing(volume, list(spacing), target_spacing)
                cropped = center_crop_or_pad(resampled, crop_size, pad_value_hu)
                box = crop_box(resampled.shape)
                if args.store_hu:
                    np.save(tmp_path, np.clip(cropped, hu_min, hu_max).astype(np.int16))
                else:
                    normed = normalize_image_intensity(
                        cropped, clip_range=(hu_min, hu_max), norm_range=(norm_min, norm_max))
                    np.save(tmp_path, normed.astype(np.float16))
            except Exception as e:  # noqa: BLE001
                print(f"  [warn] failed on row {idx} ({files[idx]}): {e}; writing zeros", flush=True)
                np.save(tmp_path, fallback_volume())
        # A walltime SIGKILL mid-np.save would leave a truncated file at out_path
        # that the exists()-only resume check above would then treat as done.
        # Write under a temp name and rename atomically so out_path is only ever
        # either absent or fully written.
        if args.save_crop_box:  # before the vol rename: vol present => box present
            np.save(vol_dir / f"box_{idx:06d}.npy", box)
        tmp_path.rename(out_path)

    if W > 1:
        (vol_dir / f".complete_shard{args.shard_id}of{W}").write_text(f"{len(sub_files)}\n")
        print(f"resample/{args.split} shard {args.shard_id}/{W} done "
              f"({len(sub_files)} volumes) -- run --finalize once all shards finish.",
              flush=True)
        return

    # Single-job (non-sharded) run: reuse the teacher embeddings / labels /
    # files verbatim — only the vol_* files (student input) differ from
    # src_cache_dir. Sharded runs defer this to --finalize instead (a shard
    # finishing does NOT mean the whole split is done).
    out_meta_path = out_dir / f"meta_{args.split}.npz"
    if not out_meta_path.exists():
        kw = {k: src_meta[k] for k in src_meta.files}
        np.savez(out_meta_path, **kw)
        print(f"copied meta_{args.split}.npz verbatim from {src_meta_path}", flush=True)

    (vol_dir / ".complete").write_text(f"{N}\n")
    print(f"resample/{args.split} done: {N} volumes -> {vol_dir}", flush=True)


if __name__ == "__main__":
    main()
