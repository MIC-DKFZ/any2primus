#!/usr/bin/env python3
"""Build aligned 64^3 117-class TotalSegmentator mask caches for Table 7 segmentation transfer.

Resamples each CT-RATE TotalSegmentator mask to 2-mm isotropic spacing,
center-crops/pads to 160^3 (matching the student image cache), and nearest-neighbor
resizes to 64^3. When ``--selection-cache`` is omitted, volumes in ``--image-cache``
that have matching ``<raw-root>/segs/<name>_seg.mla`` files are selected directly
(capped to ``--max-train 9908`` and ``--max-valid 500`` to match Table 7).
"""

from __future__ import annotations

import argparse
import os
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from mlarray import MLArray
from skimage.transform import resize

TARGET_SPACING = (2.0, 2.0, 2.0)


def center_crop_or_pad(x: np.ndarray, size: int) -> np.ndarray:
    slices, pads = [], []
    for current in x.shape:
        start = max((current - size) // 2, 0)
        stop = min(start + size, current)
        slices.append(slice(start, stop))
        before = (size - (stop - start)) // 2
        pads.append((before, size - (stop - start) - before))
    return np.pad(x[tuple(slices)], pads, mode="constant", constant_values=0)


def resample_mask(
    mask: np.ndarray,
    spacing: tuple[float, float, float],
    target_spacing: tuple[float, float, float] = TARGET_SPACING,
) -> np.ndarray:
    """Nearest-neighbor physical resampling in ``(D, H, W)`` axis order."""
    if max(abs(a - b) for a, b in zip(spacing, target_spacing)) < 0.01:
        return mask
    image = sitk.GetImageFromArray(mask.astype(np.uint8, copy=False))
    image.SetSpacing(tuple(reversed(spacing)))
    op = sitk.ResampleImageFilter()
    op.SetOutputSpacing(tuple(reversed(target_spacing)))
    physical = [n * s for n, s in zip(image.GetSize(), image.GetSpacing())]
    op.SetSize([int(round(length / step)) for length, step in zip(physical, target_spacing[::-1])])
    op.SetInterpolator(sitk.sitkNearestNeighbor)
    op.SetOutputOrigin(image.GetOrigin())
    op.SetOutputDirection(image.GetDirection())
    return sitk.GetArrayFromImage(op.Execute(image))


def load_mla(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    mla = MLArray.load(str(path))
    try:
        x = mla.to_numpy()
        raw_spacing = getattr(mla, "spacing", None)
        spacing = tuple(float(v) for v in raw_spacing) if raw_spacing is not None else (1.0, 1.0, 1.0)
        return x, spacing
    finally:
        mla.close()


def load_mla_dhw(path: Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    source, spacing = load_mla(path)
    return source.transpose(2, 0, 1), (spacing[2], spacing[0], spacing[1])


def process_target(
    item: tuple[str, int], kind: str, raw_root: Path, target_size: int
) -> tuple[int, np.ndarray]:
    filename, row = item
    seg_path = raw_root / "segs" / filename.replace(".mla", "_seg.mla")
    if kind == "shape160_resample2mm":
        source, spacing = load_mla_dhw(seg_path)
        source = center_crop_or_pad(resample_mask(source, spacing), 160)
    elif kind == "colibri":
        source, _ = load_mla(seg_path)
        source = center_crop_or_pad(source, 160)
    else:
        raise ValueError(f"Unsupported kind: {kind!r}")
    target = resize(
        source,
        (target_size,) * 3,
        order=0,
        mode="edge",
        anti_aliasing=False,
        preserve_range=True,
    )
    return row, np.asarray(np.clip(target, 0, 117), dtype=np.uint8)


def discover_selected_files(
    raw_root: Path,
    cache_names: list[str],
    split: str,
    selection_cache: Path | None,
    max_samples: int | None,
) -> list[str]:
    if selection_cache is not None:
        files = sorted(p.name.replace(".npz", ".mla") for p in (selection_cache / split).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"No selection tiles in {selection_cache / split}")
        return files

    segs_dir = raw_root / "segs"
    available_segs = {p.name for p in segs_dir.glob("*_seg.mla")}
    files = sorted(
        Path(name).name
        for name in cache_names
        if Path(name).name.replace(".mla", "_seg.mla") in available_segs
    )
    if max_samples is not None and max_samples < len(files):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(files), size=max_samples, replace=False)
        files = [files[i] for i in sorted(idx)]
    return files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", choices=("shape160_resample2mm", "colibri"), default="shape160_resample2mm")
    ap.add_argument("--image-cache", type=Path, required=True, help="2-mm 160^3 volume cache directory")
    ap.add_argument("--raw-root", type=Path, required=True, help="CT-RATE MLArray root (containing segs/)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--selection-cache", type=Path, default=None, help="Optional pre-existing selection directory")
    ap.add_argument("--max-train", type=int, default=9908)
    ap.add_argument("--max-valid", type=int, default=500)
    ap.add_argument("--target-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    caps = {"train": args.max_train, "valid": args.max_valid}

    for split in ("train", "valid"):
        cache_names = [
            str(v) for v in np.load(args.image_cache / f"meta_{split}.npz", allow_pickle=True)["files"]
        ]
        row_by_name = {Path(name).name: i for i, name in enumerate(cache_names)}
        names = discover_selected_files(
            args.raw_root, cache_names, split, args.selection_cache, caps[split]
        )
        names = [name for name in names if name in row_by_name]
        if not names:
            raise RuntimeError(f"No matching segmentation masks found for {split} under {args.raw_root / 'segs'}")

        source_rows = np.asarray([row_by_name[name] for name in names], dtype=np.int64)
        shape = (len(names), args.target_size, args.target_size, args.target_size)
        target_path = args.out_dir / f"masks_{split}.npy"
        progress_path = args.out_dir / f"masks_{split}.progress"
        if target_path.exists():
            masks = np.load(target_path, mmap_mode="r+")
            if masks.shape != shape or masks.dtype != np.uint8:
                raise ValueError(f"Unexpected existing cache {target_path}: {masks.shape}/{masks.dtype}")
        else:
            masks = np.lib.format.open_memmap(target_path, mode="w+", dtype=np.uint8, shape=shape)

        start = int(progress_path.read_text()) if progress_path.exists() else 0
        np.savez(
            args.out_dir / f"meta_{split}.npz",
            files=np.asarray(names, dtype=object),
            source_rows=source_rows,
        )
        if start >= len(names):
            print(f"{args.kind}/{split}: already complete ({len(names)})", flush=True)
            continue

        work = [(names[i], i) for i in range(start, len(names))]
        fn = partial(process_target, kind=args.kind, raw_root=args.raw_root, target_size=args.target_size)
        print(f"{args.kind}/{split}: {len(work)} masks -> {target_path}", flush=True)
        with Pool(args.workers) as pool:
            for done, (row, target) in enumerate(pool.imap(fn, work, chunksize=2), start + 1):
                masks[row] = target
                if done % 100 == 0 or done == len(names):
                    masks.flush()
                    tmp = progress_path.with_suffix(".tmp")
                    tmp.write_text(f"{done}\n")
                    os.replace(tmp, progress_path)
                    print(f"  {split}: {done}/{len(names)}", flush=True)
        (args.out_dir / f".{split}.complete").touch()


if __name__ == "__main__":
    main()
