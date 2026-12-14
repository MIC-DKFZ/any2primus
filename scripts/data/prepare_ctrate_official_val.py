#!/usr/bin/env python3
"""Materialize the full official CT-RATE validation NIfTI split for Primus.

The downstream distillation runs use a compact 2-mm/160^3 cache. This script
builds the same representation from the official 3,039-reconstruction NIfTI
release, preserving the label-CSV row order and allowing safe resumption after
an interrupted CPU allocation.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from any2primus.data.mlarray_ct_rate import CT_RATE_LABELS
from any2primus.data.resample import (
    center_crop_or_pad,
    normalize_image_intensity,
    resample_to_target_spacing,
)


def volume_path(root: Path, volume_name: str) -> Path:
    stem = volume_name.removesuffix(".nii.gz").removesuffix(".nii")
    parts = stem.split("_")
    if len(parts) != 4 or parts[0] != "valid":
        raise ValueError(f"unexpected official CT-RATE volume name: {volume_name}")
    patient = "_".join(parts[:2])
    series = "_".join(parts[:3])
    return root / "valid_fixed" / patient / series / volume_name


def materialize_one(item: tuple[int, str, str, str]) -> tuple[int, str]:
    row, name, nifti_root, out_dir = item
    out = Path(out_dir) / "valid" / f"vol_{row:06d}.npy"
    if out.is_file():
        return row, "cached"
    path = volume_path(Path(nifti_root), name)
    if not path.is_file():
        return row, f"missing:{path}"
    image = nib.as_closest_canonical(nib.load(str(path)))
    try:
        volume = image.get_fdata(dtype=np.float32).transpose(2, 0, 1)
        zooms = image.header.get_zooms()[:3]
    finally:
        image.uncache()
    spacing = [float(zooms[2]), float(zooms[1]), float(zooms[0])]
    volume = resample_to_target_spacing(volume, spacing, [2.0, 2.0, 2.0])
    volume = center_crop_or_pad(volume, (160, 160, 160), -1000.0)
    volume = normalize_image_intensity(
        volume, clip_range=(-1000.0, 200.0), norm_range=(-1.0, 1.0)
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npy")
    np.save(tmp, volume.astype(np.float16, copy=False))
    os.replace(tmp, out)
    return row, "written"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nifti-root", type=Path, required=True)
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    frame = pd.read_csv(args.labels_csv).reset_index(drop=True)
    required = {"VolumeName", *CT_RATE_LABELS}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"labels CSV is missing columns: {sorted(missing_columns)}")
    names = frame["VolumeName"].astype(str).tolist()
    labels = frame[CT_RATE_LABELS].to_numpy(dtype=np.float32)
    if len(names) != 3039:
        raise ValueError(f"expected 3039 official validation reconstructions, got {len(names)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "valid").mkdir(exist_ok=True)
    np.save(args.out_dir / "labels_valid.npy", labels)
    np.savez(args.out_dir / "meta_valid.npz", files=np.asarray(names, dtype=object), labels=labels)
    items = [(i, name, str(args.nifti_root), str(args.out_dir)) for i, name in enumerate(names)]
    missing = []
    written = cached = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for done, (row, status) in enumerate(pool.map(materialize_one, items), 1):
            if status.startswith("missing:"):
                missing.append({"row": row, "reason": status})
            elif status == "written":
                written += 1
            else:
                cached += 1
            if done % 100 == 0 or done == len(items):
                print(
                    f"official valid cache {done}/{len(items)} "
                    f"(written={written}, cached={cached}, missing={len(missing)})",
                    flush=True,
                )
    if missing:
        (args.out_dir / "missing.json").write_text(json.dumps(missing, indent=2) + "\n")
        raise FileNotFoundError(f"{len(missing)} official NIfTI files are missing")
    expected = [args.out_dir / "valid" / f"vol_{i:06d}.npy" for i in range(len(names))]
    if not all(path.is_file() for path in expected):
        raise RuntimeError("cache pass ended without all volume files")
    (args.out_dir / ".valid.complete").touch()
    print(f"complete: {len(names)} official CT-RATE validation volumes", flush=True)


if __name__ == "__main__":
    main()
