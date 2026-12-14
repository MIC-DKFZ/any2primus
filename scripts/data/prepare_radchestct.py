#!/usr/bin/env python3
"""Build the immutable RAD-ChestCT benchmark manifest and Primus cache.

The public release stores one ``ct`` array per NPZ in (I, P, L)/(D, H, W)
order at 0.8-mm isotropic spacing.  Split membership is encoded by the scan ID
prefix (trn/val/tst).  The compact 14-label CSV used here is the public HLIP
standard mapping and contains all 3,630 released scans.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


LABEL_NAMES = [
    "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion", "Peribronchial thickening",
    "Consolidation", "Bronchiectasis", "Interlobular septal thickening",
    "Cardiomegaly", "Pericardial effusion", "Hiatal hernia", "Calcification",
]
SPLIT_BY_PREFIX = {"trn": "train", "val": "val", "tst": "test"}
EXPECTED_COUNTS = {"train": 2286, "val": 984, "test": 360}


def _scan_path(root: Path, scan_id: str) -> Path:
    candidates = (root / f"{scan_id}.npz", root / "npz" / f"{scan_id}.npz")
    return next((path for path in candidates if path.is_file()), candidates[0])


def _load_rows(labels_csv: Path, scans_root: Path) -> list[dict]:
    with labels_csv.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in ["NoteAcc_DEID", *LABEL_NAMES] if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"label CSV is missing columns: {missing}")
        rows = []
        for row in reader:
            scan_id = row["NoteAcc_DEID"].strip()
            prefix = scan_id[:3].lower()
            if prefix not in SPLIT_BY_PREFIX:
                raise ValueError(f"cannot infer split from scan ID {scan_id!r}")
            labels = [float(row[name]) for name in LABEL_NAMES]
            if any(value not in (0.0, 1.0) for value in labels):
                raise ValueError(f"non-binary labels for {scan_id}")
            rows.append({
                "filename": f"{scan_id}.npz",
                "scan_id": scan_id,
                "volume_path": str(_scan_path(scans_root, scan_id)),
                "split": SPLIT_BY_PREFIX[prefix],
                "labels": labels,
                "spacing": [0.8, 0.8, 0.8],
                "source_format": "radchestct_npz_ipl",
            })
    rows.sort(key=lambda item: (list(EXPECTED_COUNTS).index(item["split"]), item["scan_id"]))
    return rows


def _identity(rows: list[dict]) -> str:
    stable = [{key: row[key] for key in ("scan_id", "split", "labels")} for row in rows]
    return hashlib.sha256(json.dumps(stable, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _center_crop_pad(array: np.ndarray, size: int = 160, pad_value: float = -1000.0) -> np.ndarray:
    slices, pads = [], []
    for current in array.shape:
        start = max((current - size) // 2, 0)
        stop = min(start + size, current)
        slices.append(slice(start, stop))
        missing = size - (stop - start)
        pads.append((missing // 2, missing - missing // 2))
    return np.pad(array[tuple(slices)], pads, constant_values=pad_value)


def _prepare_one(task: tuple[str, str]) -> tuple[str, tuple[int, int, int]]:
    source_s, target_s = task
    source, target = Path(source_s), Path(target_s)
    if target.is_file():
        cached = np.load(target, mmap_mode="r")
        if cached.shape == (160, 160, 160):
            return target.name, tuple(cached.shape)
    with np.load(source) as archive:
        if "ct" not in archive:
            raise KeyError(f"missing 'ct' array in {source}")
        volume = np.asarray(archive["ct"], dtype=np.float32)
    if volume.ndim != 3:
        raise ValueError(f"unexpected volume shape in {source}: {volume.shape}")
    # 0.8 mm -> 2.0 mm; the released array is already (D,H,W).
    shape = tuple(max(1, int(round(length * 0.8 / 2.0))) for length in volume.shape)
    resampled = F.interpolate(
        torch.from_numpy(volume)[None, None], size=shape, mode="trilinear", align_corners=False
    )[0, 0].numpy()
    cropped = _center_crop_pad(resampled)
    normalized = np.clip(cropped, -1000.0, 200.0)
    normalized = ((normalized + 1000.0) / 600.0 - 1.0).astype(np.float16)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(f".tmp.{os.getpid()}.npy")
    np.save(temporary, normalized)
    temporary.replace(target)
    return target.name, tuple(normalized.shape)


RADCHEST_LABELS_URL = "https://raw.githubusercontent.com/Zch0414/hlip/691297f7fcbedfeecea5387cd8e3a79057a82fbe/data/rad_chestct/rad_chestct_labels.csv"
RADCHEST_LABELS_SHA256 = "d59afc93381e3f88a8b37ebdd50916402915b5dc37379aefafea70044c9abbb1"


def download_labels_csv(out_path: Path) -> Path:
    data = urllib.request.urlopen(RADCHEST_LABELS_URL, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != RADCHEST_LABELS_SHA256:
        raise RuntimeError(f"RAD-ChestCT label digest mismatch: {digest}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(out_path)
    print(f"Downloaded RAD-ChestCT labels ({len(data)} bytes) -> {out_path}", flush=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels-csv", type=Path, required=True)
    parser.add_argument("--download-labels", action="store_true", help="Download official 14-label CSV if missing")
    parser.add_argument("--scans-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true", help="only for synthetic smoke tests")
    args = parser.parse_args()

    if args.download_labels and not args.labels_csv.is_file():
        download_labels_csv(args.labels_csv)

    rows = _load_rows(args.labels_csv, args.scans_root)
    counts = {split: sum(row["split"] == split for row in rows) for split in EXPECTED_COUNTS}
    if not args.allow_partial and counts != EXPECTED_COUNTS:
        raise RuntimeError(f"unexpected public split counts: {counts}; expected {EXPECTED_COUNTS}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": "RAD-ChestCT public release",
        "protocol": "HLIP standard 14-label mapping",
        "label_names": LABEL_NAMES,
        "split_counts": counts,
        "manifest_sha256": _identity(rows),
        "items": rows,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.out_dir / "label_names.json").write_text(json.dumps(LABEL_NAMES, indent=2) + "\n")
    print(f"manifest: {counts}, sha256={manifest['manifest_sha256']}", flush=True)
    if args.manifest_only:
        return

    missing = [row["volume_path"] for row in rows if not Path(row["volume_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} RAD-ChestCT NPZ files are missing; first: {missing[0]}")
    cache = args.out_dir / "primus_2mm_160"
    tasks = []
    split_rows: dict[str, list[dict]] = {split: [] for split in EXPECTED_COUNTS}
    for row in rows:
        split_rows[row["split"]].append(row)
    for split, selected in split_rows.items():
        cache_split = "valid" if split == "val" else split
        labels = np.asarray([row["labels"] for row in selected], dtype=np.float32)
        (cache / cache_split).mkdir(parents=True, exist_ok=True)
        np.save(cache / f"labels_{cache_split}.npy", labels)
        np.savez_compressed(cache / f"meta_{cache_split}.npz", files=np.asarray([row["filename"] for row in selected]))
        for index, row in enumerate(selected):
            tasks.append((row["volume_path"], str(cache / cache_split / f"vol_{index:06d}.npy")))
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for completed, _ in enumerate(executor.map(_prepare_one, tasks), 1):
            if completed % 100 == 0 or completed == len(tasks):
                print(f"cached {completed}/{len(tasks)}", flush=True)
    for cache_split in ("train", "valid", "test"):
        (cache / f".{cache_split}.complete").write_text(manifest["manifest_sha256"] + "\n")
    print(f"Primus cache complete: {cache}", flush=True)


if __name__ == "__main__":
    main()
