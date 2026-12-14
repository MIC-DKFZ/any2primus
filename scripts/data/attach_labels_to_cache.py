#!/usr/bin/env python3
"""Create a symlink overlay with CT-RATE labels read directly from MLArray metadata."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from any2primus.data.mlarray_ct_rate import CT_RATE_LABELS
from any2primus.data.mlarray_ct_rate_report import _read_source_data_fast

parser = argparse.ArgumentParser()
parser.add_argument("--cache-dir", type=Path, required=True)
parser.add_argument("--mlarray-root", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
for split in ("train", "valid"):
    meta = np.load(args.cache_dir / f"meta_{split}.npz", allow_pickle=True)
    labels = []
    for filename in meta["files"]:
        data = _read_source_data_fast(args.mlarray_root / "imgs" / str(filename)) or {}
        cls = data.get("classification") or {}
        labels.append([float(cls.get(name, 0.0)) for name in CT_RATE_LABELS])
    labels = np.asarray(labels, dtype=np.float32)
    if not labels.any():
        raise RuntimeError(f"{split}: all labels are zero")
    payload = {key: meta[key] for key in meta.files}
    payload["labels"] = labels
    temp = args.out / f".meta_{split}.{os.getpid()}.npz"
    np.savez(temp, **payload)
    temp.replace(args.out / f"meta_{split}.npz")
    np.save(args.out / f"labels_{split}.npy", labels)
    (args.out / f".{split}.complete").touch()
    link = args.out / split
    if not link.exists():
        link.symlink_to((args.cache_dir / split).resolve(), target_is_directory=True)
    print(split, len(labels), int(labels.sum()))
(args.out / ".ready").write_text("labels attached\n")
