#!/usr/bin/env python3
"""Attach raw CT-RATE report text to an existing ``precompute_clip.py`` cache.

``precompute_clip.py`` caches (per split) ``vol_{idx:06d}.npy`` volumes plus a
``meta_{split}.npz`` sidecar with a ``files`` array (the source ``.mla``
filename for each cached row) — but not the raw report text, since it was only
ever needed as a distillation *target embedding*. Itemized-CLIP training needs
the actual report string per row (to split it into supervision items), so this
script does a one-time, resumable join: for each cached row's filename, read
just the ``.mla`` metadata (no volume decode) and extract the report text,
writing ``reports_{split}.json`` (a flat list of strings, same row order as
the ``.npy``/``meta_{split}.npz`` cache) alongside the existing cache.

This does NOT rebuild ``MLArrayCTRateReportDataset`` (which would require
matching the original img_size/num_slices/hu_preset config just to read text
that doesn't depend on any of that) — it reads report text directly via the
same lightweight helpers the dataset itself uses for its construction-time
text scan.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate_report import _extract_text, _read_source_data_fast



def attach_reports(
    cache_dir: Path, mlarray_root: Path, split: str, text_field: str, flush_every: int = 500
) -> Path:
    meta_path = cache_dir / f"meta_{split}.npz"
    if not meta_path.exists():
        raise FileNotFoundError(f"missing {meta_path}; run precompute_clip.py first")
    meta = np.load(meta_path, allow_pickle=True)
    files = [str(f) for f in meta["files"]]
    n = len(files)

    out_path = cache_dir / f"reports_{split}.json"
    # Row-level resume: a prior (possibly walltime-killed) pass may have
    # written a prefix of real rows padded with "" placeholders for the rest
    # -- only recompute the empty rows, don't restart the whole split.
    reports: list[str] = [""] * n
    if out_path.exists():
        existing = json.loads(out_path.read_text())
        if len(existing) == n:
            reports = existing
            n_done = sum(1 for r in reports if r)
            if n_done == n:
                print(f"{split}: reports already attached ({n} rows, all non-empty)", flush=True)
                return out_path
            print(f"{split}: resuming from {n_done}/{n} previously attached rows", flush=True)
        else:
            print(f"{split}: existing {out_path.name} has {len(existing)} rows, "
                  f"expected {n}; recomputing all", flush=True)

    def _flush():
        tmp = out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(reports))
        tmp.replace(out_path)

    imgs_dir = mlarray_root / "imgs"
    todo = [i for i in range(n) if not reports[i]]
    n_empty = 0
    for count, i in enumerate(tqdm(todo, desc=f"reports/{split}"), start=1):
        try:
            data = _read_source_data_fast(imgs_dir / files[i])
            text = _extract_text(data, text_field)
        except Exception:
            text = ""
        if not text:
            n_empty += 1
        reports[i] = text or " "  # non-empty placeholder marks the row "attempted"
        if count % flush_every == 0:
            _flush()

    if n_empty:
        print(f"{split}: {n_empty}/{n} rows had empty report text "
              f"(text_field={text_field!r}) — check the source .mla metadata", flush=True)

    _flush()
    print(f"{split}: wrote {out_path} ({n} rows, {n - n_empty} non-placeholder)", flush=True)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, type=Path,
                     help="precompute_clip.py cache root (holds meta_{split}.npz)")
    ap.add_argument("--mlarray-root", required=True, type=Path,
                     help="CT-RATE mlarray root (holds imgs/)")
    ap.add_argument("--text-field", default="findings_impression")
    ap.add_argument("--splits", default="train,valid")
    args = ap.parse_args()

    for split in args.splits.split(","):
        attach_reports(args.cache_dir, args.mlarray_root, split, args.text_field)


if __name__ == "__main__":
    main()
