#!/usr/bin/env python3
"""Download CT-RATE (v2 fixed NIfTI volumes, reports, metadata, labels) from Hugging Face.

Dataset: https://huggingface.co/datasets/ibrahimhamamci/CT-RATE

By default this downloads only the files required to reproduce Any2Primus
(``dataset/metadata/*``, ``dataset/radiology_text_reports/*``,
``dataset/multi_abnormality_labels/*``, ``dataset/train_fixed/**``, and
``dataset/valid_fixed/**``), avoiding duplicate legacy volumes and unrelated VQA
assets. Pass ``--include-seg`` to also fetch TotalSegmentator v2 organ masks
(``dataset/ts_seg/ts_total/**``) used for Table 7 segmentation transfer and the
Section 5.2 frozen organ-grid probe.

Usage:
    # Full download (train + valid; ~500 GB)
    python scripts/data/download_ct_rate.py --out data/ct_rate_raw

    # Validation split + metadata only (fast download to test evaluation)
    python scripts/data/download_ct_rate.py --out data/ct_rate_raw --splits valid

    # Include TotalSegmentator masks for segmentation transfer
    python scripts/data/download_ct_rate.py --out data/ct_rate_raw --include-seg
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

CT_RATE_HF_REPO = "ibrahimhamamci/CT-RATE"


def build_allow_patterns(splits: list[str], include_seg: bool) -> list[str]:
    patterns = [
        "dataset/metadata/*",
        "dataset/radiology_text_reports/*",
        "dataset/multi_abnormality_labels/*",
    ]
    if "train" in splits:
        patterns.append("dataset/train_fixed/**")
    if "valid" in splits:
        patterns.append("dataset/valid_fixed/**")
    if include_seg:
        if "train" in splits:
            patterns.append("dataset/ts_seg/ts_total/train_fixed/**")
        if "valid" in splits:
            patterns.append("dataset/ts_seg/ts_total/valid_fixed/**")
    return patterns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Destination directory for raw CT-RATE files (creates <out>/dataset/...).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "valid"),
        default=["train", "valid"],
        help="Which CT-RATE splits to download (default: train valid).",
    )
    parser.add_argument(
        "--include-seg",
        action="store_true",
        help="Also download TotalSegmentator masks under dataset/ts_seg/ts_total/.",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face access token (defaults to HF_TOKEN env var / cached login).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face dataset commit/revision to pin.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Concurrent download workers passed to huggingface_hub.snapshot_download.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    patterns = build_allow_patterns(args.splits, args.include_seg)
    print(f"Downloading {CT_RATE_HF_REPO} -> {args.out}")
    print("Matched patterns:")
    for pat in patterns:
        print(f"  - {pat}")

    snapshot_download(
        repo_id=CT_RATE_HF_REPO,
        repo_type="dataset",
        local_dir=str(args.out),
        allow_patterns=patterns,
        token=args.token,
        revision=args.revision,
        max_workers=args.max_workers,
    )
    print(f"\nDownload complete. Raw CT-RATE dataset directory: {args.out / 'dataset'}")


if __name__ == "__main__":
    main()
