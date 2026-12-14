#!/usr/bin/env python3
"""Download pinned public baseline checkpoints (CT-CLIP, COLIPRI, Jolia, RadFinder) from Hugging Face.

Writes an ``assets.json`` manifest mapping model names to their local paths for
use by the baseline reproduction scripts in ``scripts/baselines/``.

Usage:
    python scripts/baselines/download_baselines.py --out data/external_baselines
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

COLIPRI_REVISION = "be872ebec5c62894cf183b09835ec6fd7be537f5"
CXR_BERT_REVISION = "5157bdba1437a3aed316dacb1a5b68edf96b9902"
RADFINDER_REVISION = "fa74969fcbb7857b7c8792e09b20463f43329050"
CT_RATE_REVISION = "deeca4d89e9f978d4d1bccd88a55071ddbb146bb"
JOLIA_REVISION = "261abf87b0b1d77e74a75ecf0d6e0ca04043fb01"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Output directory for assets.json and local snapshots")
    parser.add_argument("--token", default=None, help="Optional Hugging Face access token")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    assets = {
        "ctclip": hf_hub_download(
            "ibrahimhamamci/CT-RATE",
            "models/CT-CLIP-Related/CT-CLIP_v2.pt",
            repo_type="dataset",
            revision=CT_RATE_REVISION,
            token=args.token,
        ),
        "colipri": hf_hub_download(
            "microsoft/colipri",
            "model.safetensors",
            revision=COLIPRI_REVISION,
            token=args.token,
        ),
        "radfinder": snapshot_download(
            "lmb-freiburg/radfinder",
            revision=RADFINDER_REVISION,
            token=args.token,
        ),
        "cxr_bert": snapshot_download(
            "microsoft/BiomedVLP-CXR-BERT-specialized",
            revision=CXR_BERT_REVISION,
            token=args.token,
        ),
        "jolia": snapshot_download(
            "raidium/Jolia",
            revision=JOLIA_REVISION,
            local_dir=str(args.out / "jolia_snapshot"),
            token=args.token,
        ),
    }
    manifest_path = args.out / "assets.json"
    manifest_path.write_text(json.dumps(assets, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(assets, indent=2))


if __name__ == "__main__":
    main()
