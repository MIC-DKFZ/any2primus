#!/usr/bin/env python3
"""Jolia zero-shot classification on cached RAD-ChestCT image embeddings."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel

from eval_zeroshot_cls import classification_metrics, prompt_groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--jolia-snapshot", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    names = list(manifest["label_names"])
    features = np.load(args.feature_dir / "features.npy", mmap_mode="r")
    valid = np.load(args.feature_dir / "valid.npy", mmap_mode="r")
    if len(features) != len(manifest["items"]) or not bool(valid.all()):
        raise RuntimeError("incomplete or misaligned Jolia feature cache")
    rows = [index for index, item in enumerate(manifest["items"]) if item["split"] == "test"]
    image = F.normalize(torch.from_numpy(np.asarray(features[rows])).float(), dim=-1)
    labels = np.asarray([manifest["items"][index]["labels"] for index in rows], dtype=np.float32)
    device = torch.device("cuda")
    model = AutoModel.from_pretrained(
        args.jolia_snapshot, trust_remote_code=True, dtype=torch.float32
    ).to(device).eval()
    sys.path.insert(0, args.jolia_snapshot)
    from text_encoder_jolia import JoliaTextEncoder

    text_encoder = JoliaTextEncoder.from_pretrained(model.text_encoder_id, dtype=torch.bfloat16).to(device).eval()
    positive, negative = prompt_groups(names)
    texts = [group[0] for group in positive] + [group[0] for group in negative]
    encoded = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            pooled = text_encoder(texts[start:start + 8])
            encoded.append(model.encode_text(pooled).float().cpu())
    text = F.normalize(torch.cat(encoded), dim=-1)
    scores = image @ text[:len(names)].T - image @ text[len(names):].T
    metrics = classification_metrics(labels, scores.numpy(), args.bootstrap_replicates, names)
    payload = {"model": "Jolia", "n": len(rows), "label_names": names,
               "prompt_template": "condition_not_condition", "zero_shot": metrics}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"mean_auroc": metrics["mean_auroc"], "mean_auprc": metrics["mean_auprc"]}), flush=True)


if __name__ == "__main__":
    main()
