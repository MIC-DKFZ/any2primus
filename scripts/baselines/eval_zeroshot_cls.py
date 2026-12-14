#!/usr/bin/env python3
"""Zero-shot and retrieval from cached external CT-RATE image embeddings.

The image features are produced by :mod:`extract_features`
with each release's own spatial/HU preprocessing.  Re-using them here makes
prompt and retrieval evaluations deterministic and avoids re-reading volumes.
Only CT-CLIP and COLIPRI are handled here; RadFinder/SPECTRE use their native
evaluation CLIs and Jolia has its paired-Qwen evaluator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


CT_RATE_LABELS = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly", "Pericardial effusion",
    "Coronary artery wall calcification", "Hiatal hernia", "Lymphadenopathy", "Emphysema",
    "Atelectasis", "Lung nodule", "Lung opacity", "Pulmonary fibrotic sequela", "Pleural effusion",
    "Mosaic attenuation pattern", "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]


def prompt_groups(label_names: list[str] = CT_RATE_LABELS) -> tuple[list[list[str]], list[list[str]]]:
    positive, negative = [], []
    for label in label_names:
        lower = label[0].lower() + label[1:]
        # This is the p3 condition_not_condition template, not a prompt ensemble.
        positive.append([f"{label}."])
        negative.append([f"Not {lower}."])
    return positive, negative


def load_eval_rows(manifest_path: Path, feature_dir: Path) -> tuple[dict, list[dict], torch.Tensor]:
    manifest = json.loads(manifest_path.read_text())
    items = manifest["items"]
    features = np.load(feature_dir / "features.npy", mmap_mode="r")
    valid = np.load(feature_dir / "valid.npy", mmap_mode="r")
    if len(items) != len(features) or len(valid) != len(items) or not bool(valid.all()):
        raise RuntimeError("feature cache is incomplete or does not match its manifest")
    rows, seen = [], set()
    for index, item in enumerate(items):
        if item["split"] != "test":
            continue
        if "report" in item:
            report = str(item["report"]).strip()
        else:
            report = ""
        # The p3 CT-RATE pool is one MLArray volume per normalized report.
        # Classification-only external datasets (RAD-ChestCT) have no reports.
        if not report and item.get("source_format") == "radchestct_npz_ipl":
            row = dict(item)
            row["feature_row"] = index
            rows.append(row)
            continue
        from mlarray import MLArray

        mla = MLArray.open(item["volume_path"])
        try:
            data = mla.meta.to_mapping()["source"]["data"]
        finally:
            mla.close()
        report = " ".join(
            f"{str(data.get('findings', '') or '').strip()} "
            f"{str(data.get('impression', '') or '').strip()}".split()
        )
        key = report.lower()
        if not report or key in seen:
            continue
        seen.add(key)
        row = dict(item)
        row["report"] = report
        row["feature_row"] = index
        rows.append(row)
    if not rows:
        raise RuntimeError("No deduplicated test rows found")
    selected = np.asarray([row["feature_row"] for row in rows], dtype=np.int64)
    return manifest, rows, F.normalize(torch.from_numpy(np.asarray(features[selected])).float(), dim=-1)


def encode_ctclip(checkpoint: Path, device: torch.device, texts: list[str]) -> torch.Tensor:
    from transformers import BertTokenizer
    from extract_features import _build_ctclip

    # Use the same checkpoint loader as feature extraction.  The release has a
    # harmless legacy position_ids buffer which the old standalone evaluator
    # rejected under current Transformers.
    revision = "5157bdba1437a3aed316dacb1a5b68edf96b9902"
    model = _build_ctclip(checkpoint, device)
    tokenizer = BertTokenizer.from_pretrained(
        "microsoft/BiomedVLP-CXR-BERT-specialized",
        do_lower_case=True,
        revision=revision,
    )
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            tokenized = tokenizer(
                texts[start : start + 32], return_tensors="pt", padding="max_length", truncation=True, max_length=512
            ).to(device)
            encoded = model.text_transformer(tokenized.input_ids, attention_mask=tokenized.attention_mask)[0][:, 0, :]
            embeddings.append(F.normalize(model.to_text_latent(encoded), dim=-1).float().cpu())
    del model
    return F.normalize(torch.cat(embeddings), dim=-1)


def encode_colipri(checkpoint: Path, device: torch.device, texts: list[str]) -> torch.Tensor:
    from colipri import get_processor
    from eval_colipri_ctrate import build_colipri_model

    model, processor = build_colipri_model(device, checkpoint), get_processor()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            token_ids, attention = processor.process_text(texts[start : start + 32])
            embeddings.append(
                model.encode_text(token_ids.to(device), attention.to(device), pool=True, normalize=True).float().cpu()
            )
    del model
    return F.normalize(torch.cat(embeddings), dim=-1)


def retrieval_metrics(image: torch.Tensor, text: torch.Tensor) -> dict[str, float]:
    sim = image @ text.T

    def direction(matrix: torch.Tensor) -> dict[str, float]:
        ranks = (matrix > matrix.diag().unsqueeze(1)).sum(1).cpu().numpy()
        n = len(ranks)
        return {
            "R@1": float((ranks < 1).mean() * 100), "R@5": float((ranks < 5).mean() * 100),
            "R@10": float((ranks < 10).mean() * 100), "mean_rank": float(ranks.mean() + 1),
            "median_rank": float(np.median(ranks) + 1), "auc": float(((n - 1 - ranks) / max(n - 1, 1)).mean()),
        }

    i2t, t2i = direction(sim), direction(sim.T)
    result = {f"{prefix}/{key}": value for prefix, source in (("i2t", i2t), ("t2i", t2i)) for key, value in source.items()}
    result.update({
        "mean_R@1": 0.5 * (i2t["R@1"] + t2i["R@1"]), "mean_R@5": 0.5 * (i2t["R@5"] + t2i["R@5"]),
        "mean_R@10": 0.5 * (i2t["R@10"] + t2i["R@10"]), "mean_auc": 0.5 * (i2t["auc"] + t2i["auc"]),
        "n": int(len(image)),
    })
    return result


def classification_metrics(labels: np.ndarray, scores: np.ndarray, replicates: int,
                           label_names: list[str] = CT_RATE_LABELS) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    auroc, auprc = {}, {}
    for index, label in enumerate(label_names):
        auroc[label] = float(roc_auc_score(labels[:, index], scores[:, index]))
        auprc[label] = float(average_precision_score(labels[:, index], scores[:, index]))
    result = {
        "per_class_auroc": auroc, "mean_auroc": float(np.mean(list(auroc.values()))),
        "per_class_auprc": auprc, "mean_auprc": float(np.mean(list(auprc.values()))),
    }
    rng, values = np.random.default_rng(20260817), []
    for _ in range(replicates):
        sampled = rng.integers(0, len(labels), len(labels))
        values.append(float(np.mean([
            roc_auc_score(labels[sampled, index], scores[sampled, index])
            for index in range(len(label_names)) if len(np.unique(labels[sampled, index])) > 1
        ])))
    result["mean_auroc_bootstrap"] = {
        "replicates": replicates, "seed": 20260817,
        "ci95_low": float(np.percentile(values, 2.5)), "ci95_high": float(np.percentile(values, 97.5)),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("ctclip", "colipri"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    args = parser.parse_args()

    manifest, rows, image = load_eval_rows(args.manifest, args.feature_dir)
    label_names = list(manifest.get("label_names", CT_RATE_LABELS))
    device = torch.device(args.device)
    encoder = encode_ctclip if args.model == "ctclip" else encode_colipri
    positive, negative = prompt_groups(label_names)
    reports = [row["report"] for row in rows if row.get("report")]
    # Load the external text tower once.  It is especially important for
    # CT-CLIP, whose CXR-BERT takes seconds to initialise from network storage.
    text = encoder(
        args.checkpoint,
        device,
        reports + [group[0] for group in positive] + [group[0] for group in negative],
    )
    report_text = text[: len(reports)]
    pos_text = text[len(reports) : len(reports) + len(positive)]
    neg_text = text[len(reports) + len(positive) :]
    labels = np.asarray([row["labels"] for row in rows], dtype=np.float32)
    scores = (image @ F.normalize(pos_text, dim=-1).T) - (image @ F.normalize(neg_text, dim=-1).T)
    payload = {
        "model": args.model, "preprocessing": "released_model_pipeline_v1 from cached embeddings",
        "prompt_template": "condition_not_condition", "n": len(rows),
        "label_names": label_names,
        "retrieval": retrieval_metrics(image, report_text) if reports else None,
        "zero_shot": classification_metrics(labels, scores.numpy(), args.bootstrap_replicates, label_names),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), labels=labels, scores=scores.numpy())
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
