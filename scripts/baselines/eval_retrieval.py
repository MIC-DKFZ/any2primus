#!/usr/bin/env python3
"""Evaluate released external model embeddings on an immutable CT-RATE pool.

Image features are read from ``scripts/baselines/extract_features.py``'s
resumable cache.  Text features are encoded here with the matching released
text tower, so both retrieval directions use the model's native shared space.
Reports are deduplicated by normalized text; a duplicated report is a valid
positive for every image carrying it.

``--model colipri`` computes both image and text embeddings directly via the
official ``colipri.processor`` pipeline (``--mlarray-root``, no
``--feature-dir`` cache needed) to match the released preprocessing exactly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _duplicate_aware_metrics(image: torch.Tensor, text: torch.Tensor, reports: list[str]):
    image, text = F.normalize(image.float(), dim=-1), F.normalize(text.float(), dim=-1)
    normalized = [" ".join(str(value).lower().split()) for value in reports]
    lookup, labels, first = {}, [], []
    for row, report in enumerate(normalized):
        if report not in lookup:
            lookup[report] = len(first)
            first.append(row)
        labels.append(lookup[report])
    unique_text = text[first]
    sim_i2t = image @ unique_text.T
    target = torch.as_tensor(labels, dtype=torch.long)
    ranks_i2t = (sim_i2t > sim_i2t[torch.arange(len(image)), target, None]).sum(1).cpu().numpy()
    sim_t2i = unique_text @ image.T
    ranks_t2i = []
    for report_index in range(len(first)):
        positives = np.flatnonzero(np.asarray(labels) == report_index)
        best = sim_t2i[report_index, positives].max()
        ranks_t2i.append(int((sim_t2i[report_index] > best).sum()))
    ranks_t2i = np.asarray(ranks_t2i, dtype=np.int64)

    def summarize(ranks: np.ndarray) -> dict[str, float]:
        n = len(ranks)
        return {
            "R@1": float(np.mean(ranks < 1) * 100),
            "R@5": float(np.mean(ranks < 5) * 100),
            "R@10": float(np.mean(ranks < 10) * 100),
            "mean_rank": float(np.mean(ranks) + 1),
            "median_rank": float(np.median(ranks) + 1),
            "auc": float(np.mean((n - 1 - ranks) / max(n - 1, 1))),
        }

    i2t, t2i = summarize(ranks_i2t), summarize(ranks_t2i)
    metrics = {f"{direction}/{key}": value for direction, values in (("i2t", i2t), ("t2i", t2i)) for key, value in values.items()}
    metrics.update({
        "mean_R@1": (i2t["R@1"] + t2i["R@1"]) / 2,
        "mean_R@5": (i2t["R@5"] + t2i["R@5"]) / 2,
        "mean_R@10": (i2t["R@10"] + t2i["R@10"]) / 2,
        "mean_auc": (i2t["auc"] + t2i["auc"]) / 2,
        "n_images": int(len(image)),
        "n_unique_reports": int(len(first)),
    })
    return metrics, ranks_i2t, ranks_t2i, np.asarray(first, dtype=np.int64)


def _colipri_official_embeddings(
    items: list[dict], mlarray_root: Path, checkpoint: Path, device: torch.device, batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Image + text embeddings straight from the released colipri API.

    Reuses ``scripts/baselines/extract_features.py``'s already-correct model
    loader and image preprocessing (``_build_colipri``/``_colipri_input``,
    which use the real ``colipri.processor`` -- no manual reimplementation),
    so there is nothing here for a future orientation/rounding bug to hide in.
    """
    from colipri.processor import get_processor
    from extract_features import _build_colipri, _colipri_input, _load_mla_with_affine

    model = _build_colipri(checkpoint, device)
    processor = get_processor()
    imgs_dir = Path(mlarray_root) / "imgs"

    img_out, txt_out = [], []
    batch_images: list[torch.Tensor] = []
    batch_reports: list[str] = []

    def flush() -> None:
        if not batch_images:
            return
        x = torch.cat(batch_images).to(device)
        with torch.inference_mode():
            img_out.append(model.encode_image(x, pool=True, project=True, normalize=True).float().cpu())
            ids, mask = processor.process_text(batch_reports)
            txt_out.append(model.encode_text(ids.to(device), mask.to(device), pool=True, normalize=True).float().cpu())
        batch_images.clear()
        batch_reports.clear()

    for item in items:
        volume, _spacing, affine = _load_mla_with_affine(str(imgs_dir / item["filename"]))
        batch_images.append(_colipri_input(volume, affine))
        batch_reports.append(str(item["report"]))
        if len(batch_images) == batch_size:
            flush()
    flush()
    return torch.cat(img_out), torch.cat(txt_out)


def _load_rows(manifest_path: Path, feature_dir: Path):
    manifest = json.loads(manifest_path.read_text())
    items = manifest["items"]
    features = np.load(feature_dir / "features.npy", mmap_mode="r")
    valid = np.load(feature_dir / "valid.npy", mmap_mode="r")
    if features.shape[0] != len(items) or valid.shape != (len(items),) or not bool(valid.all()):
        raise RuntimeError(f"incomplete feature cache: {feature_dir}")
    reports = [str(item.get("report", "")) for item in items]
    if any(not report.strip() for report in reports):
        raise RuntimeError("manifest contains an empty report")
    return manifest, items, F.normalize(torch.from_numpy(np.asarray(features)).float(), dim=-1), reports


def _encode_text(model_name: str, checkpoint: Path | None, hf_model: str | None, revision: str, texts: list[str], device: torch.device, batch_size: int) -> torch.Tensor:
    # colipri never reaches here -- main() computes both its embeddings
    # directly via _colipri_official_embeddings instead.
    if model_name == "ctclip":
        from eval_zeroshot_cls import encode_ctclip

        if checkpoint is None:
            raise ValueError(f"--checkpoint is required for {model_name}")
        return encode_ctclip(checkpoint, device, texts)
    if model_name == "radfinder":
        from extract_features import _load_radfinder
        from transformers import AutoTokenizer

        model, _snapshot = _load_radfinder(hf_model or "lmb-freiburg/radfinder", revision, device)
        # The RadFinder checkpoint revision and its BERT tokenizer revision
        # are independent; the tokenizer is already pinned in the external
        # environment's HF cache.
        tokenizer = AutoTokenizer.from_pretrained(model.config.text_tokenizer_name)
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                tok = tokenizer(texts[start : start + batch_size], padding=True, truncation=True, return_tensors="pt")
                outputs.append(F.normalize(model.encode_text(tok["input_ids"].to(device), tok["attention_mask"].to(device)), dim=-1).float().cpu())
        return F.normalize(torch.cat(outputs), dim=-1)
    if model_name == "jolia":
        from extract_features import _load_jolia as _load_jolia_with_preprocessor

        model, _preprocessor, snapshot = _load_jolia_with_preprocessor(hf_model or "raidium/Jolia", revision, device)
        import sys
        sys.path.insert(0, snapshot)
        from text_encoder_jolia import JoliaTextEncoder

        encoder = JoliaTextEncoder.from_pretrained(model.text_encoder_id, dtype=torch.bfloat16).to(device).eval()
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                pooled = encoder(texts[start : start + batch_size])
                outputs.append(model.encode_text(pooled).float().cpu())
        return F.normalize(torch.cat(outputs), dim=-1)
    raise ValueError(model_name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("ctclip", "colipri", "radfinder", "jolia"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--feature-dir", type=Path,
                        help="pre-built scripts/baselines/extract_features.py cache; not used "
                             "for --model colipri, which computes embeddings directly")
    parser.add_argument("--mlarray-root", type=Path,
                        help="required for --model colipri: CT-RATE MLArray root (parent of imgs/)")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--hf-model")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--text-batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=None, help="smoke-test cap, colipri path only")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    if args.model == "colipri":
        if args.mlarray_root is None or args.checkpoint is None:
            parser.error("--model colipri requires --mlarray-root and --checkpoint")
        manifest = json.loads(args.manifest.read_text())
        items = manifest["items"]
        if args.max_samples is not None:
            items = items[: args.max_samples]
        reports = [str(item["report"]) for item in items]
        image, text = _colipri_official_embeddings(
            items, args.mlarray_root, args.checkpoint, device, args.text_batch_size
        )
    else:
        if args.feature_dir is None:
            parser.error(f"--feature-dir is required for --model {args.model}")
        manifest, items, image, reports = _load_rows(args.manifest, args.feature_dir)
        text = _encode_text(args.model, args.checkpoint, args.hf_model, args.revision, reports, device, args.text_batch_size)

    metrics, ranks_i2t, ranks_t2i, first = _duplicate_aware_metrics(image, text, reports)
    payload = {
        "model": args.model,
        "manifest": str(args.manifest),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "feature_dir": str(args.feature_dir) if args.feature_dir else None,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(args.output.with_suffix(".npz"), img_embs=image.numpy(), txt_embs=text.numpy(), reports=np.asarray(reports), i2t_ranks=ranks_i2t, t2i_ranks=ranks_t2i, t2i_report_rows=first)
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
