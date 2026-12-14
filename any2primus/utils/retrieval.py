"""Cross-modal retrieval metrics (image-to-text and text-to-image R@K, rank, AUC)."""

from __future__ import annotations

import numpy as np
import torch


def _ranks(sim: torch.Tensor) -> np.ndarray:
    diag = sim.diag().unsqueeze(1)
    ranks = (sim > diag).sum(dim=1)
    return ranks.cpu().numpy().astype(np.int64)


def _recall_summary(ranks: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    n = len(ranks)
    out = {f"R@{k}": float((ranks < k).mean() * 100.0) for k in ks}
    out["median_rank"] = float(np.median(ranks) + 1)
    out["mean_rank"] = float(ranks.mean() + 1)
    out["auc"] = float(((n - 1 - ranks) / max(n - 1, 1)).mean())
    return out


def compute_retrieval_metrics(
    img_emb: torch.Tensor,
    txt_emb: torch.Tensor,
    ks=(1, 5, 10),
) -> dict[str, float]:
    """Compute bidirectional retrieval metrics for L2-normalized paired embeddings."""
    img_emb = img_emb.float()
    txt_emb = txt_emb.float()
    sim = img_emb @ txt_emb.t()

    i2t = _recall_summary(_ranks(sim), ks)
    t2i = _recall_summary(_ranks(sim.t()), ks)

    metrics: dict[str, float] = {}
    for k, v in i2t.items():
        metrics[f"i2t/{k}"] = v
    for k, v in t2i.items():
        metrics[f"t2i/{k}"] = v
    metrics["mean_R@1"] = 0.5 * (i2t["R@1"] + t2i["R@1"])
    metrics["mean_R@5"] = 0.5 * (i2t["R@5"] + t2i["R@5"])
    metrics["mean_R@10"] = 0.5 * (i2t["R@10"] + t2i["R@10"])
    metrics["mean_auc"] = 0.5 * (i2t["auc"] + t2i["auc"])
    metrics["n"] = float(sim.shape[0])
    return metrics


def format_retrieval_table(metrics: dict[str, float], title: str = "") -> str:
    lines: list[str] = []
    if title:
        lines.append(title)
        lines.append("=" * max(len(title), 58))
    lines.append(f"  {'direction':<14s}{'R@1':>8s}{'R@5':>8s}{'R@10':>8s}{'medR':>8s}{'AUC':>8s}")
    lines.append("  " + "-" * 52)
    for d, label in (("i2t", "image->text"), ("t2i", "text->image")):
        lines.append(
            f"  {label:<14s}"
            f"{metrics.get(f'{d}/R@1', float('nan')):>8.2f}"
            f"{metrics.get(f'{d}/R@5', float('nan')):>8.2f}"
            f"{metrics.get(f'{d}/R@10', float('nan')):>8.2f}"
            f"{metrics.get(f'{d}/median_rank', float('nan')):>8.0f}"
            f"{metrics.get(f'{d}/auc', float('nan')):>8.4f}"
        )
    lines.append("  " + "-" * 52)
    lines.append(
        f"  {'mean':<14s}"
        f"{metrics.get('mean_R@1', float('nan')):>8.2f}"
        f"{metrics.get('mean_R@5', float('nan')):>8.2f}"
        f"{metrics.get('mean_R@10', float('nan')):>8.2f}"
        f"{'':>8s}"
        f"{metrics.get('mean_auc', float('nan')):>8.4f}"
        f"  (n={int(metrics.get('n', 0))})"
    )
    return "\n".join(lines)
