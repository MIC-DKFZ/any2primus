"""Multi-label classification metrics (per-class and macro AUROC)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auroc(
    labels: np.ndarray,
    preds: np.ndarray,
    label_names: list[str] | None = None,
    min_positive: int = 5,
) -> dict[str, float]:
    """Compute per-class and macro mean AUROC."""
    if labels.ndim == 1:
        labels = labels[:, None]
        preds = preds[:, None]

    num_classes = labels.shape[1]
    if label_names is None:
        label_names = [f"class_{i}" for i in range(num_classes)]

    results: dict[str, float] = {}
    valid_aucs: list[float] = []

    for i, name in enumerate(label_names):
        n_pos = int(labels[:, i].sum())
        if n_pos < min_positive or n_pos == len(labels):
            results[name] = float("nan")
            continue
        auc = float(roc_auc_score(labels[:, i], preds[:, i]))
        results[name] = auc
        valid_aucs.append(auc)

    results["mean_auroc"] = float(np.mean(valid_aucs)) if valid_aucs else float("nan")
    return results


def format_auroc_table(results: dict[str, float], title: str = "") -> str:
    lines = []
    if title:
        lines.append(title)
        lines.append("=" * max(len(title), 50))
    for k, v in results.items():
        if k == "mean_auroc":
            continue
        val_str = f"{v:.4f}" if not np.isnan(v) else "  N/A "
        lines.append(f"  {k:<45s} {val_str}")
    mean = results.get("mean_auroc", float("nan"))
    lines.append("-" * 52)
    lines.append(f"  {'Mean AUROC':<45s} {mean:.4f}")
    return "\n".join(lines)
