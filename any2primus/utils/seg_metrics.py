"""Soft Dice + cross-entropy loss and global Dice meter for 3D segmentation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceCELoss(nn.Module):
    """Combined soft Dice loss and cross-entropy loss."""

    def __init__(self, num_classes: int, include_bg: bool = False, smooth: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.include_bg = include_bg
        self.smooth = smooth

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        target = target.clamp(0, self.num_classes - 1).long()
        ce = F.cross_entropy(logits, target)

        probs = logits.float().softmax(dim=1)
        pred_sum = probs.sum(dim=(0, 2, 3, 4))
        flat_target = target.reshape(-1)
        true_prob = probs.gather(1, target.unsqueeze(1)).reshape(-1)
        inter = torch.zeros(self.num_classes, device=logits.device, dtype=torch.float32)
        inter.scatter_add_(0, flat_target, true_prob)
        gt_sum = torch.bincount(flat_target, minlength=self.num_classes).float()
        dice = (2 * inter + self.smooth) / (pred_sum + gt_sum + self.smooth)
        sel = dice if self.include_bg else dice[1:]
        dice_loss = 1.0 - sel.mean()

        total = ce + dice_loss
        return total, {"ce": ce.detach(), "dice": dice_loss.detach()}


class DiceMeter:
    """Accumulates global per-class intersection and volume counts over a validation set."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.inter = np.zeros(num_classes, dtype=np.float64)
        self.pred = np.zeros(num_classes, dtype=np.float64)
        self.gt = np.zeros(num_classes, dtype=np.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits.argmax(dim=1).reshape(-1)
        tgt = target.clamp(0, self.num_classes - 1).reshape(-1)
        c = self.num_classes
        self.pred += np.bincount(pred.cpu().numpy(), minlength=c)[:c]
        self.gt += np.bincount(tgt.cpu().numpy(), minlength=c)[:c]
        match = pred[pred == tgt]
        self.inter += np.bincount(match.cpu().numpy(), minlength=c)[:c]

    def compute(self, smooth: float = 1e-6) -> dict:
        dice = (2 * self.inter + smooth) / (self.pred + self.gt + smooth)
        present = self.gt > 0
        fg = present.copy()
        fg[0] = False
        mean_fg = float(dice[fg].mean()) if fg.any() else 0.0
        return {
            "mean_fg_dice": mean_fg,
            "per_class_dice": dice,
            "present": present,
            "n_fg_present": int(fg.sum()),
        }


def format_dice_table(metrics: dict, title: str = "", top_k: int = 15) -> str:
    dice = metrics["per_class_dice"]
    present = metrics["present"]
    idx = [i for i in range(1, len(dice)) if present[i]]
    idx_sorted = sorted(idx, key=lambda i: dice[i], reverse=True)
    lines = []
    if title:
        lines.append(f"=== {title} ===")
    lines.append(
        f"mean foreground Dice = {metrics['mean_fg_dice']:.4f} "
        f"over {metrics['n_fg_present']} present classes"
    )
    if idx_sorted:
        best = idx_sorted[:top_k]
        worst = idx_sorted[-top_k:]
        lines.append("  top:   " + "  ".join(f"c{i}:{dice[i]:.3f}" for i in best))
        lines.append("  worst: " + "  ".join(f"c{i}:{dice[i]:.3f}" for i in worst))
    return "\n".join(lines)
