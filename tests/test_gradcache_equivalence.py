"""Verify that GradCache with RNG replay matches a single full-batch SigLIP step."""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "train"))
import train_teacher as tt


class _TinyDualEncoder(nn.Module):
    def __init__(self, dim: int = 16, proj_dim: int = 8):
        super().__init__()
        self.objective = "siglip"
        self.img = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(0.25), nn.Linear(dim, proj_dim))
        self.txt = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(0.25), nn.Linear(dim, proj_dim))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img(x), dim=-1)

    def encode_text(self, ids: torch.Tensor, _attn: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.txt(ids), dim=-1)

    def compute_loss(self, out: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
        logits = scale * out["img_emb"] @ out["txt_emb"].t() + self.logit_bias
        n = logits.shape[0]
        targets = 2 * torch.eye(n, device=logits.device) - 1.0
        loss = -F.logsigmoid(targets * logits).sum() / n
        return {"total": loss}

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]


def test_gradcache_matches_full_batch_update() -> None:
    torch.manual_seed(123)
    m_full = _TinyDualEncoder()
    m_gc = copy.deepcopy(m_full)

    # 8 samples split into 4 micro-batches of 2.
    xs = [torch.randn(2, 16) for _ in range(4)]
    ts = [torch.randn(2, 16) for _ in range(4)]
    am = [torch.ones(2, 16) for _ in range(4)]

    # Reference full-batch step replaying the exact same per-chunk dropout draws
    # as GradCache phase 1 / phase 2.
    opt_full = torch.optim.SGD(m_full.parameters(), lr=0.1)
    opt_gc = torch.optim.SGD(m_gc.parameters(), lr=0.1)

    torch.manual_seed(999)
    imgs, txts = [], []
    for x, t, a in zip(xs, ts, am):
        imgs.append(m_full.encode_image(x))
        txts.append(m_full.encode_text(t, a))
    loss_full = m_full.compute_loss({"img_emb": torch.cat(imgs), "txt_emb": torch.cat(txts)})["total"]
    loss_full.backward()
    nn.utils.clip_grad_norm_(m_full.trainable_parameters(), max_norm=1.0)
    opt_full.step()

    torch.manual_seed(999)
    buf = list(zip(xs, ts, am))
    scaler = GradScaler("cuda", enabled=False)
    loss_gc, _ = tt._gradcache_step(m_gc, buf, opt_gc, scaler, use_amp=False, amp_dt=torch.float32)

    assert abs(loss_gc - loss_full.item()) < 1e-5
    for (n1, p1), (n2, p2) in zip(m_full.named_parameters(), m_gc.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-5), f"mismatch in parameter {n1}"
