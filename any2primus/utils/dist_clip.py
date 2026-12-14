"""Distributed Data Parallel helpers for gathered contrastive (SigLIP/CLIP) training."""

from __future__ import annotations

import math
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.nn.functional as F

_PG_TIMEOUT = timedelta(hours=2)


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def init_distributed(backend: str | None = None) -> tuple[int, int, int]:
    """Initialize a ``torch.distributed`` process group from ``torchrun`` env vars.

    Returns ``(rank, world_size, local_rank)`` and is a no-op returning ``(0, 1, 0)``
    when launched in a single process.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    kwargs: dict = {"backend": backend, "timeout": _PG_TIMEOUT}
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        kwargs["device_id"] = torch.device("cuda", local_rank)
    dist.init_process_group(**kwargs)
    return dist.get_rank(), dist.get_world_size(), local_rank


def cleanup_distributed() -> None:
    if is_dist():
        dist.destroy_process_group()


class _AllGather(torch.autograd.Function):
    """Differentiable all-gather along dim 0 with gradient flow back to local shards."""

    @staticmethod
    def forward(ctx, x):
        ctx.bs = x.shape[0]
        ctx.rank = dist.get_rank()
        out = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(out, x.contiguous())
        return torch.cat(out, dim=0)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        dist.all_reduce(grad, op=dist.ReduceOp.SUM)
        return grad[ctx.rank * ctx.bs : (ctx.rank + 1) * ctx.bs]


def gather_embeddings(
    img_emb: torch.Tensor, txt_emb: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """All-gather image and text embeddings across ranks (identity in single process)."""
    if not is_dist() or get_world_size() == 1:
        return img_emb, txt_emb
    return _AllGather.apply(img_emb), _AllGather.apply(txt_emb)


def distributed_contrastive_loss(
    model, img_local: torch.Tensor, txt_local: torch.Tensor
) -> torch.Tensor:
    """Contrastive loss over the gathered global batch for the local rank shard.

    Under DDP gradient averaging, this produces the exact gradient of a single-process
    full-batch loss and reduces to ``model.compute_loss`` when ``world_size == 1``.
    """
    core = model.module if hasattr(model, "module") else model
    ws = get_world_size()
    rank = get_rank()
    local_b = img_local.shape[0]
    offset = rank * local_b

    img_all, txt_all = gather_embeddings(img_local, txt_local)
    m = img_all.shape[0]
    scale = core.logit_scale.clamp(max=math.log(100.0)).exp()
    idx = torch.arange(local_b, device=img_local.device)

    if core.objective == "siglip":
        logits = scale * img_local @ txt_all.t() + core.logit_bias
        targets = -torch.ones(local_b, m, device=logits.device)
        targets[idx, offset + idx] = 1.0
        return -F.logsigmoid(targets * logits).sum() * (ws / m)

    labels = offset + idx
    li = scale * img_local @ txt_all.t()
    lt = scale * txt_local @ img_all.t()
    return 0.5 * (F.cross_entropy(li, labels) + F.cross_entropy(lt, labels))
