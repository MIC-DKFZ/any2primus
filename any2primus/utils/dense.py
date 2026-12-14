"""Dense spatial patch-token pooling for cross-dimensional distillation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def pool_dense_patch_tokens(patch_tokens: torch.Tensor, grid_size: int) -> torch.Tensor:
    """Pool ``(B, S, N, D)`` slice-patch tokens into an aligned ``(B, G, G, G, D)`` 3D grid."""
    if patch_tokens.ndim != 4:
        raise ValueError(f"expected (B, S, N, D) patch tokens, got {patch_tokens.shape}")
    b, slices, n, dim = patch_tokens.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"teacher patch count {n} is not a square grid")
    teacher_grid = patch_tokens.reshape(b, slices, side, side, dim)
    teacher_grid = teacher_grid.permute(0, 4, 1, 2, 3)
    dense = F.adaptive_avg_pool3d(teacher_grid.float(), grid_size)
    return dense.permute(0, 2, 3, 4, 1)
