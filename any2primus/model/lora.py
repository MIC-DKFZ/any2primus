import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """LoRA adapter for nn.Linear layers (applied to QKV and output projections).

    ``use_nora`` implements NoRA (https://github.com/Joluck/NoRA, Kang et al.
    2026 "Normalized Low-Rank Adaptation"): each row of ``lora_A`` (one of the
    ``rank`` input-projection directions) is L2-normalized to the unit sphere,
    decoupling direction (A) from magnitude (carried entirely by ``lora_B``
    and ``scale``). ``True`` renormalizes on every forward (gradients flow
    through the normalization, so ``lora_A`` itself never leaves the unit
    sphere); ``"init"`` normalizes once after initialization and afterwards
    behaves as plain LoRA. The NoRA authors recommend ``alpha == rank`` (unit
    scale) since ``B`` alone governs update magnitude.
    """

    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        use_nora: bool | str = False,
    ):
        super().__init__()
        if rank < 1:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if use_nora not in (False, True, "init"):
            raise ValueError(f"use_nora must be False, True, or 'init', got {use_nora!r}")
        self.linear = linear
        self.rank = rank
        self.scale = alpha / rank
        self.use_nora = use_nora
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        in_f, out_f = linear.in_features, linear.out_features
        # Allocate adapters on the same device as the wrapped projection.  The
        # downstream CT-RATE classifier enables LoRA after moving the student
        # to CUDA; allocating the new parameters with the default device would
        # otherwise leave them on CPU and fail on the first forward pass.
        # Keep adapter masters in fp32; ``forward`` casts views to the input
        # dtype for mixed-precision execution.
        adapter_device = linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=adapter_device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=adapter_device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if self.use_nora:
            with torch.no_grad():
                self.lora_A.copy_(F.normalize(self.lora_A, dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.linear(x)
        # Frozen decoder backbones may be bf16 while LoRA master parameters stay
        # fp32. Casting views preserves fp32 optimizer states/gradients and keeps
        # no-autocast validation from failing on a mixed-dtype F.linear call.
        adapter_dtype = x.dtype if x.is_floating_point() else self.lora_A.dtype
        lora_a_weight = F.normalize(self.lora_A, dim=-1) if self.use_nora is True else self.lora_A
        lora_a = F.linear(self.dropout(x), lora_a_weight.to(dtype=adapter_dtype))
        delta = F.linear(lora_a, self.lora_B.to(dtype=adapter_dtype)) * self.scale
        return base + delta


class LoRAConv2d(nn.Module):
    """LoRA adapter for nn.Conv2d (applied to patch embedding projection).

    ``use_nora`` mirrors :class:`LoRALinear`: each of the ``rank`` output
    channels of ``lora_A`` is L2-normalized over its (in_c, kh, kw) filter,
    the conv analogue of normalizing each row of a linear adapter's A matrix.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        rank: int = 8,
        alpha: float = 16.0,
        use_nora: bool | str = False,
    ):
        super().__init__()
        if use_nora not in (False, True, "init"):
            raise ValueError(f"use_nora must be False, True, or 'init', got {use_nora!r}")
        self.conv = conv
        self.rank = rank
        self.scale = alpha / rank
        self.use_nora = use_nora
        out_c, in_c, kh, kw = conv.weight.shape
        # A: convolves input down to rank channels; B: 1x1 conv expands back
        adapter_device = conv.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_c, kh, kw, device=adapter_device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_c, rank, 1, 1, device=adapter_device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        if self.use_nora:
            with torch.no_grad():
                self.lora_A.copy_(F.normalize(self.lora_A.flatten(1), dim=-1).view_as(self.lora_A))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.conv(x)
        lora_a_weight = self.lora_A
        if self.use_nora is True:
            lora_a_weight = F.normalize(lora_a_weight.flatten(1), dim=-1).view_as(lora_a_weight)
        lora_a = F.conv2d(x, lora_a_weight, stride=self.conv.stride, padding=self.conv.padding)
        delta = F.conv2d(lora_a, self.lora_B) * self.scale
        return base + delta


def count_lora_parameters(module: nn.Module) -> int:
    return sum(
        p.numel()
        for name, p in module.named_parameters()
        if p.requires_grad and ("lora_A" in name or "lora_B" in name)
    )
