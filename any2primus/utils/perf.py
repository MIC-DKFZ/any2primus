"""GPU fast-math setup and AMP dtype parsing."""

from __future__ import annotations

import torch

_AMP_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "half": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
    "none": torch.float32,
    "off": torch.float32,
}


def setup_perf(cudnn: bool = True, tf32: bool = True, benchmark: bool = True) -> None:
    """Enable cuDNN benchmark and TensorFloat-32 matmuls on Ampere+ GPUs."""
    torch.backends.cudnn.enabled = cudnn
    if cudnn:
        torch.backends.cudnn.benchmark = benchmark
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32


def amp_dtype(name: str | None) -> torch.dtype:
    """Map a config string (``bf16`` / ``fp16`` / ``fp32``) to a ``torch.dtype``."""
    if name is None:
        return torch.float32
    try:
        return _AMP_DTYPES[name.lower()]
    except KeyError as e:
        raise ValueError(
            f"unknown amp dtype {name!r}; expected one of {sorted(_AMP_DTYPES)}"
        ) from e
