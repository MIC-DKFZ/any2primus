"""3D PrimusV3-S student encoder for cross-dimensional distillation."""

from __future__ import annotations

import torch
import torch.nn as nn
from dynamic_network_architectures.architectures.primus import PrimusV3S
from torch.utils.checkpoint import checkpoint as activation_checkpoint


class PrimusClassifier(nn.Module):
    """PrimusV3-S 3D transformer encoder (73.5M params) with pooled global readout.

    Takes a single-channel 3D CT volume ``(B, 1, D, H, W)`` (default ``160^3``
    at 2 mm isotropic spacing) and produces spatial EVA tokens or a mean-pooled
    global representation.
    """

    def __init__(
        self,
        num_classes: int = 18,
        input_channels: int = 1,
        input_shape: tuple[int, int, int] = (160, 160, 160),
        patch_embed_size: tuple[int, int, int] = (8, 8, 8),
        drop_path_rate: float = 0.2,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        full = PrimusV3S(
            input_channels=input_channels,
            output_channels=num_classes,
            patch_embed_size=patch_embed_size,
            input_shape=input_shape,
            drop_path_rate=drop_path_rate,
        )
        self.down_projection = full.down_projection
        self.eva = full.eva
        self.register_tokens = full.register_tokens
        self.embed_dim = full.embed_dim
        self.grad_checkpointing = bool(grad_checkpointing)
        # Apply PyTorch-version-compatible activation checkpointing below.
        self.eva.set_grad_checkpointing(False)
        self.token_grid_shape = tuple(i // p for i, p in zip(input_shape, patch_embed_size))
        self.norm = nn.LayerNorm(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, num_classes)

    def _encode_grid(
        self, grid: torch.Tensor, return_layers: tuple[int, ...] | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Encode a patch grid, optionally returning selected 1-indexed EVA blocks."""
        b, c, d, h, w = grid.shape
        x = grid.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c)
        if self.register_tokens is not None:
            x = torch.cat((self.register_tokens.expand(b, -1, -1), x), dim=1)

        if return_layers is not None:
            if not return_layers:
                raise ValueError("return_layers must not be empty")
            if min(return_layers) < 1 or max(return_layers) > len(self.eva.blocks):
                raise ValueError(
                    f"requested EVA layers {return_layers}, but model has 1..{len(self.eva.blocks)}"
                )
            requested = set(return_layers)
            x, rope, _ = self.eva._pos_embed(x)
            captured: dict[int, torch.Tensor] = {}
            for index, block in enumerate(self.eva.blocks, 1):
                if self.grad_checkpointing and self.training:
                    x = activation_checkpoint(
                        lambda y, block=block, rope=rope: block(y, rope=rope),
                        x,
                        use_reentrant=False,
                    )
                else:
                    x = block(x, rope=rope)
                if index in requested:
                    captured[index] = x
            outputs = tuple(captured[index] for index in return_layers)
            if self.register_tokens is not None:
                outputs = tuple(out[:, self.register_tokens.shape[1] :] for out in outputs)
            return outputs

        if self.grad_checkpointing and self.training:
            x, rope, _ = self.eva._pos_embed(x)
            for block in self.eva.blocks:
                x = activation_checkpoint(
                    lambda y, block=block, rope=rope: block(y, rope=rope),
                    x,
                    use_reentrant=False,
                )
            x = self.eva.norm(x)
        else:
            x, _ = self.eva(x)
        if self.register_tokens is not None:
            x = x[:, self.register_tokens.shape[1] :]
        return x

    def encode_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return final spatial EVA tokens ``(B, N, C)`` before global mean pooling."""
        return self._encode_grid(self.down_projection(x))

    def encode_tokens_at_layers(
        self, x: torch.Tensor, layers: tuple[int, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Return spatial EVA tokens at selected 1-indexed blocks."""
        tokens = self._encode_grid(self.down_projection(x), return_layers=layers)
        assert isinstance(tokens, tuple)
        return tokens

    def pool_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Mean-pool spatial tokens followed by LayerNorm."""
        return self.norm(tokens.mean(dim=1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, 1, D, H, W) -> (B, embed_dim)`` global pooled representation."""
        return self.pool_tokens(self.encode_tokens(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x))


def build_student(name: str = "primus_v3s", num_classes: int = 18, **kwargs) -> nn.Module:
    if name == "primus_v3s":
        return PrimusClassifier(num_classes=num_classes, **kwargs)
    raise ValueError(f"Unsupported student {name!r}; expected 'primus_v3s'.")
