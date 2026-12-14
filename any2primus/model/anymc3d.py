"""Slice-wise 2D image tower with LoRA adaptation and permutation-invariant pooling."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .aggregator import QueryAttentionPooling
from .backbone import LoRABackbone


class AnyMC3D(nn.Module):
    """Slice-wise 2D vision tower for CT volumes.

    Pipeline per volume:
      1. Each axial slice is encoded independently by a LoRA-adapted 2D ViT backbone.
      2. A learned, text-independent query pools slice features without positional
         encoding (permutation invariant).
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_vit_l",
        num_classes: int = 1,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        num_views: int = 1,
        pretrained: bool = True,
        img_size: int = 224,
        grad_checkpointing: bool = False,
        slice_chunk: int | None = None,
        pooling: str = "native",
        lora_pool: bool = False,
        full_finetune: bool = False,
        full_finetune_blocks: int = 0,
        lora_last_n_blocks: int | None = None,
        lora_block_indices: list[int] | tuple[int, ...] | None = None,
        full_finetune_patch_embed: bool = False,
        full_finetune_norm: bool = False,
        lora_patch_embed: bool = True,
        lora_targets: str = "attention",
        lora_dropout: float = 0.0,
        lora_use_nora: bool | str = False,
    ):
        super().__init__()
        self.num_views = num_views
        self.num_classes = num_classes
        self.img_size = img_size
        self.slice_chunk = slice_chunk

        self.backbones = nn.ModuleList(
            [
                LoRABackbone(
                    backbone_name,
                    lora_rank,
                    lora_alpha,
                    pretrained,
                    img_size,
                    grad_checkpointing=grad_checkpointing,
                    pooling=pooling,
                    lora_pool=lora_pool,
                    full_finetune=full_finetune,
                    full_finetune_blocks=full_finetune_blocks,
                    lora_last_n_blocks=lora_last_n_blocks,
                    lora_block_indices=lora_block_indices,
                    full_finetune_patch_embed=full_finetune_patch_embed,
                    full_finetune_norm=full_finetune_norm,
                    lora_patch_embed=lora_patch_embed,
                    lora_targets=lora_targets,
                    lora_dropout=lora_dropout,
                    lora_use_nora=lora_use_nora,
                )
                for _ in range(num_views)
            ]
        )
        self.embed_dim = self.backbones[0].embed_dim
        self.aggregators = nn.ModuleList(
            [QueryAttentionPooling(self.embed_dim) for _ in range(num_views)]
        )
        if num_views > 1:
            self.view_aggregator = QueryAttentionPooling(self.embed_dim)
        self.head = nn.Linear(self.embed_dim, num_classes)

    def _encode_view(
        self, x: torch.Tensor, view_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, s, c, h, w = x.shape
        flat = x.reshape(b * s, c, h, w)
        m = b * s
        chunk = self.slice_chunk or m
        cls_parts, patch_parts = [], []
        for c0 in range(0, m, chunk):
            cls_part, patch_part = self.backbones[view_idx](flat[c0 : c0 + chunk])
            cls_parts.append(cls_part)
            patch_parts.append(patch_part)
        cls = torch.cat(cls_parts, dim=0).reshape(b, s, -1)
        patches = torch.cat(patch_parts, dim=0)
        patches = patches.reshape(b, s, patches.shape[1], patches.shape[2])
        return cls, patches

    def encode_slice_tokens(self, x: torch.Tensor) -> torch.Tensor:
        cls_tokens, _ = self._encode_view(x, 0)
        return cls_tokens

    def encode_patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        _, patch_tokens = self._encode_view(x, 0)
        if patch_tokens is None:
            raise RuntimeError("dense patch tokens are unavailable for the configured image tower")
        return patch_tokens

    def encode_volume(
        self,
        x: torch.Tensor,
        slice_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if x.dim() == 5:
            x = x.unsqueeze(1)
        _, v_count, _, _, _, _ = x.shape

        view_embs = []
        last_patch_tokens = None
        last_weights = None

        for v in range(v_count):
            cls_tokens, patch_tokens = self._encode_view(x[:, v], v)
            vol_emb, weights = self.aggregators[v](cls_tokens, mask=slice_mask)
            view_embs.append(vol_emb)
            last_weights = weights
            if v == 0:
                last_patch_tokens = patch_tokens

        if v_count == 1:
            volume_emb = view_embs[0]
        else:
            volume_emb, _ = self.view_aggregator(torch.stack(view_embs, dim=1))

        return volume_emb, last_weights, last_patch_tokens

    def forward(
        self,
        x: torch.Tensor,
        slice_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        volume_emb, last_weights, _ = self.encode_volume(x, slice_mask)
        return {"logits": self.head(volume_emb), "slice_weights": last_weights}

    def compute_loss(
        self,
        out: dict[str, torch.Tensor],
        labels: torch.Tensor,
        pos_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cls_loss = F.binary_cross_entropy_with_logits(out["logits"], labels, pos_weight=pos_weight)
        return {"cls": cls_loss, "total": cls_loss}

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def frozen_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)
