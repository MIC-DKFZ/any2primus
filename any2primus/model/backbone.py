from __future__ import annotations

import timm
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .aggregator import QueryAttentionPooling
from .lora import LoRAConv2d, LoRALinear, count_lora_parameters

# Map of supported backbone names to timm model IDs.
#
# All ViT-L variants below share embed_dim=1024 so they drop into AnyMC3D's
# aggregator/head unchanged. They differ in patch size, prefix tokens (CLS /
# registers), native pooling (token / avg / MAP-attention) and input
# normalisation — all handled generically by LoRABackbone.forward (native
# pooling via forward_head) and by norm_for_backbone() in transforms.py.
BACKBONE_REGISTRY = {
    "dinov2_vit_l": "vit_large_patch14_dinov2.lvd142m",
    "dinov2_vit_b": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vit_s": "vit_small_patch14_dinov2.lvd142m",
    # DINOv3 ViT-L/16 (LVD-1689M pretraining). Real DINOv3 weights (the earlier
    # dinov2_reg4 alias was a placeholder). global_pool='avg', 5 prefix tokens
    # (1 CLS + 4 registers).
    "dinov3_vit_l": "vit_large_patch16_dinov3.lvd1689m",
    "dinov3_vit_b": "vit_base_patch16_dinov3.lvd1689m",
    # SigLIP2 ViT-L/16 (WebLI v2). No CLS token; MAP-attention pooling head.
    # Normalisation (0.5,0.5,0.5). Native 256px → pos-embed interpolated to 224.
    "siglip2_vit_l": "vit_large_patch16_siglip_256.v2_webli",
    # Perception Encoder Core ViT-L/14 (Meta FAIR). CLS token + MAP-attention
    # pooling (RoPE attention). Normalisation (0.5,0.5,0.5). Native 336px.
    "pe_core_l": "vit_pe_core_large_patch14_336.fb",
}


class LoRABackbone(nn.Module):
    """
    Vision Transformer backbone with configurable LoRA / full fine-tuning.

    LoRA is applied to:
      - patch_embed.proj  (Conv2d)
      - blocks[i].attn.qkv  (Linear, fused QKV)
      - blocks[i].attn.proj (Linear, output projection)

    The default is the paper recipe: rank=8, alpha=16 LoRA on the patch
    projection and every attention projection (~1.2M trainable parameters for
    ViT-L), with the base model frozen. ``full_finetune`` enables a classical
    end-to-end baseline. For hybrid ablations, train the first
    ``full_finetune_blocks`` blocks normally and attach LoRA only to the final
    ``lora_last_n_blocks`` blocks; any blocks in between stay frozen.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vit_l",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        pretrained: bool = True,
        img_size: int = 224,
        grad_checkpointing: bool = False,
        dynamic_img_size: bool = False,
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
        # ---- per-slice pooling strategy -----------------------------------
        # "native" — the backbone's own pooling (CLS for DINOv2, avg for
        #            DINOv3, MAP-attention for SigLIP2/PE) via forward_head.
        # "cls"    — force the CLS token (feats[:, 0]); needs a prefix token.
        #            Lets DINOv3 use its CLS instead of its default avg pool.
        # "attn"   — a FRESH, TRAINABLE query-attention pool over patch tokens,
        #            identical across all backbones. Decouples the pooled
        #            embedding from each model's frozen (possibly text-aligned)
        #            native pooler → isolates pretrained-features vs pooling.
        self.pooling = pooling
        self.lora_pool = lora_pool
        timm_name = BACKBONE_REGISTRY.get(model_name, model_name)
        # dynamic_img_size lets the SAME backbone accept inputs at multiple
        # resolutions (positional embeddings are interpolated on the fly).
        # Required for MuRF multi-scale encoding; harmless otherwise.
        self.backbone = timm.create_model(
            timm_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=img_size,
            dynamic_img_size=dynamic_img_size,
        )
        self.embed_dim: int = self.backbone.embed_dim

        self._configure_tuning(
            rank=lora_rank,
            alpha=lora_alpha,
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

        # Optionally LoRA-adapt the native MAP-attention pooling head (SigLIP2 /
        # PE). Their pooler was learned for TEXT alignment and is otherwise
        # frozen; low-rank adapters let it re-purpose for CT classification.
        if self.lora_pool:
            if lora_rank < 1:
                raise ValueError("lora_pool requires lora_rank > 0")
            self._inject_lora_pool(lora_rank, lora_alpha)

        # Fresh trainable patch pooler (pooling == "attn").
        if self.pooling == "attn":
            self.patch_pool = QueryAttentionPooling(self.embed_dim)
        elif self.pooling == "cls":
            n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            if n_prefix < 1:
                raise ValueError(
                    f"pooling='cls' needs a prefix/CLS token but "
                    f"{model_name} has num_prefix_tokens={n_prefix}"
                )

        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)

    def _configure_tuning(
        self,
        *,
        rank: int,
        alpha: float,
        full_finetune: bool,
        full_finetune_blocks: int,
        lora_last_n_blocks: int | None,
        lora_block_indices: list[int] | tuple[int, ...] | None,
        full_finetune_patch_embed: bool,
        full_finetune_norm: bool,
        lora_patch_embed: bool,
        lora_targets: str = "attention",
        lora_dropout: float = 0.0,
        lora_use_nora: bool | str = False,
    ) -> None:
        """Freeze/unfreeze base weights, then place LoRA on selected blocks.

        Block numbering follows forward order: the first block sees the patch
        embedding, while the last block is nearest the output. A block cannot
        be both fully trainable and LoRA-wrapped because that would confound a
        parameter-budget comparison.
        """
        if rank < 0:
            raise ValueError(f"lora_rank must be non-negative, got {rank}")
        if lora_targets not in {"attention", "attention_mlp"}:
            raise ValueError(
                "lora_targets must be 'attention' or 'attention_mlp', "
                f"got {lora_targets!r}"
            )
        if not 0.0 <= lora_dropout < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")
        depth = len(self.backbone.blocks)
        if not 0 <= full_finetune_blocks <= depth:
            raise ValueError(
                f"full_finetune_blocks must be in [0, {depth}], got {full_finetune_blocks}"
            )
        if lora_last_n_blocks is not None and not 0 <= lora_last_n_blocks <= depth:
            raise ValueError(
                f"lora_last_n_blocks must be in [0, {depth}], got {lora_last_n_blocks}"
            )
        if lora_block_indices is not None:
            invalid = sorted({int(i) for i in lora_block_indices if not 0 <= int(i) < depth})
            if invalid:
                raise ValueError(f"lora_block_indices outside [0, {depth}): {invalid}")
            if lora_last_n_blocks is not None:
                raise ValueError("choose either lora_block_indices or lora_last_n_blocks")
        if full_finetune:
            if rank != 0:
                raise ValueError("full_finetune requires lora_rank: 0")
            if full_finetune_blocks or lora_last_n_blocks is not None or lora_block_indices is not None:
                raise ValueError(
                    "full_finetune cannot be combined with block-level tuning options"
                )
            self.backbone.requires_grad_(True)
            self.tuning_summary = {
                "mode": "full",
                "full_blocks": tuple(range(depth)),
                "lora_blocks": (),
            }
            return

        # Start every hybrid / LoRA variant from the same frozen backbone.
        self.backbone.requires_grad_(False)
        full_blocks = set(range(full_finetune_blocks))
        if rank == 0:
            lora_blocks: set[int] = set()
        elif lora_block_indices is not None:
            lora_blocks = {int(index) for index in lora_block_indices}
        elif lora_last_n_blocks is None:
            # Preserve the historical default (LoRA on every block), while
            # making a hybrid config concise: early full-tuned blocks are
            # automatically excluded from the adapter set.
            lora_blocks = set(range(full_finetune_blocks, depth))
        else:
            lora_blocks = set(range(depth - lora_last_n_blocks, depth))
        overlap = full_blocks & lora_blocks
        if overlap:
            raise ValueError(
                "full_finetune_blocks and lora_last_n_blocks overlap; choose disjoint blocks"
            )
        if full_finetune_patch_embed and lora_patch_embed and rank > 0:
            raise ValueError(
                "patch_embed cannot be both fully trainable and LoRA-adapted"
            )

        for index in full_blocks:
            self.backbone.blocks[index].requires_grad_(True)
        if full_finetune_patch_embed:
            self.backbone.patch_embed.requires_grad_(True)
        if full_finetune_norm:
            for name, module in self.backbone.named_modules():
                if name == "norm" or name.endswith("_norm"):
                    module.requires_grad_(True)

        if rank > 0 and lora_patch_embed:
            pe = self.backbone.patch_embed.proj
            self.backbone.patch_embed.proj = LoRAConv2d(pe, rank, alpha, use_nora=lora_use_nora)
        for index in sorted(lora_blocks):
            block = self.backbone.blocks[index]
            block.attn.qkv = LoRALinear(block.attn.qkv, rank, alpha, lora_dropout, use_nora=lora_use_nora)
            block.attn.proj = LoRALinear(block.attn.proj, rank, alpha, lora_dropout, use_nora=lora_use_nora)
            if lora_targets == "attention_mlp":
                block.mlp.fc1 = LoRALinear(block.mlp.fc1, rank, alpha, lora_dropout, use_nora=lora_use_nora)
                block.mlp.fc2 = LoRALinear(block.mlp.fc2, rank, alpha, lora_dropout, use_nora=lora_use_nora)
        self.tuning_summary = {
            "mode": "hybrid" if full_blocks else "lora",
            "full_blocks": tuple(sorted(full_blocks)),
            "lora_blocks": tuple(sorted(lora_blocks)),
        }

    def _inject_lora_pool(self, rank: int, alpha: float) -> None:
        """LoRA-adapt the native MAP-attention pooling head (q/kv/proj)."""
        ap = getattr(self.backbone, "attn_pool", None)
        if ap is None:
            print(f"lora_pool requested but {type(self.backbone).__name__} has "
                  f"no attn_pool head — skipping (native pooling is not attention)")
            return
        for name in ("q", "kv", "proj"):
            lin = getattr(ap, name, None)
            if isinstance(lin, nn.Linear):
                setattr(ap, name, LoRALinear(lin, rank, alpha))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, C, H, W) batch of 2-D slices

        Returns:
            pooled:       (B, D)    — per-slice embedding via the backbone's
                                      NATIVE pooling (CLS for DINOv2, avg for
                                      DINOv3, MAP-attention for SigLIP2/PE).
            patch_tokens: (B, N, D) — spatial tokens (prefix/register tokens
                                      stripped) for the segmentation branch.
        """
        feats = self.backbone.forward_features(x)  # (B, T, D) full token sequence
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        patch_tokens = feats[:, n_prefix:]  # (B, N, D)

        if self.pooling == "cls":
            pooled = feats[:, 0]  # CLS token
        elif self.pooling == "attn":
            pooled, _ = self.patch_pool(patch_tokens)  # trainable pool over patches
        else:
            # "native": forward_head(pre_logits=True) applies the model-specific
            # pooling (token / avg / MAP) + fc_norm and skips the classifier —
            # identical to timm's own forward(), so each encoder contributes its
            # canonical image embedding rather than a blind feats[:, 0].
            pooled = self.backbone.forward_head(feats, pre_logits=True)  # (B, D)
        return pooled, patch_tokens

    def forward_clean_and_masked(
        self,
        x: torch.Tensor,
        mask_token: torch.Tensor,
        mask_ratio: float,
        mask_last_n_blocks: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Share early ViT computation, then branch into clean and masked tokens.

        The clean branch supplies the ordinary global CLIP embedding and the
        detached patch targets. Only the final ``mask_last_n_blocks`` are run a
        second time, so patch masking reaches the encoder without doubling the
        complete DINO forward.
        """
        backbone = self.backbone
        required = ("patch_embed", "_pos_embed", "blocks", "norm", "forward_head")
        if not all(hasattr(backbone, name) for name in required):
            raise TypeError("encoder patch masking currently requires a timm ViT backbone")
        depth = len(backbone.blocks)
        if not 1 <= mask_last_n_blocks <= depth:
            raise ValueError(f"mask_last_n_blocks must be in [1, {depth}]")
        if not 0.0 < mask_ratio < 1.0:
            raise ValueError("patch mask ratio must be strictly between 0 and 1")

        tokens = backbone.patch_embed(x)
        tokens = backbone._pos_embed(tokens)
        tokens = backbone.patch_drop(tokens)
        tokens = backbone.norm_pre(tokens)

        def run(block, value):
            if backbone.grad_checkpointing and self.training:
                return checkpoint(block, value, use_reentrant=False)
            return block(value)

        split = depth - mask_last_n_blocks
        for block in backbone.blocks[:split]:
            tokens = run(block, tokens)

        n_prefix = getattr(backbone, "num_prefix_tokens", 1)
        n_patches = tokens.shape[1] - n_prefix
        count = max(1, min(n_patches - 1, round(mask_ratio * n_patches)))
        order = torch.rand(tokens.shape[0], n_patches, device=tokens.device).argsort(dim=1)
        mask = torch.zeros(
            tokens.shape[0], n_patches, dtype=torch.bool, device=tokens.device
        )
        mask.scatter_(1, order[:, :count], True)
        masked = tokens.clone()
        masked[:, n_prefix:] = torch.where(
            mask.unsqueeze(-1), mask_token.to(tokens.dtype), masked[:, n_prefix:]
        )

        clean = tokens
        for block in backbone.blocks[split:]:
            clean = run(block, clean)
            masked = run(block, masked)
        clean = backbone.norm(clean)
        masked = backbone.norm(masked)

        if self.pooling == "cls":
            pooled = clean[:, 0]
        elif self.pooling == "attn":
            pooled, _ = self.patch_pool(clean[:, n_prefix:])
        else:
            pooled = backbone.forward_head(clean, pre_logits=True)
        return pooled, clean[:, n_prefix:], masked[:, n_prefix:], mask

    def forward_with_intermediate(
        self, x: torch.Tensor, layer: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return normal pooled/final tokens and one one-indexed block output."""
        depth = len(self.backbone.blocks)
        if not 1 <= layer <= depth:
            raise ValueError(f"intermediate layer must be in [1, {depth}]")
        feats, intermediate = self.backbone.forward_intermediates(
            x,
            indices=[layer - 1],
            return_prefix_tokens=False,
            norm=True,
            output_fmt="NLC",
        )
        n_prefix = getattr(self.backbone, "num_prefix_tokens", 1)
        patch_tokens = feats[:, n_prefix:]
        if self.pooling == "cls":
            pooled = feats[:, 0]
        elif self.pooling == "attn":
            pooled, _ = self.patch_pool(patch_tokens)
        else:
            pooled = self.backbone.forward_head(feats, pre_logits=True)
        return pooled, patch_tokens, intermediate[0]

    def lora_parameter_count(self) -> int:
        return count_lora_parameters(self)
