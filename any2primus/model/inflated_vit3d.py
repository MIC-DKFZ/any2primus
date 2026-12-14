"""I3D-style inflation of a pretrained 2D ViT (DINOv2) into a native 3D encoder.

The "why not just inflate the 2D weights instead of the 2D-teacher-then-distill
cascade" control (Table 2a: inflated 2D weights in 3D).

Classic I3D inflation (Carreira & Zisserman, 2017): a 2D conv kernel is
inflated into 3D by repeating it `depth_patch` times along a NEW depth axis and
dividing by `depth_patch`, so that on a depth-constant input (the same 2D image
repeated across depth) the 3D conv reproduces the 2D conv's output exactly.
Here the "kernel" is the ViT's patch-embedding Conv2d; every other pretrained
weight (attention Q/K/V/O, MLP, CLS token, final norm) transfers UNCHANGED,
since self-attention has no dependence on token count or arrangement -- only
the patch embedding and positional encoding are 2D-shape-specific.

Position embeddings: the pretrained 2D (grid_h x grid_w) positional prior is
TILED across every new depth position, so at initialisation every depth slice
starts from the identical pretrained 2D spatial prior; a separate, freshly
learned per-depth-position embedding (initialised to zero) is added on top and
is the only positional information not present in the 2D checkpoint.
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from any2primus.model.backbone import BACKBONE_REGISTRY


class Inflated3DViT(nn.Module):
    """A DINOv2 ViT-L (or other BACKBONE_REGISTRY entry) inflated to 3D.

    Args:
        backbone_name: key into any2primus.model.backbone.BACKBONE_REGISTRY.
        img_size: in-plane (H, W) resolution. Passed to timm so the pretrained
            2D positional embedding is (bicubically) resized to this grid at
            construction time -- exact, no runtime interpolation needed.
        depth_size: number of voxels along the new depth axis.
        depth_patch: depth-axis patch size. Independent of the in-plane patch
            size (an "anisotropic tubelet", the standard video-ViT choice) so
            token count along depth is controllable without touching the
            pretrained in-plane patch geometry at all.
        pretrained: if False, the base 2D ViT is randomly initialised before
            inflation -- the same architecture, no 2D prior. Included as a
            same-architecture ablation, not the primary condition.
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_vit_l",
        img_size: int = 224,
        depth_size: int = 112,
        depth_patch: int = 14,
        pretrained: bool = True,
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        self.grad_checkpointing = grad_checkpointing
        timm_name = BACKBONE_REGISTRY.get(backbone_name, backbone_name)
        base = timm.create_model(timm_name, pretrained=pretrained, num_classes=0, img_size=img_size)
        if base.num_prefix_tokens != 1:
            raise ValueError(
                f"Inflated3DViT assumes a single CLS prefix token (no registers); "
                f"{backbone_name} has num_prefix_tokens={base.num_prefix_tokens}"
            )

        patch_size = base.patch_embed.proj.kernel_size[0]
        if img_size % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")
        if depth_size % depth_patch != 0:
            raise ValueError(f"depth_size={depth_size} must be divisible by depth_patch={depth_patch}")

        self.embed_dim = base.embed_dim
        self.patch_size = patch_size
        self.depth_patch = depth_patch
        self.grid_h = img_size // patch_size
        self.grid_w = img_size // patch_size
        self.grid_d = depth_size // depth_patch
        self.img_size = img_size
        self.depth_size = depth_size

        # ---- inflate the patch embedding: Conv2d -> Conv3d -----------------
        w2d = base.patch_embed.proj.weight.data  # (embed_dim, in_ch, p, p)
        in_ch = w2d.shape[1]
        self.patch_embed = nn.Conv3d(
            in_ch, self.embed_dim,
            kernel_size=(depth_patch, patch_size, patch_size),
            stride=(depth_patch, patch_size, patch_size),
        )
        with torch.no_grad():
            w3d = w2d.unsqueeze(2).repeat(1, 1, depth_patch, 1, 1) / depth_patch
            self.patch_embed.weight.copy_(w3d)
            self.patch_embed.bias.copy_(base.patch_embed.proj.bias.data)

        # ---- CLS token + positional embeddings -----------------------------
        self.cls_token = nn.Parameter(base.cls_token.data.clone())
        pos2d = base.pos_embed.data  # (1, 1 + grid_h*grid_w, D)
        self.cls_pos_embed = nn.Parameter(pos2d[:, :1].clone())
        patch_pos2d = pos2d[:, 1:].reshape(1, self.grid_h * self.grid_w, self.embed_dim)
        # Tiled 2D prior, frozen (not a free parameter): every depth slice
        # starts identical, all of the pretrained spatial prior lives here.
        self.register_buffer("patch_pos_embed_2d", patch_pos2d.clone(), persistent=True)
        # The ONLY positional information absent from the 2D checkpoint:
        # a per-depth-position bias, initialised to zero (starts as a no-op).
        self.depth_pos_embed = nn.Parameter(torch.zeros(1, self.grid_d, 1, self.embed_dim))

        # ---- transformer blocks + final norm: reused verbatim --------------
        self.blocks = base.blocks
        self.norm = base.norm

    def _positional_embedding(self) -> torch.Tensor:
        """(1, grid_d*grid_h*grid_w, D): tiled 2D prior + learned depth bias."""
        tiled = self.patch_pos_embed_2d.unsqueeze(1).expand(-1, self.grid_d, -1, -1)
        pos = tiled + self.depth_pos_embed  # broadcast over grid_h*grid_w
        return pos.reshape(1, self.grid_d * self.grid_h * self.grid_w, self.embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, C, D, H, W). Returns (cls_pooled (B,D), patch_tokens (B,N,D))."""
        B = x.shape[0]
        tok = self.patch_embed(x)                          # (B, embed_dim, grid_d, grid_h, grid_w)
        tok = tok.flatten(2).transpose(1, 2)                # (B, N, embed_dim)
        tok = tok + self._positional_embedding()
        cls = self.cls_token.expand(B, -1, -1) + self.cls_pos_embed
        tok = torch.cat([cls, tok], dim=1)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                import torch.utils.checkpoint as _cp
                tok = _cp.checkpoint(blk, tok, use_reentrant=False)
            else:
                tok = blk(tok)
        tok = self.norm(tok)
        return tok[:, 0], tok[:, 1:]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """CLS-pooled embedding only -- the interface PrimusV3S-style CLIP
        wrappers call (`self.image_encoder.encode(x)`)."""
        cls, _ = self.forward(x)
        return cls
