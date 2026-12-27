"""Contrastive image-report models: Stage 1 slice teacher (AnyMC3DCLIP) and 3D PrimusGlobalCLIP."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .anymc3d import AnyMC3D
from .lora import LoRALinear, count_lora_parameters
from .text_encoder import LoRATextEncoder


class ProjectionHead(nn.Module):
    """Linear projection to the shared 512-dimensional contrastive embedding space."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class AnyMC3DCLIP(nn.Module):
    """Stage 1 slice-wise 2D teacher aligned with radiology reports via SigLIP/CLIP."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vit_l",
        text_model_name: str = "cxr_bert",
        proj_dim: int = 512,
        objective: str = "siglip",
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        text_lora_rank: int = 8,
        text_lora_alpha: float = 16.0,
        num_views: int = 1,
        pretrained: bool = True,
        text_pretrained: bool = True,
        img_size: int = 224,
        text_max_length: int = 256,
        grad_checkpointing: bool = False,
        text_pool: str = "auto",
        text_instruction: str | None = None,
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
        if objective not in ("clip", "siglip"):
            raise ValueError(f"objective must be 'clip' or 'siglip', got {objective!r}")
        self.objective = objective
        self.proj_dim = proj_dim

        self.image_tower = AnyMC3D(
            backbone_name=backbone_name,
            num_classes=1,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            num_views=num_views,
            pretrained=pretrained,
            img_size=img_size,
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
        self.image_tower.head = nn.Identity()
        self.image_dim = self.image_tower.embed_dim

        self.text_tower = LoRATextEncoder(
            model_name=text_model_name,
            lora_rank=text_lora_rank,
            lora_alpha=text_lora_alpha,
            pretrained=text_pretrained,
            max_length=text_max_length,
            grad_checkpointing=grad_checkpointing,
            instruction=text_instruction,
            pool=text_pool,
        )
        self.text_dim = self.text_tower.embed_dim

        self.image_proj = ProjectionHead(self.image_dim, proj_dim)
        self.text_proj = ProjectionHead(self.text_dim, proj_dim)

        init_scale = math.log(10.0) if objective == "siglip" else math.log(1 / 0.07)
        self.logit_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        if objective == "siglip":
            self.logit_bias = nn.Parameter(torch.tensor(-10.0, dtype=torch.float32))
        else:
            self.register_parameter("logit_bias", None)

    @property
    def is_itemized(self) -> bool:
        return False

    def encode_image(
        self, x: torch.Tensor, slice_mask: torch.Tensor | None = None, normalize: bool = True
    ) -> torch.Tensor:
        v, _, _ = self.image_tower.encode_volume(x, slice_mask)
        z = self.image_proj(v)
        return F.normalize(z, dim=-1) if normalize else z

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, normalize: bool = True
    ) -> torch.Tensor:
        t = self.text_tower(input_ids, attention_mask)
        z = self.text_proj(t.float())
        return F.normalize(z, dim=-1) if normalize else z

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        slice_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        return {
            "img_emb": self.encode_image(x, slice_mask),
            "txt_emb": self.encode_text(input_ids, attention_mask),
        }

    def compute_loss(self, out: dict[str, torch.Tensor], **_unused) -> dict[str, torch.Tensor]:
        img_emb, txt_emb = out["img_emb"], out["txt_emb"]
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()

        if self.objective == "siglip":
            logits = scale * img_emb @ txt_emb.t() + self.logit_bias
            n = logits.shape[0]
            targets = 2 * torch.eye(n, device=logits.device) - 1.0
            loss = -F.logsigmoid(targets * logits).sum() / n
        else:
            logits = scale * img_emb @ txt_emb.t()
            labels = torch.arange(logits.shape[0], device=logits.device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        return {"total": loss, "cls": loss, "global": loss}

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def frozen_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def optimizer_parameter_groups(
        self, lr: float, backbone_lr: float | None = None
    ) -> list[dict[str, object]] | list[torch.nn.Parameter]:
        if backbone_lr is None:
            return self.trainable_parameters()
        backbone, other = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.startswith("image_tower.backbones.") and ".lora_" not in name:
                backbone.append(parameter)
            else:
                other.append(parameter)
        groups: list[dict[str, object]] = []
        if other:
            groups.append({"params": other, "lr": lr})
        if backbone:
            groups.append({"params": backbone, "lr": backbone_lr})
        return groups


class PrimusGlobalCLIP(nn.Module):
    """Native 3D PrimusV3-S paired with a CXR-BERT text tower for direct 3D controls & eval."""

    def __init__(
        self,
        input_shape: tuple[int, int, int] = (160, 160, 160),
        input_channels: int = 1,
        proj_dim: int = 512,
        objective: str = "siglip",
        text_model_name: str = "cxr_bert",
        text_lora_rank: int = 8,
        text_lora_alpha: float = 16.0,
        text_pretrained: bool = True,
        text_max_length: int = 256,
        text_pool: str = "auto",
        grad_checkpointing: bool = False,
        vision_lora_rank: int = 0,
        vision_lora_alpha: float = 16.0,
        vision_lora_dropout: float = 0.0,
        vision_lora_targets: str = "attention",
    ):
        super().__init__()
        from any2primus.distill import build_student

        if objective not in ("clip", "siglip"):
            raise ValueError(f"objective must be 'clip' or 'siglip', got {objective!r}")
        self.objective = objective
        self.proj_dim = proj_dim
        self.image_encoder = build_student(
            "primus_v3s",
            input_channels=input_channels,
            input_shape=input_shape,
            grad_checkpointing=grad_checkpointing,
        )
        self.vision_lora_module_names: tuple[str, ...] = ()
        if vision_lora_rank > 0:
            self.vision_lora_module_names = self._enable_vision_lora(
                rank=vision_lora_rank,
                alpha=vision_lora_alpha,
                dropout=vision_lora_dropout,
                targets=vision_lora_targets,
            )
        self.image_embed_dim = proj_dim
        self.projection = nn.Linear(self.image_encoder.embed_dim, proj_dim)
        self.text_tower = LoRATextEncoder(
            model_name=text_model_name,
            lora_rank=text_lora_rank,
            lora_alpha=text_lora_alpha,
            pretrained=text_pretrained,
            max_length=text_max_length,
            grad_checkpointing=grad_checkpointing,
            pool=text_pool,
        )
        self.text_proj = ProjectionHead(self.text_tower.embed_dim, proj_dim)

        init_scale = math.log(10.0) if objective == "siglip" else math.log(1 / 0.07)
        self.logit_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        if objective == "siglip":
            self.logit_bias = nn.Parameter(torch.tensor(-10.0, dtype=torch.float32))
        else:
            self.register_parameter("logit_bias", None)

    def _enable_vision_lora(
        self, rank: int, alpha: float, dropout: float, targets: str
    ) -> tuple[str, ...]:
        if targets not in {"attention", "attention_mlp"}:
            raise ValueError(f"vision_lora_targets must be 'attention' or 'attention_mlp', got {targets!r}")
        self.image_encoder.requires_grad_(False)
        attn_suffixes = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj")
        mlp_suffixes = ("mlp.fc1_g", "mlp.fc1_x", "mlp.fc2")
        suffixes = attn_suffixes + (mlp_suffixes if targets == "attention_mlp" else ())
        to_wrap = [
            (name, linear)
            for name, linear in self.image_encoder.named_modules()
            if isinstance(linear, nn.Linear) and name.endswith(suffixes)
        ]
        if not to_wrap:
            raise RuntimeError("Found no Primus EVA projections for vision LoRA")
        for name, linear in to_wrap:
            parent_name, attr = name.rsplit(".", 1)
            setattr(self.image_encoder.get_submodule(parent_name), attr, LoRALinear(linear, rank, alpha, dropout))
        return tuple(name for name, _ in to_wrap)

    @property
    def is_itemized(self) -> bool:
        return False

    @classmethod
    def from_distilled_checkpoint(
        cls, checkpoint_path: str | Path, input_shape: tuple[int, int, int] = (160, 160, 160), **kwargs
    ) -> tuple[PrimusGlobalCLIP, dict]:
        model = cls(input_shape=input_shape, **kwargs)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        image_state = payload["model"]
        target_keys = set(model.image_encoder.state_dict())
        remapped_state = {}
        for key, value in image_state.items():
            if key in target_keys:
                remapped_state[key] = value
                continue
            parent, leaf = key.rsplit(".", 1)
            lora_base_key = f"{parent}.linear.{leaf}"
            remapped_state[lora_base_key if lora_base_key in target_keys else key] = value
        missing, unexpected = model.image_encoder.load_state_dict(remapped_state, strict=False)
        non_lora_missing = [
            key for key in missing if not (key.endswith(".lora_A") or key.endswith(".lora_B"))
        ]
        if non_lora_missing or unexpected:
            raise RuntimeError(
                f"Incompatible Primus distilled checkpoint: missing={non_lora_missing}, unexpected={unexpected}"
            )
        warm_started_projection = False
        if "proj" in payload:
            try:
                model.projection.load_state_dict(payload["proj"], strict=True)
                warm_started_projection = True
            except RuntimeError:
                pass
        metadata = {
            "warm_started_projection": warm_started_projection,
            "source_epoch": payload.get("epoch"),
            "source_best": payload.get("best"),
        }
        return model, metadata

    def try_warm_start_text_tower(self, checkpoint_path: str | Path, config_path: str | Path) -> bool:
        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state = payload.get("model", payload)
            text_state = {
                key[len("text_tower.") :]: value
                for key, value in state.items()
                if key.startswith("text_tower.")
            }
            proj_state = {
                key[len("text_proj.") :]: value
                for key, value in state.items()
                if key.startswith("text_proj.")
            }
            if not text_state or not proj_state:
                return False
            self.text_tower.load_state_dict(text_state, strict=True)
            self.text_proj.load_state_dict(proj_state, strict=True)
            return True
        except Exception as exc:
            print(f"try_warm_start_text_tower: {type(exc).__name__}: {exc}", flush=True)
            return False

    def encode_image(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        z = self.projection(self.image_encoder.encode(x))
        return F.normalize(z, dim=-1) if normalize else z

    def encode_text(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, normalize: bool = True
    ) -> torch.Tensor:
        t = self.text_tower(input_ids, attention_mask)
        z = self.text_proj(t.float())
        return F.normalize(z, dim=-1) if normalize else z

    def forward(
        self, x: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        return {
            "img_emb": self.encode_image(x),
            "txt_emb": self.encode_text(input_ids, attention_mask),
        }

    def compute_loss(self, out: dict[str, torch.Tensor], **_unused) -> dict[str, torch.Tensor]:
        img_emb, txt_emb = out["img_emb"], out["txt_emb"]
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()

        if self.objective == "siglip":
            logits = scale * img_emb @ txt_emb.t() + self.logit_bias
            n = logits.shape[0]
            targets = 2 * torch.eye(n, device=logits.device) - 1.0
            loss = -F.logsigmoid(targets * logits).sum() / n
            return {"total": loss, "cls": loss}

        logits = scale * img_emb @ txt_emb.t()
        labels = torch.arange(logits.shape[0], device=logits.device)
        loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        return {"total": loss, "cls": loss}

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def frozen_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if not p.requires_grad)

    def vision_lora_parameter_count(self) -> int:
        return count_lora_parameters(self.image_encoder)


def build_clip_model(model_cfg: dict, img_size: int) -> AnyMC3DCLIP:
    """Construct a Stage 1 slice-wise 2D teacher from a YAML model block."""
    return AnyMC3DCLIP(
        backbone_name=model_cfg["backbone_name"],
        text_model_name=model_cfg.get("text_model_name", "cxr_bert"),
        proj_dim=model_cfg.get("proj_dim", 512),
        objective=model_cfg.get("objective", "siglip"),
        lora_rank=model_cfg.get("lora_rank", 8),
        lora_alpha=model_cfg.get("lora_alpha", 16.0),
        text_lora_rank=model_cfg.get("text_lora_rank", 8),
        text_lora_alpha=model_cfg.get("text_lora_alpha", 16.0),
        num_views=model_cfg.get("num_views", 1),
        pretrained=model_cfg.get("pretrained", True),
        text_pretrained=model_cfg.get("text_pretrained", True),
        img_size=img_size,
        text_max_length=model_cfg.get("text_max_length", 256),
        grad_checkpointing=model_cfg.get("grad_checkpointing", False),
        text_pool=model_cfg.get("text_pool", "auto"),
        text_instruction=model_cfg.get("text_instruction"),
        pooling=model_cfg.get("pooling", "native"),
        lora_pool=model_cfg.get("lora_pool", False),
        full_finetune=model_cfg.get("full_finetune", False),
        full_finetune_blocks=model_cfg.get("full_finetune_blocks", 0),
        lora_last_n_blocks=model_cfg.get("lora_last_n_blocks"),
        lora_block_indices=model_cfg.get("lora_block_indices"),
        full_finetune_patch_embed=model_cfg.get("full_finetune_patch_embed", False),
        full_finetune_norm=model_cfg.get("full_finetune_norm", False),
        lora_patch_embed=model_cfg.get("lora_patch_embed", True),
        lora_targets=model_cfg.get("lora_targets", "attention"),
        lora_dropout=model_cfg.get("lora_dropout", 0.0),
        lora_use_nora=model_cfg.get("lora_use_nora", False),
    )
