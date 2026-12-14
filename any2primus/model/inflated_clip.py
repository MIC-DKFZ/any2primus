"""CLIP/SigLIP wrapper around ``Inflated3DViT`` (the I3D-inflation control).

Deliberately duplicates ``PrimusGlobalCLIP``'s small amount of text-tower /
projection / loss glue rather than importing or subclassing it -- exactly the
discipline that class's own docstring establishes ("editing this class can
never change [another]'s state-dict layout or behavior for an already-running
job"). This class has its own state-dict layout and its own resumable
checkpoints; nothing here can affect any other model in the repo.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from any2primus.model.clip import ProjectionHead
from any2primus.model.inflated_vit3d import Inflated3DViT
from any2primus.model.text_encoder import LoRATextEncoder


class InflatedViT3DGlobalCLIP(nn.Module):
    """I3D-inflated DINOv2 image encoder + CXR-BERT text tower, plain global
    SigLIP/CLIP objective. Same public interface as ``PrimusGlobalCLIP``
    (encode_image/encode_text/forward/compute_loss/try_warm_start_text_tower)
    so it drops into the same training-loop shape without any changes there.
    """

    def __init__(
        self,
        backbone_name: str = "dinov2_vit_l",
        img_size: int = 224,
        depth_size: int = 112,
        depth_patch: int = 14,
        image_pretrained: bool = True,
        proj_dim: int = 512,
        objective: str = "siglip",
        text_model_name: str = "cxr_bert",
        text_lora_rank: int = 8,
        text_lora_alpha: float = 16.0,
        text_pretrained: bool = True,
        text_max_length: int = 256,
        text_pool: str = "auto",
        grad_checkpointing: bool = False,
    ):
        super().__init__()
        if objective not in ("clip", "siglip"):
            raise ValueError(f"objective must be 'clip' or 'siglip', got {objective!r}")
        self.objective = objective
        self.proj_dim = proj_dim
        self.image_encoder = Inflated3DViT(
            backbone_name=backbone_name, img_size=img_size, depth_size=depth_size,
            depth_patch=depth_patch, pretrained=image_pretrained,
            grad_checkpointing=grad_checkpointing,
        )
        self.projection = nn.Linear(self.image_encoder.embed_dim, proj_dim)
        self.text_tower = LoRATextEncoder(
            model_name=text_model_name, lora_rank=text_lora_rank, lora_alpha=text_lora_alpha,
            pretrained=text_pretrained, max_length=text_max_length,
            grad_checkpointing=grad_checkpointing, pool=text_pool,
        )
        self.text_proj = ProjectionHead(self.text_tower.embed_dim, proj_dim)

        init_scale = math.log(10.0) if objective == "siglip" else math.log(1 / 0.07)
        self.logit_scale = nn.Parameter(torch.tensor(init_scale, dtype=torch.float32))
        if objective == "siglip":
            self.logit_bias = nn.Parameter(torch.tensor(-10.0, dtype=torch.float32))
        else:
            self.register_parameter("logit_bias", None)

    @property
    def is_itemized(self) -> bool:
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
        return {"img_emb": self.encode_image(x), "txt_emb": self.encode_text(input_ids, attention_mask)}

    def try_warm_start_text_tower(self, checkpoint_path: str | Path, config_path: str | Path) -> bool:
        """Identical convention to PrimusGlobalCLIP.try_warm_start_text_tower."""
        try:
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            state = payload.get("model", payload)
            text_state = {k[len("text_tower."):]: v for k, v in state.items() if k.startswith("text_tower.")}
            proj_state = {k[len("text_proj."):]: v for k, v in state.items() if k.startswith("text_proj.")}
            if not text_state or not proj_state:
                print(f"try_warm_start_text_tower: no text_tower./text_proj. keys in {checkpoint_path}",
                      flush=True)
                return False
            self.text_tower.load_state_dict(text_state, strict=True)
            self.text_proj.load_state_dict(proj_state, strict=True)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"try_warm_start_text_tower: {type(exc).__name__}: {exc}", flush=True)
            return False

    def compute_loss(self, out: dict[str, torch.Tensor], **_unused) -> dict[str, torch.Tensor]:
        """Identical math to AnyMC3DCLIP.compute_loss / PrimusGlobalCLIP.compute_loss."""
        img_emb, txt_emb = out["img_emb"], out["txt_emb"]
        scale = self.logit_scale.clamp(max=math.log(100.0)).exp()
        if self.objective == "siglip":
            logits = scale * (img_emb @ txt_emb.t()) + self.logit_bias
            n = img_emb.shape[0]
            labels = 2 * torch.eye(n, device=img_emb.device) - 1  # +1 diag, -1 off-diag
            loss = -F.logsigmoid(labels * logits).sum() / n
        else:
            logits = scale * (img_emb @ txt_emb.t())
            labels = torch.arange(img_emb.shape[0], device=img_emb.device)
            loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
        return {"loss": loss}
