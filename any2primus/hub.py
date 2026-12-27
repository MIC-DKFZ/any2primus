"""Hugging Face Hub loader and canonical volume preprocessing for Any2Primus checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download

from .data.resample import (
    center_crop_or_pad,
    normalize_image_intensity,
    resample_to_target_spacing,
)
from .data.transforms import MultiHUWindowing, slices_to_tensor_multichannel
from .distill import PrimusClassifier, build_student
from .model.clip import PrimusGlobalCLIP

DEFAULT_REPO_ID = "dzimmerdkfz/any2primus"


@dataclass(frozen=True)
class PretrainedSpec:
    """Metadata describing a released Any2Primus checkpoint in the Hugging Face repo."""

    name: str
    model_file: str
    input_channels: int
    input_shape: tuple[int, int, int]
    preprocessing: str  # "multi_window" | "isotropic_2mm"
    default_head: str
    heads: dict[str, int]
    text_towers: dict[str, tuple[str, str]]


PRETRAINED_MODELS: dict[str, PretrainedSpec] = {
    "base_192": PretrainedSpec(
        name="base_192",
        model_file="base_192/model.pt",
        input_channels=3,
        input_shape=(192, 192, 192),
        preprocessing="multi_window",
        default_head="default",
        heads={},
        text_towers={
            "default": (
                "text_towers/joint4_cxr_bert/text_tower.pt",
                "text_towers/joint4_cxr_bert/config.yaml",
            )
        },
    ),
    "base_160": PretrainedSpec(
        name="base_160",
        model_file="base_160/model.pt",
        input_channels=3,
        input_shape=(160, 160, 160),
        preprocessing="multi_window",
        default_head="default",
        heads={},
        text_towers={
            "default": (
                "text_towers/joint4_cxr_bert/text_tower.pt",
                "text_towers/joint4_cxr_bert/config.yaml",
            )
        },
    ),
    "v3_full_joint": PretrainedSpec(
        name="v3_full_joint",
        model_file="v3_full_joint/model.pt",
        input_channels=3,
        input_shape=(192, 192, 192),
        preprocessing="multi_window",
        default_head="default",
        heads={},
        text_towers={
            "default": (
                "text_towers/v3_full_joint_cxr_bert/text_tower.pt",
                "text_towers/v3_full_joint_cxr_bert/config.yaml",
            )
        },
    ),
    "joint3": PretrainedSpec(
        name="joint3",
        model_file="joint3/model.pt",
        input_channels=1,
        input_shape=(160, 160, 160),
        preprocessing="isotropic_2mm",
        default_head="dinov2",
        heads={"dinov2": 0, "dinov3": 1, "pe336": 2},
        text_towers={
            "dinov2": (
                "text_towers/joint3_dinov2_cxr_bert/text_tower.pt",
                "text_towers/joint3_dinov2_cxr_bert/config.yaml",
            ),
            "dinov3": (
                "text_towers/joint3_dinov3_cxr_bert/text_tower.pt",
                "text_towers/joint3_dinov3_cxr_bert/config.yaml",
            ),
            "pe336": (
                "text_towers/joint3_pe336_cxr_bert/text_tower.pt",
                "text_towers/joint3_pe336_cxr_bert/config.yaml",
            ),
        },
    ),
}


def _resolve_spec_and_head(
    name: str, head: str | int | None = None
) -> tuple[PretrainedSpec, str, int]:
    """Validate model name and head selector, returning ``(spec, head_name, head_index)``."""
    if name not in PRETRAINED_MODELS:
        raise ValueError(
            f"Unknown Any2Primus model {name!r}. Choose from: {', '.join(PRETRAINED_MODELS)}"
        )
    spec = PRETRAINED_MODELS[name]
    if not spec.heads:
        if head not in (None, "default", -1, "-1"):
            raise ValueError(
                f"Model {name!r} has a single projection head; do not specify head={head!r}."
            )
        return spec, "default", -1

    if head is None:
        head_name = spec.default_head
    elif isinstance(head, int) or (isinstance(head, str) and head.isdigit()):
        idx = int(head)
        by_idx = {v: k for k, v in spec.heads.items()}
        if idx not in by_idx:
            raise ValueError(
                f"Invalid head index {idx} for {name!r}; expected one of {sorted(by_idx)}"
            )
        head_name = by_idx[idx]
    else:
        head_name = str(head).lower().replace("-", "")
        if head_name == "pe":
            head_name = "pe336"
        if head_name not in spec.heads:
            raise ValueError(
                f"Unknown head {head!r} for {name!r}; expected one of {list(spec.heads)} or 0..{len(spec.heads) - 1}"
            )
    return spec, head_name, spec.heads[head_name]


def download_pretrained(
    name: str = "base_192",
    *,
    head: str | int | None = None,
    with_text: bool = True,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> dict[str, Any]:
    """Download checkpoint files for a released Any2Primus model from Hugging Face Hub.

    Returns a dictionary containing local ``Path`` entries (``checkpoint``, and
    ``text_checkpoint`` / ``text_config`` when ``with_text=True``) along with the
    resolved ``head_name``, ``head_index``, ``input_channels``, ``input_shape``,
    and ``preprocessing`` mode.
    """
    spec, head_name, head_index = _resolve_spec_and_head(name, head)
    dl_kwargs = {
        "repo_id": repo_id,
        "revision": revision,
        "cache_dir": str(cache_dir) if cache_dir is not None else None,
        "token": token,
    }
    checkpoint = Path(hf_hub_download(filename=spec.model_file, **dl_kwargs))
    text_checkpoint: Path | None = None
    text_config: Path | None = None
    if with_text:
        txt_file, cfg_file = spec.text_towers[head_name]
        text_checkpoint = Path(hf_hub_download(filename=txt_file, **dl_kwargs))
        text_config = Path(hf_hub_download(filename=cfg_file, **dl_kwargs))
    return {
        "name": spec.name,
        "repo_id": repo_id,
        "checkpoint": checkpoint,
        "text_checkpoint": text_checkpoint,
        "text_config": text_config,
        "head_name": head_name,
        "head_index": head_index,
        "input_channels": spec.input_channels,
        "input_shape": spec.input_shape,
        "preprocessing": spec.preprocessing,
    }


def _load_vision_weights(
    encoder: PrimusClassifier,
    payload: dict[str, Any],
    *,
    projection: torch.nn.Linear | None = None,
    head_index: int = -1,
) -> None:
    """Load either a single-head (``base_192``/``base_160``) or multi-head (``joint3``) payload."""
    state = payload.get("model", payload)
    if any(k.startswith("student.") for k in state):
        shared = {k[len("student.") :]: v for k, v in state.items() if k.startswith("student.")}
        missing, unexpected = encoder.load_state_dict(shared, strict=False)
        allowed_missing = {"head.weight", "head.bias"}
        if set(missing) - allowed_missing or unexpected:
            raise RuntimeError(
                f"Incompatible multi-head student checkpoint: missing={missing}, unexpected={unexpected}"
            )
        if projection is not None:
            if head_index < 0:
                raise ValueError("Multi-head checkpoint requires a non-negative head_index")
            prefix = f"heads.{head_index}."
            proj_state = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            if not proj_state:
                raise RuntimeError(f"Checkpoint has no {prefix} projection weights")
            projection.load_state_dict(proj_state, strict=True)
    else:
        encoder.load_state_dict(state, strict=True)
        if projection is not None:
            if "proj" not in payload:
                raise RuntimeError("Single-head checkpoint is missing 'proj' weights")
            projection.load_state_dict(payload["proj"], strict=True)


def load_pretrained(
    name: str = "base_192",
    *,
    head: str | int | None = None,
    with_text: bool = True,
    device: str | torch.device = "cpu",
    grad_checkpointing: bool = False,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | bool | None = None,
) -> PrimusGlobalCLIP | PrimusClassifier:
    """Download and instantiate a pretrained Any2Primus model in eval mode.

    Args:
        name: Model variant in ``dzimmerdkfz/any2primus`` (``"base_192"``,
            ``"base_160"``, or ``"joint3"``).
        head: Teacher embedding head for ``"joint3"`` (``"dinov2"`` / ``0``,
            ``"dinov3"`` / ``1``, or ``"pe336"`` / ``2``; defaults to ``"dinov2"``).
            Leave ``None`` for ``"base_192"`` and ``"base_160"``.
        with_text: When ``True`` (default), returns a ``PrimusGlobalCLIP`` pairing
            the 3D PrimusV3-S vision encoder with its aligned CXR-BERT text tower.
            When ``False``, downloads only the vision weights and returns a
            standalone ``PrimusClassifier`` encoder for downstream transfer.
        device: Target device for the returned model.
        grad_checkpointing: Enable EVA activation checkpointing (useful for fine-tuning).
        repo_id: Hugging Face model repository ID.
        revision: Optional Git revision (branch, tag, or commit SHA).
        cache_dir: Optional local Hugging Face cache directory.
        token: Optional Hugging Face Hub token (not needed for the public repo).
    """
    assets = download_pretrained(
        name,
        head=head,
        with_text=with_text,
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        token=token,
    )
    vis_payload = torch.load(assets["checkpoint"], map_location="cpu", weights_only=False)

    if not with_text:
        encoder = build_student(
            "primus_v3s",
            input_channels=assets["input_channels"],
            input_shape=assets["input_shape"],
            grad_checkpointing=grad_checkpointing,
        )
        _load_vision_weights(encoder, vis_payload, projection=None, head_index=assets["head_index"])
        return encoder.to(device).eval()

    txt_cfg = yaml.safe_load(Path(assets["text_config"]).read_text())["model"]
    model = PrimusGlobalCLIP(
        input_shape=assets["input_shape"],
        input_channels=assets["input_channels"],
        proj_dim=txt_cfg.get("proj_dim", 512),
        objective=txt_cfg.get("objective", "siglip"),
        text_model_name=txt_cfg.get("text_model_name", "cxr_bert"),
        text_lora_rank=txt_cfg.get("text_lora_rank", 8),
        text_lora_alpha=txt_cfg.get("text_lora_alpha", 16.0),
        text_pretrained=False,
        text_max_length=txt_cfg.get("text_max_length", 256),
        text_pool=txt_cfg.get("text_pool", "auto"),
        grad_checkpointing=grad_checkpointing,
    )
    _load_vision_weights(
        model.image_encoder,
        vis_payload,
        projection=model.projection,
        head_index=assets["head_index"],
    )
    txt_payload = torch.load(assets["text_checkpoint"], map_location="cpu", weights_only=False)
    txt_state = txt_payload.get("model", txt_payload)
    text_tower_state = {
        k[len("text_tower.") :]: v for k, v in txt_state.items() if k.startswith("text_tower.")
    }
    text_proj_state = {
        k[len("text_proj.") :]: v for k, v in txt_state.items() if k.startswith("text_proj.")
    }
    if not text_tower_state or not text_proj_state:
        raise RuntimeError(
            f"Text checkpoint {assets['text_checkpoint']} is missing text_tower/text_proj weights"
        )
    model.text_tower.load_state_dict(text_tower_state, strict=True)
    model.text_proj.load_state_dict(text_proj_state, strict=True)
    with torch.no_grad():
        if "logit_scale" in txt_state:
            model.logit_scale.copy_(txt_state["logit_scale"].to(model.logit_scale.dtype))
        if "logit_bias" in txt_state and model.logit_bias is not None:
            model.logit_bias.copy_(txt_state["logit_bias"].to(model.logit_bias.dtype))
    return model.to(device).eval()


def preprocess_ct_volume(
    volume_hu: np.ndarray | torch.Tensor,
    *,
    variant: str = "base_192",
    spacing_zyx: tuple[float, float, float] | list[float] | None = None,
) -> torch.Tensor:
    """Convert a raw Hounsfield-unit CT volume ``(D, H, W)`` to a model input tensor ``(C, D', H', W')``.

    - ``"base_192"`` / ``"base_160"``: uniformly samples 192 or 160 axial slices,
      applies the 3-channel multi-window HU transform (lung / mediastinal / bone),
      bilinearly resizes each slice to ``192×192`` or ``160×160``, and applies
      ImageNet normalization, returning ``(3, S, S, S)``.
    - ``"joint3"``: resamples to 2.0 mm isotropic spacing (requires ``spacing_zyx``),
      center-crops or pads with ``-1000`` HU to ``160³``, clips ``[-1000, 200]`` HU,
      and linearly scales to ``[-1, 1]``, returning ``(1, 160, 160, 160)``.
    """
    spec, _, _ = _resolve_spec_and_head(variant)
    vol = (
        volume_hu.detach().cpu().numpy()
        if isinstance(volume_hu, torch.Tensor)
        else np.asarray(volume_hu)
    )
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3D (D, H, W) HU volume, got shape {tuple(vol.shape)}")
    vol = np.asarray(vol, dtype=np.float32)

    if spec.preprocessing == "multi_window":
        size = spec.input_shape[0]
        sel = np.linspace(0, vol.shape[0] - 1, size, dtype=int)
        slices = MultiHUWindowing()(vol[sel]).transpose(1, 0, 2, 3)  # (S, 3, H, W)
        tensor = slices_to_tensor_multichannel(slices, img_size=size, augment=False)
        return tensor.permute(1, 0, 2, 3).contiguous()  # (3, S, S, S)

    if spacing_zyx is None:
        raise ValueError(
            "spacing_zyx=(dz, dy, dx) in mm is required when preprocessing for 'joint3'."
        )
    resampled = resample_to_target_spacing(vol, list(spacing_zyx), [2.0, 2.0, 2.0])
    cropped = center_crop_or_pad(resampled, spec.input_shape, pad_value=-1000.0)
    normed = normalize_image_intensity(cropped, clip_range=(-1000.0, 200.0), norm_range=(-1.0, 1.0))
    return torch.from_numpy(np.ascontiguousarray(normed, dtype=np.float32)).unsqueeze(0)
