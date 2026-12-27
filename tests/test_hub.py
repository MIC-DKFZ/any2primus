"""Fast CPU unit tests for Hugging Face Hub loading and CT preprocessing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import yaml

import any2primus
from any2primus import hub
from any2primus.distill import build_student
from any2primus.model import PrimusGlobalCLIP, ProjectionHead


def test_registry_and_head_resolution() -> None:
    assert set(hub.PRETRAINED_MODELS) == {"base_192", "base_160", "v3_full_joint", "joint3"}

    for variant in ("base_192", "v3_full_joint"):
        spec, hname, hidx = hub._resolve_spec_and_head(variant)
        assert spec.input_channels == 3 and spec.input_shape == (192, 192, 192)
        assert hname == "default" and hidx == -1

    spec, hname, hidx = hub._resolve_spec_and_head("joint3")
    assert spec.input_channels == 1 and spec.input_shape == (160, 160, 160)
    assert hname == "dinov2" and hidx == 0

    for alias, expected in (("dinov3", 1), ("1", 1), (2, 2), ("pe336", 2), ("PE-336", 2), ("pe", 2)):
        _, _, idx = hub._resolve_spec_and_head("joint3", alias)
        assert idx == expected

    with pytest.raises(ValueError, match="Unknown Any2Primus model"):
        hub._resolve_spec_and_head("nonexistent")
    with pytest.raises(ValueError, match="single projection head"):
        hub._resolve_spec_and_head("base_192", head="dinov2")
    with pytest.raises(ValueError, match="Unknown head"):
        hub._resolve_spec_and_head("joint3", head="siglip2")
    with pytest.raises(ValueError, match="Invalid head index"):
        hub._resolve_spec_and_head("joint3", head=5)


def test_preprocess_ct_volume_shapes_and_parity() -> None:
    rng = np.random.default_rng(0)
    vol = rng.uniform(-1100.0, 1400.0, size=(24, 32, 32)).astype(np.float32)

    out_160 = hub.preprocess_ct_volume(vol, variant="base_160")
    assert out_160.shape == (3, 160, 160, 160)
    assert out_160.dtype == torch.float32
    assert torch.isfinite(out_160).all()

    out_192 = hub.preprocess_ct_volume(vol, variant="base_192")
    assert out_192.shape == (3, 192, 192, 192)
    assert out_192.dtype == torch.float32

    with pytest.raises(ValueError, match="spacing_zyx"):
        hub.preprocess_ct_volume(vol, variant="joint3")

    out_j3 = hub.preprocess_ct_volume(vol, variant="joint3", spacing_zyx=(2.0, 2.0, 2.0))
    assert out_j3.shape == (1, 160, 160, 160)
    assert float(out_j3.min()) >= -1.0 - 1e-6 and float(out_j3.max()) <= 1.0 + 1e-6

    with pytest.raises(ValueError, match="3D"):
        hub.preprocess_ct_volume(vol[0], variant="base_160")


class _StubTextEncoder(nn.Module):
    def __init__(self, embed_dim: int = 32):
        super().__init__()
        self.embed_dim = embed_dim
        self.fc = nn.Linear(embed_dim, embed_dim)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.fc(input_ids.float())


def test_load_pretrained_single_and_multihead_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise download_pretrained + load_pretrained for both checkpoint layouts without network."""
    tiny_shape = (32, 32, 32)
    # Build tiny synthetic single-head (3-ch) and multi-head (1-ch) checkpoints.
    single_student = build_student("primus_v3s", input_channels=3, input_shape=tiny_shape)
    single_proj = nn.Linear(single_student.embed_dim, 64)
    single_pt = tmp_path / "base_tiny.pt"
    torch.save({"model": single_student.state_dict(), "proj": single_proj.state_dict()}, single_pt)

    multi_student = build_student("primus_v3s", input_channels=1, input_shape=tiny_shape)
    head0 = nn.Linear(multi_student.embed_dim, 64)
    head2 = nn.Linear(multi_student.embed_dim, 64)
    multi_state = {f"student.{k}": v for k, v in multi_student.state_dict().items()}
    multi_state.update({f"heads.0.{k}": v for k, v in head0.state_dict().items()})
    multi_state.update({f"heads.2.{k}": v for k, v in head2.state_dict().items()})
    multi_pt = tmp_path / "joint3_tiny.pt"
    torch.save({"model": multi_state}, multi_pt)

    # Tiny paired text tower + config
    stub_txt = _StubTextEncoder(embed_dim=32)
    stub_proj = ProjectionHead(32, 64)
    txt_pt = tmp_path / "text_tower.pt"
    torch.save(
        {
            "model": {
                **{f"text_tower.{k}": v for k, v in stub_txt.state_dict().items()},
                **{f"text_proj.{k}": v for k, v in stub_proj.state_dict().items()},
                "logit_scale": torch.tensor(2.5),
                "logit_bias": torch.tensor(-8.0),
            }
        },
        txt_pt,
    )
    txt_cfg = tmp_path / "config.yaml"
    txt_cfg.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "proj_dim": 64,
                    "objective": "siglip",
                    "text_model_name": "cxr_bert",
                    "text_lora_rank": 8,
                    "text_lora_alpha": 16.0,
                    "text_max_length": 256,
                    "text_pool": "cls",
                }
            }
        )
    )

    patched_models = {
        "base_192": replace(hub.PRETRAINED_MODELS["base_192"], input_shape=tiny_shape),
        "joint3": replace(hub.PRETRAINED_MODELS["joint3"], input_shape=tiny_shape),
    }
    monkeypatch.setattr(hub, "PRETRAINED_MODELS", patched_models)

    file_map = {
        "base_192/model.pt": single_pt,
        "joint3/model.pt": multi_pt,
        "text_towers/joint4_cxr_bert/text_tower.pt": txt_pt,
        "text_towers/joint4_cxr_bert/config.yaml": txt_cfg,
        "text_towers/joint3_pe336_cxr_bert/text_tower.pt": txt_pt,
        "text_towers/joint3_pe336_cxr_bert/config.yaml": txt_cfg,
    }
    monkeypatch.setattr(hub, "hf_hub_download", lambda *, filename, **_: str(file_map[filename]))
    monkeypatch.setattr(
        "any2primus.model.clip.LoRATextEncoder",
        lambda *args, **kwargs: _StubTextEncoder(embed_dim=32),
    )

    # 1) Vision-only loading (skips text tower completely)
    enc_192 = any2primus.load_pretrained("base_192", with_text=False)
    x3 = torch.randn(1, 3, *tiny_shape)
    with torch.inference_mode():
        assert torch.allclose(enc_192.encode(x3), single_student.eval().encode(x3), atol=1e-5)

    enc_j3 = any2primus.load_pretrained("joint3", with_text=False)
    x1 = torch.randn(1, 1, *tiny_shape)
    with torch.inference_mode():
        assert torch.allclose(enc_j3.encode(x1), multi_student.eval().encode(x1), atol=1e-5)

    # 2) Full vision + text PrimusGlobalCLIP loading
    clip_192 = any2primus.load_pretrained("base_192", with_text=True)
    assert isinstance(clip_192, PrimusGlobalCLIP)
    assert float(clip_192.logit_scale) == pytest.approx(2.5)
    assert float(clip_192.logit_bias) == pytest.approx(-8.0)
    with torch.inference_mode():
        emb = clip_192.encode_image(x3)
        assert emb.shape == (1, 64)
        assert float(emb.norm(dim=-1)) == pytest.approx(1.0, abs=1e-5)

    clip_j3 = any2primus.load_pretrained("joint3", head="pe336", with_text=True)
    assert isinstance(clip_j3, PrimusGlobalCLIP)
    assert torch.allclose(clip_j3.projection.weight, head2.weight)
    with torch.inference_mode():
        emb = clip_j3.encode_image(x1)
        assert emb.shape == (1, 64)
        txt = clip_j3.encode_text(torch.randn(1, 32), torch.ones(1, 32, dtype=torch.long))
        assert txt.shape == (1, 64)
