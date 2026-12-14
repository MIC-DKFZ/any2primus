"""Fast CPU smoke tests for Any2Primus models, data transforms, metrics, and scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from any2primus.data.resample import center_crop_or_pad, normalize_image_intensity
from any2primus.data.splits import ctrate_patient_id, group_holdout
from any2primus.data.transforms import MultiHUWindowing, norm_for_backbone
from any2primus.distill import build_student
from any2primus.model import QueryAttentionPooling
from any2primus.model.lora import LoRAConv2d, LoRALinear
from any2primus.utils import (
    DiceCELoss,
    DiceMeter,
    apply_overrides,
    compute_auroc,
    compute_retrieval_metrics,
    pool_dense_patch_tokens,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_query_attention_pooling_is_permutation_invariant() -> None:
    torch.manual_seed(0)
    pool = QueryAttentionPooling(embed_dim=32)
    x = torch.randn(2, 12, 32)
    perm = torch.randperm(12)
    v_orig, _ = pool(x)
    v_perm, _ = pool(x[:, perm])
    assert torch.allclose(v_orig, v_perm, atol=1e-6)


def test_primus_v3s_student_forward_and_dense_pooling() -> None:
    student = build_student("primus_v3s", num_classes=18, input_shape=(32, 32, 32))
    x = torch.randn(1, 1, 32, 32, 32)
    tokens = student.encode_tokens(x)
    assert tokens.shape[0] == 1
    assert tokens.shape[1] == 4 * 4 * 4
    pooled = student.pool_tokens(tokens)
    assert pooled.shape == (1, student.embed_dim)
    logits = student(x)
    assert logits.shape == (1, 18)

    # Dense 2D slice patch tokens -> 3D pseudo-volume pooling
    patch_tokens = torch.randn(1, 8, 16, 64)
    dense = pool_dense_patch_tokens(patch_tokens, grid_size=4)
    assert dense.shape == (1, 4, 4, 4, 64)


def test_lora_zero_init_identity() -> None:
    base_lin = torch.nn.Linear(16, 24)
    wrapped_lin = LoRALinear(base_lin, rank=4, alpha=8.0)
    x = torch.randn(3, 16)
    assert torch.allclose(base_lin(x), wrapped_lin(x), atol=1e-6)

    base_conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1)
    wrapped_conv = LoRAConv2d(base_conv, rank=2, alpha=4.0)
    img = torch.randn(2, 3, 8, 8)
    assert torch.allclose(base_conv(img), wrapped_conv(img), atol=1e-6)


def test_ct_preprocessing_and_splits() -> None:
    vol = np.linspace(-1200, 1600, 8 * 8 * 8, dtype=np.float32).reshape(8, 8, 8)
    mw = MultiHUWindowing(["lung", "mediastinal", "bone"])(vol)
    assert mw.shape == (3, 8, 8, 8)
    assert 0.0 <= float(mw.min()) <= float(mw.max()) <= 1.0

    normed = normalize_image_intensity(vol, clip_range=(-1000.0, 200.0), norm_range=(-1.0, 1.0))
    assert -1.0 <= float(normed.min()) <= float(normed.max()) <= 1.0
    cropped = center_crop_or_pad(normed, (10, 6, 8), pad_value=-1.0)
    assert cropped.shape == (10, 6, 8)

    assert ctrate_patient_id("ctrate__train_42_a_1.mla") == "train_42"
    holdout = group_holdout(["p1", "p2", "p3", "p4"], n_holdout=1)
    assert holdout == frozenset({"p4"})
    assert norm_for_backbone("dinov2_vit_l") == "imagenet"
    assert norm_for_backbone("pe_core_l") == "siglip"
    assert norm_for_backbone("siglip2_vit_l") == "siglip"


def test_retrieval_auroc_and_dice_metrics() -> None:
    eye = torch.eye(8)
    ret = compute_retrieval_metrics(eye, eye)
    assert ret["mean_R@1"] == pytest.approx(100.0)
    assert ret["mean_auc"] == pytest.approx(1.0)

    labels = np.array([[1, 0]] * 6 + [[0, 1]] * 6, dtype=np.float32)
    preds = np.array([[0.9, 0.1]] * 6 + [[0.1, 0.9]] * 6, dtype=np.float32)
    auroc = compute_auroc(labels, preds, ["a", "b"])
    assert auroc["mean_auroc"] == pytest.approx(1.0)

    logits = torch.zeros(1, 4, 4, 4, 4)
    target = torch.ones(1, 4, 4, 4, dtype=torch.long)
    logits[:, 1] = 10.0
    loss, parts = DiceCELoss(num_classes=4)(logits, target)
    assert float(loss) < 0.1 and "ce" in parts and "dice" in parts
    meter = DiceMeter(num_classes=4)
    meter.update(logits, target)
    assert meter.compute()["mean_fg_dice"] == pytest.approx(1.0, abs=1e-4)


def test_config_overrides() -> None:
    cfg = {"dataset": {"max_train_samples": 1000}, "model": {"pretrained": True}}
    apply_overrides(cfg, ["dataset.max_train_samples=null", "model.pretrained=false", "training.seed=42"])
    assert cfg["dataset"]["max_train_samples"] is None
    assert cfg["model"]["pretrained"] is False
    assert cfg["training"]["seed"] == 42


@pytest.mark.parametrize(
    "rel_path",
    [
        "scripts/data/download_ct_rate.py",
        "scripts/data/prepare_ct_rate_mlarray.py",
        "scripts/data/build_ctrate_manifests.py",
        "scripts/data/resample_student_volumes.py",
        "scripts/data/attach_reports_to_cache.py",
        "scripts/data/attach_labels_to_cache.py",
        "scripts/data/prepare_ctrate_official_val.py",
        "scripts/data/prepare_ctrate_seg_masks.py",
        "scripts/data/prepare_inspect_1000.py",
        "scripts/data/prepare_radchestct.py",
        "scripts/train/train_teacher.py",
        "scripts/train/precompute_teacher_targets.py",
        "scripts/train/distill_single.py",
        "scripts/train/distill_joint3.py",
        "scripts/train/train_direct_3d_clip.py",
        "scripts/train/train_inflated_3d_clip.py",
        "scripts/eval/eval_retrieval.py",
        "scripts/eval/bootstrap_retrieval.py",
        "scripts/eval/benchmark_efficiency.py",
        "scripts/eval/eval_teacher_resolution.py",
        "scripts/eval/eval_teacher_orbit.py",
        "scripts/eval/eval_student_zorder.py",
        "scripts/eval/probe_frozen_prior.py",
        "scripts/eval/analyze_frozen_prior.py",
        "scripts/eval/probe_frozen_organs.py",
        "scripts/eval/analyze_lora_cka.py",
        "scripts/eval/analyze_lora_rank.py",
        "scripts/eval/eval_zeroshot_cls.py",
        "scripts/eval/train_cls_probe.py",
        "scripts/eval/train_cls_transfer.py",
        "scripts/eval/train_seg_transfer.py",
        "scripts/baselines/download_baselines.py",
        "scripts/baselines/extract_features.py",
        "scripts/baselines/eval_retrieval.py",
        "scripts/baselines/eval_zeroshot_cls.py",
        "scripts/baselines/eval_jolia_zeroshot_cls.py",
        "scripts/baselines/train_cls_transfer.py",
    ],
)
def test_script_cli_help(rel_path: str) -> None:
    """Every shipped CLI script imports cleanly and renders --help."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / rel_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(REPO_ROOT)},
    )
    assert result.returncode == 0, f"{rel_path} --help failed:\n{result.stderr}"
