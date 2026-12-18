"""Regression checks for SigLIP2/PE-core normalization across precompute and eval."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from any2primus.data.transforms import (
    HALF_MEAN,
    HALF_STD,
    MULTI_WINDOW_PRESETS,
    MultiHUWindowing,
    norm_for_backbone,
    slices_to_tensor_multichannel,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train"))

from precompute_teacher_targets import (  # noqa: E402
    build_report_dataset,
    preprocess_raw_ct_slices,
    verify_teacher_valid_retrieval,
)


def test_gpu_preprocess_siglip_matches_cpu_and_differs_from_imagenet() -> None:
    raw = np.linspace(-1400, 1400, 4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    windows = MultiHUWindowing(MULTI_WINDOW_PRESETS)(raw).transpose(1, 0, 2, 3)
    expected_siglip = slices_to_tensor_multichannel(
        windows, img_size=6, augment=False, mean=HALF_MEAN, std=HALF_STD
    )
    raw_t = torch.from_numpy(raw.astype(np.float16)).unsqueeze(0)
    actual_siglip = preprocess_raw_ct_slices(
        raw_t, img_size=6, hu_preset="multi", normalization="siglip"
    )[0].float()
    actual_imagenet = preprocess_raw_ct_slices(
        raw_t, img_size=6, hu_preset="multi", normalization="imagenet"
    )[0].float()

    torch.testing.assert_close(actual_siglip, expected_siglip, atol=3e-3, rtol=2e-3)
    assert not torch.allclose(actual_siglip, actual_imagenet)


def test_build_report_dataset_threads_normalization_for_cpu_path() -> None:
    ds_cfg = {
        "root_dir": "/fake/ctrate",
        "num_slices": 16,
        "img_size": 256,
        "hu_preset": "multi",
    }
    with mock.patch("precompute_teacher_targets.MLArrayCTRateReportDataset") as cls:
        build_report_dataset(
            ds_cfg, "valid", None, None, gpu_preprocess=False, normalization="siglip"
        )
        assert cls.call_args.kwargs["normalization"] == "siglip"


def test_valid_teacher_collapse_guard() -> None:
    collapsed = {"mean_R@1": 0.10, "mean_auc": 0.5561}
    healthy = {"mean_R@1": 20.36, "mean_auc": 0.9644}

    verify_teacher_valid_retrieval(healthy, n_samples=1516)
    verify_teacher_valid_retrieval(collapsed, n_samples=1516, allow_degraded=True)
    verify_teacher_valid_retrieval(collapsed, n_samples=16)

    raised = False
    try:
        verify_teacher_valid_retrieval(collapsed, n_samples=1516)
    except RuntimeError as exc:
        raised = "collapsed" in str(exc)
    assert raised, "expected RuntimeError on collapsed valid teacher retrieval"


def test_norm_for_backbone_selects_siglip_for_siglip2_and_pe() -> None:
    assert norm_for_backbone("siglip2_vit_l") == "siglip"
    assert norm_for_backbone("pe_core_l") == "siglip"
    assert norm_for_backbone("dinov2_vit_l") == "imagenet"
    assert norm_for_backbone("dinov3_vit_l") == "imagenet"
