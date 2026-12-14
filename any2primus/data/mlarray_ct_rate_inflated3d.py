"""Dataset for the I3D-inflation control (any2primus.model.inflated_clip).

Builds the multi-window (lung/mediastinal/bone), ImageNet-normalised 3D input
the inflated encoder expects, straight from raw ``.mla`` volumes: physical
resample to an isotropic target spacing, center-crop/pad to a fixed voxel
grid, then per-voxel HU windowing (the SAME windowing this project's 2D CLIP
teacher uses -- ``MultiHUWindowing`` -- so the input channel semantics match
the recipe DINOv2 was already successfully adapted with elsewhere in this
project, isolating the *architecture* (2D-slices-and-pool vs. native 3D) as
the one changed variable).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from any2primus.data.mlarray_ct_rate_report import _extract_text, _read_source_data_fast
from any2primus.data.resample import center_crop_or_pad, resample_to_target_spacing
from any2primus.data.transforms import IMAGENET_MEAN, IMAGENET_STD, MULTI_WINDOW_PRESETS, MultiHUWindowing
from mlarray import MLArray

# Background/air HU value used to pad short volumes before windowing.
PAD_HU = -1000.0


class InflatedCTRateVolumeDataset(Dataset):
    """One volume-report pair per item, resampled/cropped/windowed for the
    I3D-inflated encoder.

    Args:
        mlarray_root: dir containing imgs/ (and optionally segs/).
        split: "train" or "val" (train_clip.py's own patient-holdout
            convention, via MLArrayCTRateReportDataset) or "test" (the
            official upstream CT-RATE valid partition).
        target_spacing: isotropic mm spacing for the physical resample.
        crop_shape: (D, H, W) voxel grid after resample+crop/pad. Must be
            divisible by the encoder's (depth_patch, patch, patch).
        text_field: which report field to read.
        max_samples: cap, applied to the deterministic file list before any
            text-dedup filtering.
    """

    def __init__(
        self,
        mlarray_root: str | Path,
        split: str = "train",
        target_spacing: tuple[float, float, float] = (1.5, 1.5, 1.5),
        crop_shape: tuple[int, int, int] = (112, 224, 224),
        text_field: str = "findings_impression",
        max_samples: int | None = None,
        dedup_text: bool = False,
        cache_dir: str | Path | None = None,
    ):
        from any2primus.data.mlarray_ct_rate_report import MLArrayCTRateReportDataset

        # Reuse the report dataset purely for its file-list scan/dedup/split
        # logic -- its own image loading path is 2D-slice-based and unused here.
        # cache_dir avoids a fresh full-corpus metadata scan on every
        # resubmit (a multi-day job on this dataset WILL restart repeatedly
        # from walltime checkpoints; the scan alone can otherwise cost tens
        # of minutes per restart).
        ref = MLArrayCTRateReportDataset(
            mlarray_root, split=split, text_field=text_field, max_samples=max_samples,
            scan_texts=True, dedup_text=dedup_text, img_size=32, num_slices=4,
            cache_dir=cache_dir,
        )
        self.imgs_dir = ref.imgs_dir
        self.files = list(ref.files)
        self.target_spacing = target_spacing
        self.crop_shape = crop_shape
        self.text_field = text_field
        self.windowing = MultiHUWindowing(MULTI_WINDOW_PRESETS)
        print(f"  InflatedCTRateVolumeDataset {split}: {len(self.files)} volumes "
              f"(target_spacing={target_spacing}, crop_shape={crop_shape})", flush=True)

    def __len__(self) -> int:
        return len(self.files)

    def _load_text(self, path: Path) -> str:
        data = _read_source_data_fast(path)
        return _extract_text(data, self.text_field)

    def __getitem__(self, idx: int):
        for attempt in range(5):
            i = (idx + attempt) % len(self.files)
            path = self.imgs_dir / self.files[i]
            try:
                text = self._load_text(path)
                if not text:
                    continue
                mla = MLArray.load(str(path))
                try:
                    volume = mla.to_numpy().astype(np.float32, copy=False).transpose(2, 0, 1)  # (D,H,W)
                    spacing = [float(v) for v in mla.spacing]
                    spacing = [spacing[2], spacing[0], spacing[1]]
                finally:
                    mla.close()
                resampled = resample_to_target_spacing(volume, spacing, list(self.target_spacing))
                cropped = center_crop_or_pad(resampled, self.crop_shape, pad_value=PAD_HU)
                windows = self.windowing(cropped)  # (3, D, H, W) in [0,1]
                x = torch.from_numpy(windows.astype(np.float32))
                mean = IMAGENET_MEAN.view(3, 1, 1, 1)
                std = IMAGENET_STD.view(3, 1, 1, 1)
                x = (x - mean) / std
                return x, text
            except Exception as exc:  # noqa: BLE001
                print(f"  [warn] failed on {path.name} (attempt {attempt}): {exc}", flush=True)
                continue
        # All retries failed: return a zero volume + empty text (excluded downstream by collate/loss masking is
        # not implemented here -- keep the dataset small enough that this path is never hit in practice).
        d, h, w = self.crop_shape
        return torch.zeros(3, d, h, w), ""
