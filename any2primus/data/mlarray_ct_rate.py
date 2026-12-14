"""
AnyMC3D dataset adapter for CT-RATE data stored as mlarray (.mla) files.

Root layout:
    <mlarray_root>/
        imgs/   ctrate__train_<id>.mla   ctrate__valid_<id>.mla
        segs/   ctrate__train_<id>_seg.mla …

Labels (18 CT-RATE findings) are embedded directly in each .mla's metadata —
no separate CSV is needed.

Load time is ~5-7 s/file from the network share (same as NIfTI), so this
dataset benefits from the same caching / local-copy strategy as CTRATEDataset.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mlarray import MLArray
from torch.utils.data import Dataset

from .splits import ctrate_patient_id, resolve_ctrate_val_patients
from .transforms import (
    MULTI_WINDOW_PRESETS,
    HUWindowing,
    MultiHUWindowing,
    resolve_norm,
    sample_slices,
    slices_to_tensor,
    slices_to_tensor_multichannel,
)

CT_RATE_LABELS: list[str] = [
    "Medical material",
    "Arterial wall calcification",
    "Cardiomegaly",
    "Pericardial effusion",
    "Coronary artery wall calcification",
    "Hiatal hernia",
    "Lymphadenopathy",
    "Emphysema",
    "Atelectasis",
    "Lung nodule",
    "Lung opacity",
    "Pulmonary fibrotic sequela",
    "Pleural effusion",
    "Mosaic attenuation pattern",
    "Peribronchial thickening",
    "Consolidation",
    "Bronchiectasis",
    "Interlobular septal thickening",
]

NUM_CLASSES = len(CT_RATE_LABELS)


class MLArrayCTRateDataset(Dataset):
    """
    CT-RATE chest multi-abnormality dataset backed by mlarray (.mla) files.

    Compared to CTRATEDataset (NIfTI):
      • Labels are read directly from .mla metadata — no CSV join.
      • Files are blosc2-compressed (4× smaller on disk).
      • Same network-I/O bottleneck applies; use a local copy for speed.

    Args:
        mlarray_root: Directory containing `imgs/` and `segs/` subdirs.
        split:        "train" or "valid".
        num_slices:   Axial slices to sample uniformly per volume.
        img_size:     Resize each slice to (img_size × img_size).
        augment:      Random horizontal/vertical flips (volume-consistent).
        hu_preset:    HU window preset ("lung", "mediastinal", …).
        max_samples:  Cap dataset size for quick smoke tests.
    """

    def __init__(
        self,
        mlarray_root: str | Path,
        split: str = "train",
        num_slices: int = 96,
        img_size: int = 224,
        augment: bool = True,
        hu_preset: str = "lung",
        max_samples: int | None = None,
        label_csv_path: str | Path | None = None,
        normalization: str | None = None,
        strict_io: bool = False,
    ):
        self.imgs_dir = Path(mlarray_root) / "imgs"
        self.strict_io = strict_io
        self.split = split
        self.num_slices = num_slices
        self.img_size = img_size
        self.augment = augment and (split == "train")
        # Per-backbone input normalisation (ImageNet vs SigLIP/PE [-1,1]).
        self.norm_mean, self.norm_std = resolve_norm(normalization)
        # Multi-window: 3 complementary HU windows as the 3 input channels.
        self.multi_window = hu_preset in ("multi", "multiwindow")
        if self.multi_window:
            self.windowing = MultiHUWindowing(MULTI_WINDOW_PRESETS)
        else:
            self.windowing = HUWindowing.from_preset(hu_preset)

        # "test" is the fixed official "valid" split; "train"/"val" both come out
        # of the official "train" split, partitioned by patient (see .splits).
        underlying = "valid" if split == "test" else "train"
        prefix = f"ctrate__{underlying}_"
        all_files = sorted(
            f
            for f in os.listdir(self.imgs_dir)
            if f.startswith(prefix) and f.endswith(".mla") and "_seg" not in f
        )
        if split in ("train", "val"):
            val_patients = resolve_ctrate_val_patients(str(self.imgs_dir))
            if split == "val":
                all_files = [f for f in all_files if ctrate_patient_id(f) in val_patients]
            else:
                all_files = [f for f in all_files if ctrate_patient_id(f) not in val_patients]

        if max_samples is not None and max_samples < len(all_files):
            rng = np.random.default_rng(42)
            idx = rng.choice(len(all_files), size=max_samples, replace=False)
            all_files = [all_files[i] for i in sorted(idx)]

        self.files = all_files
        self.label_csv_path = Path(label_csv_path) if label_csv_path else None
        print(f"  MLArray CT-RATE {split}: {len(self.files)} volumes")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Try up to 5 consecutive indices to skip corrupted files gracefully
        for attempt in range(5):
            try:
                path = self.imgs_dir / self.files[(idx + attempt) % len(self.files)]
                mla = MLArray.load(str(path))
                volume = mla.to_numpy().astype(np.float32)  # (H, W, D)
                volume = volume.transpose(2, 0, 1)  # → (D, H, W)
                if self.multi_window:
                    # (K, D, H, W) windows → sample the SAME slice indices across
                    # channels → (S, K, H, W) → normalised (S, 3, H, W) tensor.
                    vol_k = self.windowing(volume)  # (K, D, H, W)
                    d = vol_k.shape[1]
                    idx = np.linspace(0, d - 1, self.num_slices, dtype=int)
                    slices = vol_k[:, idx].transpose(1, 0, 2, 3)  # (S, K, H, W)
                    x = slices_to_tensor_multichannel(
                        slices, self.img_size, self.augment,
                        mean=self.norm_mean, std=self.norm_std,
                    )
                else:
                    volume = self.windowing(volume)
                    slices = sample_slices(volume, self.num_slices)  # (S, H, W)
                    x = slices_to_tensor(
                        slices, self.img_size, self.augment,
                        mean=self.norm_mean, std=self.norm_std,
                    )  # (S, 3, H, W)
                labels = _extract_labels(mla)
                return x, labels
            except Exception:
                if self.strict_io:
                    # A cached target must never be paired with a different volume.
                    raise
                continue
        x = torch.zeros(self.num_slices, 3, self.img_size, self.img_size)
        return x, torch.zeros(NUM_CLASSES)

    @property
    def label_names(self) -> list[str]:
        return CT_RATE_LABELS

    def class_frequencies(self) -> np.ndarray:
        """Return fraction of positive samples per class for pos_weight computation.

        Tries in order:
         1. CT-RATE label CSV at the known sibling location (instant).
         2. Sample 50 files and read embedded metadata (slow but self-contained).
        """
        # Fast path: explicit CSV path passed at construction, or try known location.
        # Only exact for "test" (== the official "valid" CSV, unmodified). "train"/
        # "val" are carved subsets of the official "train" CSV, so skip the fast
        # path for them and fall through to the accurate per-file sample below.
        csv_path = self.label_csv_path
        if csv_path is not None and csv_path.exists():
            import pandas as pd

            df = pd.read_csv(csv_path)
            if all(c in df.columns for c in CT_RATE_LABELS):
                return df[CT_RATE_LABELS].values.mean(axis=0)

        # Slow path: load embedded metadata from a random sample of files
        import random

        sample = random.sample(self.files, min(50, len(self.files)))
        counts = np.zeros(NUM_CLASSES, dtype=np.float64)
        n = 0
        for fname in sample:
            try:
                mla = MLArray.load(str(self.imgs_dir / fname))
                clf = _read_classification_meta(mla)
                if clf is not None:
                    counts += np.array([float(clf.get(k, 0.0)) for k in CT_RATE_LABELS])
                    n += 1
            except Exception:
                continue
        return counts / max(n, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_classification_meta(mla: Any) -> dict | None:
    """Pull the 18-label classification dict from .mla metadata."""
    try:
        return mla.meta.to_mapping()["source"]["data"]["classification"]
    except (KeyError, AttributeError):
        return None


def _extract_labels(mla: Any) -> torch.Tensor:
    clf = _read_classification_meta(mla)
    if clf is not None:
        vals = [float(clf.get(k, 0.0)) for k in CT_RATE_LABELS]
    else:
        vals = [0.0] * NUM_CLASSES
    return torch.tensor(vals, dtype=torch.float32)


def build_mlarray_ct_rate_loaders(
    mlarray_root: str,
    batch_size: int = 8,
    num_slices: int = 96,
    img_size: int = 224,
    num_workers: int = 8,
    hu_preset: str = "lung",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    label_csv_dir: str | None = None,
    normalization: str | None = None,
    include_test: bool = False,
    persistent_workers: bool | None = None,
) -> (
    tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]
    | tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]
):
    # "train"/"val" are carved subsets of the official train CSV, so no exact CSV
    # fast path applies to them (MLArrayCTRateDataset falls back to a per-file
    # metadata sample); only "test" (== official "valid") has an exact CSV.
    train_ds = MLArrayCTRateDataset(
        mlarray_root,
        split="train",
        num_slices=num_slices,
        img_size=img_size,
        augment=True,
        hu_preset=hu_preset,
        max_samples=max_train_samples,
        normalization=normalization,
    )
    val_ds = MLArrayCTRateDataset(
        mlarray_root,
        split="val",
        num_slices=num_slices,
        img_size=img_size,
        augment=False,
        hu_preset=hu_preset,
        max_samples=max_val_samples,
        normalization=normalization,
    )
    test_ds = None
    if include_test:
        # Fixed held-out set (the official upstream "valid" split). Not used for
        # model selection — only meant for a final read-out at the end.
        test_csv = (
            Path(label_csv_dir) / "valid_predicted_labels.csv" if label_csv_dir else None
        )
        test_ds = MLArrayCTRateDataset(
            mlarray_root,
            split="test",
            num_slices=num_slices,
            img_size=img_size,
            augment=False,
            hu_preset=hu_preset,
            max_samples=max_val_samples,
            label_csv_path=test_csv,
            normalization=normalization,
        )
    if persistent_workers is None:
        persistent_workers = num_workers > 0

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent_workers,
        prefetch_factor=1 if num_workers > 0 else None,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=1 if num_workers > 0 else None,
    )
    if not include_test:
        return train_loader, val_loader
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
        prefetch_factor=1 if num_workers > 0 else None,
    )
    return train_loader, val_loader, test_loader
