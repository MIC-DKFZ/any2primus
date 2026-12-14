"""
Segmentation dataset for CT-RATE: chest CT volumes (.mla) paired with their
TotalSegmentator organ masks (.mla in the sibling ``segs/`` directory).

Root layout:
    <mlarray_root>/
        imgs/   ctrate__train_<id>.mla
        segs/   ctrate__train_<id>_seg.mla   (int labels 0..117; 0 = background)

Two dataset variants:
  • MLArrayCTRateSegDataset      — loads the full .mla on the fly. Correct but
    heavily NFS-I/O bound (each sample cold-reads two ~228 MB volumes to use a
    96-slice downsampled subset).
  • MLArrayCTRateSegCacheDataset — reads tiny pre-processed .npz tiles written by
    ``scripts/precompute_seg.py`` (uint8 windowed slices + uint8 mask). This is
    the path used for real training: ~3 MB/sample, fast and page-cache friendly.

Each __getitem__ returns:
    x:   (S, 3, img_size, img_size)  windowed + per-backbone-normalised CT slices
    seg: (S, seg_size, seg_size)     int64 organ-class indices

The same uniformly-sampled slice indices and the same random flips are applied
to image and mask so they stay voxel-aligned.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from mlarray import MLArray
from torch.utils.data import Dataset

from .splits import ctrate_patient_id, resolve_ctrate_val_patients
from .transforms import HUWindowing, resolve_norm, sample_slices

# TotalSegmentator v2 emits labels 1..117 (+ background 0).
NUM_SEG_CLASSES = 118


def select_seg_files(
    imgs_dir: Path, segs_dir: Path, split: str, max_samples: int | None
) -> list[str]:
    """Image filenames (for `split`) that have a matching seg file, deterministically
    subsampled. Shared by the on-the-fly dataset, the cache dataset and the
    precompute script so they all operate on the identical subset (seed 42).

    "test" is the fixed official "valid" split; "train"/"val" both come out of
    the official "train" split, partitioned by patient (see .splits) so the
    held-out patients match every other CT-RATE dataset class exactly.
    """
    underlying = "valid" if split == "test" else "train"
    prefix = f"ctrate__{underlying}_"
    seg_names = {
        f for f in os.listdir(segs_dir)
        if f.startswith(prefix) and f.endswith("_seg.mla")
    }
    files = sorted(
        f for f in os.listdir(imgs_dir)
        if f.startswith(prefix) and f.endswith(".mla") and "_seg" not in f
        and f.replace(".mla", "_seg.mla") in seg_names
    )
    if split in ("train", "val"):
        val_patients = resolve_ctrate_val_patients(str(imgs_dir))
        if split == "val":
            files = [f for f in files if ctrate_patient_id(f) in val_patients]
        else:
            files = [f for f in files if ctrate_patient_id(f) not in val_patients]
    if max_samples is not None and max_samples < len(files):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(files), size=max_samples, replace=False)
        files = [files[i] for i in sorted(idx)]
    return files


def _img_to_tensor(
    img_slices_01: np.ndarray,
    img_size: int,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """(S,H,W) in [0,1] → (S,3,img,img) normalised per the given backbone's stats."""
    t = torch.from_numpy(np.ascontiguousarray(img_slices_01)).float()  # (S,H,W)
    t = t.unsqueeze(1).expand(-1, 3, -1, -1).contiguous()
    if t.shape[-1] != img_size:
        t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
    t = (t - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
    return t


def _apply_flips(img_s: np.ndarray, seg_s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.random.random() > 0.5:
        img_s, seg_s = img_s[:, :, ::-1], seg_s[:, :, ::-1]
    if np.random.random() > 0.5:
        img_s, seg_s = img_s[:, ::-1, :], seg_s[:, ::-1, :]
    return img_s, seg_s


class MLArrayCTRateSegDataset(Dataset):
    """On-the-fly variant: load + window + sample directly from the .mla files."""

    def __init__(
        self,
        mlarray_root: str | Path,
        split: str = "train",
        num_slices: int = 96,
        img_size: int = 224,
        seg_size: int = 64,
        augment: bool = True,
        hu_preset: str = "lung",
        max_samples: int | None = None,
        num_seg_classes: int = NUM_SEG_CLASSES,
        normalization: str | None = None,
    ):
        self.imgs_dir = Path(mlarray_root) / "imgs"
        self.segs_dir = Path(mlarray_root) / "segs"
        self.num_slices = num_slices
        self.img_size = img_size
        self.seg_size = seg_size
        self.augment = augment and (split == "train")
        self.windowing = HUWindowing.from_preset(hu_preset)
        self.num_seg_classes = num_seg_classes
        self.norm_mean, self.norm_std = resolve_norm(normalization)
        self.files = select_seg_files(self.imgs_dir, self.segs_dir, split, max_samples)
        print(f"  MLArray CT-RATE seg {split}: {len(self.files)} volumes (with masks) "
              f"| seg_size={seg_size} classes={num_seg_classes}")

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, path: Path) -> np.ndarray:
        return MLArray.load(str(path)).to_numpy().transpose(2, 0, 1)  # (H,W,D)→(D,H,W)

    def __getitem__(self, idx: int):
        for attempt in range(5):
            try:
                fname = self.files[(idx + attempt) % len(self.files)]
                img = self.windowing(self._load(self.imgs_dir / fname).astype(np.float32))
                seg = self._load(self.segs_dir / fname.replace(".mla", "_seg.mla"))
                img_s = sample_slices(img, self.num_slices)
                seg_s = sample_slices(seg, self.num_slices)
                if self.augment:
                    img_s, seg_s = _apply_flips(img_s, seg_s)
                x = _img_to_tensor(img_s, self.img_size, self.norm_mean, self.norm_std)
                m = torch.from_numpy(np.ascontiguousarray(seg_s)).float().unsqueeze(1)
                m = F.interpolate(m, size=(self.seg_size, self.seg_size), mode="nearest")
                m = m.squeeze(1).long().clamp_(0, self.num_seg_classes - 1)
                return x, m
            except Exception:
                continue
        return (torch.zeros(self.num_slices, 3, self.img_size, self.img_size),
                torch.zeros(self.num_slices, self.seg_size, self.seg_size, dtype=torch.long))


class MLArrayCTRateSegCacheDataset(Dataset):
    """Reads pre-processed uint8 tiles (img + seg) from a precompute cache dir."""

    def __init__(
        self,
        cache_split_dir: str | Path,
        img_size: int = 224,
        augment: bool = True,
        num_seg_classes: int = NUM_SEG_CLASSES,
        normalization: str | None = None,
    ):
        self.dir = Path(cache_split_dir)
        self.img_size = img_size
        self.augment = augment
        self.num_seg_classes = num_seg_classes
        self.norm_mean, self.norm_std = resolve_norm(normalization)
        self.files = sorted(f for f in os.listdir(self.dir) if f.endswith(".npz"))
        print(f"  seg cache {self.dir.name}: {len(self.files)} tiles "
              f"| augment={augment} classes={num_seg_classes}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        for attempt in range(5):
            try:
                d = np.load(self.dir / self.files[(idx + attempt) % len(self.files)])
                img_s = d["img"].astype(np.float32) / 255.0  # (S,H,W) in [0,1]
                seg_s = d["seg"].astype(np.int64)            # (S,sh,sw)
                if self.augment:
                    img_s, seg_s = _apply_flips(img_s, seg_s)
                x = _img_to_tensor(img_s, self.img_size, self.norm_mean, self.norm_std)
                m = torch.from_numpy(np.ascontiguousarray(seg_s)).long().clamp_(
                    0, self.num_seg_classes - 1)
                return x, m
            except Exception:
                continue
        sh = self.num_seg_classes  # unreachable-ish fallback shape from first file
        return (torch.zeros(1, 3, self.img_size, self.img_size),
                torch.zeros(1, sh, sh, dtype=torch.long))


def build_mlarray_ct_rate_seg_loaders(
    mlarray_root: str,
    batch_size: int = 2,
    num_slices: int = 96,
    img_size: int = 224,
    seg_size: int = 64,
    num_workers: int = 8,
    hu_preset: str = "lung",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    num_seg_classes: int = NUM_SEG_CLASSES,
    prefetch_factor: int = 2,
    cache_dir: str | None = None,
    normalization: str | None = None,
):
    if cache_dir:
        train_ds = MLArrayCTRateSegCacheDataset(
            Path(cache_dir) / "train", img_size=img_size, augment=True,
            num_seg_classes=num_seg_classes, normalization=normalization)
        val_ds = MLArrayCTRateSegCacheDataset(
            Path(cache_dir) / "valid", img_size=img_size, augment=False,
            num_seg_classes=num_seg_classes, normalization=normalization)
    else:
        train_ds = MLArrayCTRateSegDataset(
            mlarray_root, split="train", num_slices=num_slices, img_size=img_size,
            seg_size=seg_size, augment=True, hu_preset=hu_preset,
            max_samples=max_train_samples, num_seg_classes=num_seg_classes,
            normalization=normalization)
        val_ds = MLArrayCTRateSegDataset(
            mlarray_root, split="val", num_slices=num_slices, img_size=img_size,
            seg_size=seg_size, augment=False, hu_preset=hu_preset,
            max_samples=max_val_samples, num_seg_classes=num_seg_classes,
            normalization=normalization)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
        pin_memory=True, persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None)
    return train_loader, val_loader
