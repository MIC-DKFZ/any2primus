from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ImageNet stats used for DINOv2 / DINOv3 backbones (grayscale repeated to 3ch)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).float()
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).float()

# SigLIP2 / Perception-Encoder use symmetric [-1, 1] normalisation (0.5/0.5).
HALF_MEAN = torch.tensor([0.5, 0.5, 0.5]).float()
HALF_STD = torch.tensor([0.5, 0.5, 0.5]).float()

# Named normalisation presets → (mean, std). Selected per-backbone so each
# foundation model sees inputs in the distribution it was pretrained on.
NORM_PRESETS: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
    "imagenet": (IMAGENET_MEAN, IMAGENET_STD),
    "siglip": (HALF_MEAN, HALF_STD),
    "half": (HALF_MEAN, HALF_STD),
}


def norm_for_backbone(backbone_name: str) -> str:
    """Return the normalisation preset name a backbone was pretrained with.

    SigLIP2 and the Perception Encoder expect [-1, 1] (0.5/0.5); DINOv2/DINOv3
    (and everything else) expect ImageNet stats.
    """
    n = (backbone_name or "").lower()
    if "siglip" in n or n.startswith("pe_") or "pe_core" in n or "perception" in n:
        return "siglip"
    return "imagenet"


def resolve_norm(normalization: str | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Map a preset name (or None → imagenet) to (mean, std) tensors."""
    if not normalization:
        return NORM_PRESETS["imagenet"]
    if normalization not in NORM_PRESETS:
        raise ValueError(
            f"Unknown normalization preset '{normalization}'. Choices: {sorted(NORM_PRESETS)}"
        )
    return NORM_PRESETS[normalization]


# Standard HU window presets
HU_WINDOWS = {
    "lung": (-600, 1500),  # center, width  → [-1350, 150] HU
    "mediastinal": (50, 400),  # soft tissue    → [-150,  250] HU
    "abdomen": (40, 400),  # soft tissue    → [-160,  240] HU
    "bone": (400, 1800),  # bone           → [-500, 1300] HU
    "brain": (40, 80),  # brain          → [0,     80]  HU
    "liver": (60, 160),  # liver          → [-20,  140]  HU
}

# Multi-window: map three complementary HU windows to the three input channels
# instead of replicating one window 3×. A single lung window saturates all soft
# tissue / calcium above +150 HU to white, blinding the model to ~half the
# CT-RATE labels (cardiomegaly, pericardial/pleural effusion, lymphadenopathy,
# arterial/coronary calcification, hiatal hernia). The three windows give the
# 3-channel ViT genuinely different tissue contrasts.
MULTI_WINDOW_PRESETS = ["lung", "mediastinal", "bone"]

# Abdomen/pelvis-optimised multi-window set.
MULTI_WINDOW_PRESETS_ABDOMEN = ["lung", "abdomen", "bone"]

# Named multi-window sets selectable via a dataset's ``hu_preset``.
MULTI_WINDOW_SETS: dict[str, list[str]] = {
    "multi": MULTI_WINDOW_PRESETS,
    "multiwindow": MULTI_WINDOW_PRESETS,
    "multi_abdomen": MULTI_WINDOW_PRESETS_ABDOMEN,
    "multiwindow_abdomen": MULTI_WINDOW_PRESETS_ABDOMEN,
}


# ---------------------------------------------------------------------------
# Volume-level preprocessing
# ---------------------------------------------------------------------------


class HUWindowing:
    """Clip and normalise a CT volume to [0, 1] using an HU window."""

    def __init__(self, window_center: float, window_width: float):
        self.lo = window_center - window_width / 2.0
        self.hi = window_center + window_width / 2.0

    @classmethod
    def from_preset(cls, preset: str) -> HUWindowing:
        center, width = HU_WINDOWS[preset]
        return cls(center, width)

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        clipped = np.clip(volume, self.lo, self.hi)
        return (clipped - self.lo) / (self.hi - self.lo)


class MultiHUWindowing:
    """Apply several HU windows to a volume, one per output channel.

    Returns a (K, D, H, W) float array in [0, 1] (K = number of windows). Used
    to build a multi-window 3-channel input for the 2D foundation model.
    """

    def __init__(self, presets: list[str] | None = None):
        presets = presets or MULTI_WINDOW_PRESETS
        self.windows = [HUWindowing.from_preset(p) for p in presets]

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        return np.stack([w(volume) for w in self.windows], axis=0)  # (K, D, H, W)


class ZScoreNorm:
    """Z-score normalise (for MRI), then clip to [-3, 3] and scale to [0, 1]."""

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        mu = volume.mean()
        sigma = volume.std() + 1e-8
        z = (volume - mu) / sigma
        z = np.clip(z, -3.0, 3.0)
        return (z + 3.0) / 6.0  # maps [-3, 3] → [0, 1]


# ---------------------------------------------------------------------------
# Slice sampling
# ---------------------------------------------------------------------------


def sample_slices(
    volume: np.ndarray,
    num_slices: int | None,
    axis: int = 0,
) -> np.ndarray:
    """
    Extract 2-D slices along `axis` and optionally subsample.

    Args:
        volume:     (D, H, W) float32 in [0, 1]
        num_slices: if None, return all slices; otherwise uniform-sample
        axis:       0=axial, 1=sagittal, 2=coronal

    Returns:
        (S, H', W') float32
    """
    if axis == 0:
        slices = volume  # (D, H, W)
    elif axis == 1:
        slices = volume.transpose(1, 0, 2)  # (H, D, W)
    else:
        slices = volume.transpose(2, 0, 1)  # (W, D, H)

    if num_slices is not None and len(slices) != num_slices:
        indices = np.linspace(0, len(slices) - 1, num_slices, dtype=int)
        slices = slices[indices]

    return slices


# ---------------------------------------------------------------------------
# Tensor conversion
# ---------------------------------------------------------------------------


def slices_to_tensor(
    slices: np.ndarray,
    img_size: int = 224,
    augment: bool = False,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Convert (S, H, W) float32 array to a normalised (S, 3, img_size, img_size) tensor.

    Augmentations (volume-consistent, i.e. same transform for all slices):
      - random horizontal flip
      - random vertical flip

    ``mean``/``std`` select the per-backbone normalisation (default ImageNet).
    """
    slices = slices.copy()

    if augment:
        if np.random.random() > 0.5:
            slices = slices[:, :, ::-1]  # horizontal flip
        if np.random.random() > 0.5:
            slices = slices[:, ::-1, :]  # vertical flip

    # (S, H, W) → (S, 3, H, W) by repeating grayscale to RGB
    t = torch.from_numpy(slices.copy()).float()  # (S, H, W)
    t = t.unsqueeze(1).expand(-1, 3, -1, -1).clone()  # (S, 3, H, W)

    # Resize
    import torch.nn.functional as F

    t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)

    mean = IMAGENET_MEAN if mean is None else torch.as_tensor(mean, dtype=t.dtype, device=t.device)
    std = IMAGENET_STD if std is None else torch.as_tensor(std, dtype=t.dtype, device=t.device)
    t = (t - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

    return t  # (S, 3, img_size, img_size)


def slices_to_tensor_multichannel(
    slices: np.ndarray,
    img_size: int = 224,
    augment: bool = False,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert a multi-window slice stack to a normalised (S, 3, img_size, img_size) tensor.

    Args:
        slices: (S, 3, H, W) float32 array in [0, 1], where the 3 channels are
                different HU windows of the same slice (NOT a repeated grayscale).
        mean/std: per-backbone normalisation (default ImageNet).
    """
    slices = slices.copy()
    if augment:
        if np.random.random() > 0.5:
            slices = slices[:, :, :, ::-1]  # horizontal flip
        if np.random.random() > 0.5:
            slices = slices[:, :, ::-1, :]  # vertical flip

    t = torch.from_numpy(slices.copy()).float()  # (S, 3, H, W)
    t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
    mean = IMAGENET_MEAN if mean is None else torch.as_tensor(mean, dtype=t.dtype, device=t.device)
    std = IMAGENET_STD if std is None else torch.as_tensor(std, dtype=t.dtype, device=t.device)
    return (t - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)  # (S, 3, img_size, img_size)


# ---------------------------------------------------------------------------
# Padding collation for variable-length sequences
# ---------------------------------------------------------------------------


def pad_slice_sequence(
    tensors: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Pad a list of (S_i, 3, H, W) tensors to the same S length.

    Returns:
        padded: (B, S_max, 3, H, W)
        mask:   (B, S_max) bool, True = valid
    """
    max_s = max(t.shape[0] for t in tensors)
    B = len(tensors)
    C, H, W = tensors[0].shape[1:]
    padded = torch.zeros(B, max_s, C, H, W)
    mask = torch.zeros(B, max_s, dtype=torch.bool)
    for i, t in enumerate(tensors):
        s = t.shape[0]
        padded[i, :s] = t
        mask[i, :s] = True
    return padded, mask


# ---------------------------------------------------------------------------
# GPU batch augmentor
# ---------------------------------------------------------------------------


class VolumeAugmentor(nn.Module):
    """
    GPU-side augmentor for CT slice batches of shape (B, S, 3, H, W).

    All geometric transforms are volume-consistent: the same spatial parameters
    are applied to every slice S within a volume, so anatomical structure is
    preserved across slices. Intensity noise is slice-independent (fine for CTs).

    Transforms applied:
      - Random horizontal flip         (p_flip_h, volume-consistent)
      - Random vertical flip           (p_flip_v, volume-consistent)
      - Random in-plane affine         (rotation ± max_rotation °, uniform scale
                                        in scale_range, volume-consistent)
      - Axial position/spacing jitter  (depth shift + depth scale)
      - Per-window intensity jitter    (channel gain + offset)
      - Additive Gaussian noise        (noise_std, slice-independent, prob p_noise)

    Args:
        p_flip_h:     Probability of horizontal flip per volume.
        p_flip_v:     Probability of vertical flip per volume.
        max_rotation: Max rotation in degrees (uniform in [-max, +max]).
        scale_range:  (min, max) uniform scale factor.
        noise_std:    Std of additive Gaussian noise (in ImageNet-normalised space).
        p_noise:      Probability of applying noise to a given volume.
    """

    def __init__(
        self,
        p_flip_h: float = 0.5,
        p_flip_v: float = 0.5,
        max_rotation: float = 15.0,
        scale_range: tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.02,
        p_noise: float = 0.5,
        max_depth_shift: int = 0,
        depth_scale_range: tuple[float, float] = (1.0, 1.0),
        channel_gain_range: tuple[float, float] = (1.0, 1.0),
        channel_offset_std: float = 0.0,
    ):
        super().__init__()
        self.p_flip_h = p_flip_h
        self.p_flip_v = p_flip_v
        self.max_rotation_rad = math.radians(max_rotation)
        self.scale_min, self.scale_max = scale_range
        self.noise_std = noise_std
        self.p_noise = p_noise
        self.max_depth_shift = int(max_depth_shift)
        self.depth_scale_min, self.depth_scale_max = depth_scale_range
        self.channel_gain_min, self.channel_gain_max = channel_gain_range
        self.channel_offset_std = float(channel_offset_std)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        """
        Args:
            x: (B, S, 3, H, W) float32, ImageNet-normalised, on GPU.
            generator: optional dedicated RNG for the random draws below (all
                `torch.rand`/`randint`/`randn` calls use it when given, instead
                of the default global generator). Pass the SAME generator
                (reset to the same state beforehand, e.g. via a saved
                `get_state()`/`set_state()` snapshot) across multiple calls to
                give several different tensors the identical random transform
                -- e.g. so 3 axis-reoriented views of the same volume get one
                consistent rotation/scale/flip instead of 3 independent draws.
        Returns:
            Augmented tensor, same shape.
        """
        B, S, C, H, W = x.shape
        device = x.device

        # --- Axial coverage jitter (one mapping per volume) ---
        if self.max_depth_shift > 0 or (self.depth_scale_min, self.depth_scale_max) != (1.0, 1.0):
            center = (S - 1) / 2.0
            base = torch.arange(S, device=device, dtype=torch.float32).view(1, S)
            depth_scale = self.depth_scale_min + torch.rand(
                B, 1, device=device, generator=generator
            ) * (self.depth_scale_max - self.depth_scale_min)
            if self.max_depth_shift > 0:
                shift = torch.randint(
                    -self.max_depth_shift,
                    self.max_depth_shift + 1,
                    (B, 1),
                    device=device,
                    generator=generator,
                )
            else:
                shift = torch.zeros(B, 1, device=device)
            indices = ((base - center) / depth_scale + center + shift).round().long()
            indices = indices.clamp_(0, S - 1)
            gather_idx = indices.view(B, S, 1, 1, 1).expand(B, S, C, H, W)
            x = torch.gather(x, 1, gather_idx)

        # --- Flips (vectorised, volume-consistent) ---
        if self.p_flip_h > 0:
            mask = (torch.rand(B, device=device, generator=generator) < self.p_flip_h).view(
                B, 1, 1, 1, 1
            )
            x = torch.where(mask, x.flip(-1), x)
        if self.p_flip_v > 0:
            mask = (torch.rand(B, device=device, generator=generator) < self.p_flip_v).view(
                B, 1, 1, 1, 1
            )
            x = torch.where(mask, x.flip(-2), x)

        # --- Affine (rotation + isotropic scale, volume-consistent) ---
        # Draw one (angle, scale) per volume, then broadcast to all S slices.
        angles = (
            torch.rand(B, device=device, generator=generator) * 2.0 - 1.0
        ) * self.max_rotation_rad
        scales = self.scale_min + torch.rand(B, device=device, generator=generator) * (
            self.scale_max - self.scale_min
        )

        cos_a = torch.cos(angles) * scales  # (B,)
        sin_a = torch.sin(angles) * scales  # (B,)
        zeros = torch.zeros(B, device=device)

        # theta: (B, 2, 3) affine matrices for F.affine_grid
        theta = torch.stack(
            [
                torch.stack([cos_a, -sin_a, zeros], dim=1),
                torch.stack([sin_a, cos_a, zeros], dim=1),
            ],
            dim=1,
        )  # (B, 2, 3)

        # Broadcast one matrix per volume to all S slices → (B*S, 2, 3)
        theta_rep = theta.unsqueeze(1).expand(B, S, 2, 3).reshape(B * S, 2, 3)

        x_flat = x.reshape(B * S, C, H, W)
        grid = F.affine_grid(theta_rep, x_flat.shape, align_corners=False)
        x_flat = F.grid_sample(
            x_flat,
            grid,
            mode="bilinear",
            padding_mode="reflection",
            align_corners=False,
        )
        x = x_flat.view(B, S, C, H, W)

        # --- Multi-window intensity jitter (one gain/offset per channel/volume) ---
        if (self.channel_gain_min, self.channel_gain_max) != (1.0, 1.0):
            gain = self.channel_gain_min + torch.rand(
                B, 1, C, 1, 1, device=device, generator=generator
            ) * (self.channel_gain_max - self.channel_gain_min)
            x = x * gain
        if self.channel_offset_std > 0:
            offset = torch.randn(
                B, 1, C, 1, 1, device=device, generator=generator
            ) * self.channel_offset_std
            x = x + offset

        # --- Gaussian noise (slice-independent) ---
        if self.noise_std > 0 and self.p_noise > 0:
            vol_mask = (torch.rand(B, device=device, generator=generator) < self.p_noise).view(
                B, 1, 1, 1, 1
            )
            noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
            noise = noise * self.noise_std
            x = x + noise * vol_mask.float()

        return x
