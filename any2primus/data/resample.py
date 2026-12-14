"""Physical-spacing resampling, HU normalization, and center crop/pad for 3D CTs."""

from __future__ import annotations

import numpy as np

try:
    import SimpleITK as sitk
except ImportError:  # pragma: no cover
    sitk = None


def _ensure_sitk_available() -> None:
    if sitk is None:
        raise ImportError(
            "SimpleITK is required for resample_to_target_spacing (pip install SimpleITK)"
        )


def resample_to_target_spacing(
    image: np.ndarray,
    current_spacing: list[float],
    target_spacing: list[float],
    is_segmentation: bool = False,
) -> np.ndarray:
    """Resample a 3D volume ``(D, H, W)`` to ``target_spacing`` (mm, ``(z, y, x)`` order)."""
    _ensure_sitk_available()

    itk_spacing = list(reversed(current_spacing))
    itk_target_spacing = list(reversed(target_spacing))

    itk_image = sitk.GetImageFromArray(image)
    itk_image.SetSpacing(itk_spacing)

    resample_filter = sitk.ResampleImageFilter()
    resample_filter.SetOutputSpacing(itk_target_spacing)

    size = itk_image.GetSize()
    physical_size = [s * sp for s, sp in zip(size, itk_spacing)]
    output_size = [int(round(ps / ts)) for ps, ts in zip(physical_size, itk_target_spacing)]
    resample_filter.SetSize(output_size)
    resample_filter.SetInterpolator(
        sitk.sitkNearestNeighbor if is_segmentation else sitk.sitkLinear
    )
    resample_filter.SetOutputOrigin(itk_image.GetOrigin())
    resample_filter.SetOutputDirection(itk_image.GetDirection())

    resampled_itk = resample_filter.Execute(itk_image)
    return sitk.GetArrayFromImage(resampled_itk)


def normalize_image_intensity(
    image: np.ndarray,
    clip_range: tuple[float, float] | None = None,
    norm_range: tuple[float, float] = (-1.0, 1.0),
    poi: float | str | None = None,
) -> np.ndarray:
    """Clip CT Hounsfield units and linearly rescale to ``norm_range``."""
    hu_min, hu_max = (-1000.0, 200.0) if clip_range is None else (float(clip_range[0]), float(clip_range[1]))
    t_min, t_max = float(norm_range[0]), float(norm_range[1])

    image = np.nan_to_num(image, nan=hu_min, posinf=hu_max, neginf=hu_min)
    if poi == "colibri":
        return np.clip(image.astype(np.float32) / 1000.0, -1.0, 1.0).astype(np.float32)

    image = np.clip(image, hu_min, hu_max).astype(np.float32)
    if poi is None:
        input_range = hu_max - hu_min
        if input_range <= 0:
            raise ValueError("clip_range max must be greater than min.")
        image = ((image - hu_min) / input_range) * (t_max - t_min) + t_min
    else:
        poi_value = float(poi)
        target_center = (t_max + t_min) / 2.0
        target_half_width = (t_max - t_min) / 2.0
        max_deviation = max(abs(hu_min - poi_value), abs(hu_max - poi_value))
        if max_deviation == 0:
            raise ValueError("poi cannot be equal to both clip boundaries.")
        image = (image - poi_value) * (target_half_width / max_deviation) + target_center

    return image.astype(np.float32)


def center_crop_or_pad(
    volume: np.ndarray,
    target_shape: tuple[int, int, int],
    pad_value: float,
) -> np.ndarray:
    """Center-crop or center-pad each spatial axis independently to ``target_shape``."""
    out = np.full(target_shape, pad_value, dtype=volume.dtype)
    src_slices, dst_slices = [], []
    for src_dim, dst_dim in zip(volume.shape, target_shape):
        if src_dim >= dst_dim:
            start = (src_dim - dst_dim) // 2
            src_slices.append(slice(start, start + dst_dim))
            dst_slices.append(slice(0, dst_dim))
        else:
            start = (dst_dim - src_dim) // 2
            src_slices.append(slice(0, src_dim))
            dst_slices.append(slice(start, start + src_dim))
    out[tuple(dst_slices)] = volume[tuple(src_slices)]
    return out
