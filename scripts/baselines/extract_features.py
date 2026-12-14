#!/usr/bin/env python3
"""Extract frozen image features for the CT-RATE external linear probes.

This is intentionally a standalone script because the five public models have
incompatible dependency stacks.  It is run from the corresponding pinned
external environment on the cluster and writes a resumable float16 feature
matrix.  The manifest order is never changed: row ``i`` in ``features.npy``
always corresponds to row ``i`` in the immutable split manifest.

The model-specific preprocessing follows the released evaluators:

* CT-CLIP: 1.5/0.75/0.75 mm, HU clip, /1000, center crop/pad to 240x480x480.
* COLIPRI: 2 mm isotropic, HU clip/rescale, center crop/pad to 192^3.
* RadFinder/SPECTRE: released MONAI-equivalent spacing, [0, 1] HU scaling,
  largest-multiple center crop, and non-overlapping released windows.
* Jolia: the preprocessor bundled in the ``raidium/Jolia`` Hub snapshot.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import signal
import shutil
import subprocess
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


STOP_REQUESTED = False

# Identifier for the released COLIPRI processor invocation. Input caches carry
# this value and the transfer runners refuse a cache with a different pipeline.
COLIPRI_PREPROCESSING_ID = "colipri_processor_ras_2mm_linear_hu_v1"


def _stop(signum, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"received signal {signum}; stopping after the current volume", flush=True)


class _GpuMonitor:
    """Low-overhead nvidia-smi sampler for validating extraction utilization."""

    def __init__(self, device: torch.device, interval_s: float = 30.0):
        self.enabled = device.type == "cuda" and bool(torch.cuda.is_available())
        self.interval_s = interval_s
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        self.visible_indices = {
            int(value.strip())
            for value in visible.split(",")
            if value.strip().isdigit()
        }
        self.samples: list[float] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled:
            return

        def sample() -> None:
            while not self._stop.is_set():
                try:
                    output = subprocess.check_output(
                        [
                            "nvidia-smi",
                            "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
                            "--format=csv,noheader,nounits",
                        ],
                        text=True,
                        stderr=subprocess.DEVNULL,
                        timeout=5,
                    )
                    rows = []
                    for line in output.strip().splitlines():
                        fields = [field.strip() for field in line.split(",")]
                        if len(fields) >= 5:
                            rows.append(
                                (
                                    int(fields[0]),
                                    fields[1],
                                    float(fields[2]),
                                    float(fields[3]),
                                    float(fields[4]),
                                )
                            )
                    process_gpus = set()
                    try:
                        processes = subprocess.check_output(
                            [
                                "nvidia-smi",
                                "--query-compute-apps=pid,gpu_uuid",
                                "--format=csv,noheader,nounits",
                            ],
                            text=True,
                            stderr=subprocess.DEVNULL,
                            timeout=5,
                        )
                        for line in processes.strip().splitlines():
                            fields = [field.strip() for field in line.split(",")]
                            if len(fields) >= 2 and fields[0].isdigit() and int(fields[0]) == os.getpid():
                                process_gpus.add(fields[1])
                    except (OSError, subprocess.SubprocessError, ValueError):
                        pass
                    if process_gpus:
                        process_rows = [row for row in rows if row[1] in process_gpus]
                        if process_rows:
                            rows = process_rows
                    elif self.visible_indices:
                        visible_rows = [row for row in rows if row[0] in self.visible_indices]
                        if visible_rows:
                            rows = visible_rows
                    if rows:
                        util = max(row[2] for row in rows)
                        self.samples.append(util)
                        memory = max(rows, key=lambda row: row[3])
                        print(
                            f"gpu index={memory[0]} util={util:.0f}% "
                            f"memory={memory[3]:.0f}/{memory[4]:.0f}MiB",
                            flush=True,
                        )
                        if len(self.samples) % 60 == 0:
                            values = np.asarray(self.samples, dtype=np.float32)
                            print(
                                f"gpu util rolling summary: mean={values.mean():.1f}% "
                                f"p10={np.percentile(values, 10):.1f}% "
                                f"min={values.min():.1f}% samples={len(values)}",
                                flush=True,
                            )
                except (OSError, subprocess.SubprocessError, ValueError):
                    pass
                self._stop.wait(self.interval_s)

        self._thread = threading.Thread(target=sample, name="gpu-monitor", daemon=True)
        self._thread.start()

    def finish(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self.samples:
            values = np.asarray(self.samples, dtype=np.float32)
            print(
                f"gpu util summary: mean={values.mean():.1f}% "
                f"p10={np.percentile(values, 10):.1f}% "
                f"min={values.min():.1f}% samples={len(values)}",
                flush=True,
            )


def _load_manifest(path: Path) -> tuple[dict, list[dict]]:
    payload = json.loads(path.read_text())
    if not payload.get("manifest_sha256"):
        raise ValueError(f"manifest has no manifest_sha256: {path}")
    return payload, payload["items"]


def _load_mla_with_affine(
    path: str | Path,
) -> tuple[np.ndarray, tuple[float, float, float], np.ndarray]:
    """Load CT-RATE voxels together with the physical MLArray affine.

    COLIPRI's released TorchIO processor reorients to RAS before resampling,
    so using raw voxel values without this geometry is not protocol-faithful.
    """
    path = Path(path)
    if path.suffix == ".npz":
        # RAD-ChestCT's released arrays are (I, P, L) = (D, H, W), already
        # resampled to 0.8 mm isotropic.  The external pipelines below consume
        # the repository's (H, W, D) convention, hence the transpose.  Match
        # RadFinder's released NpzReader affine so orientation-sensitive
        # preprocessing (notably COLIPRI/TorchIO) sees the documented geometry.
        with np.load(path) as archive:
            if "ct" not in archive:
                raise KeyError(f"RAD-ChestCT archive has no 'ct' array: {path}")
            volume_dhw = np.asarray(archive["ct"], dtype=np.float32)
        if volume_dhw.ndim != 3:
            raise ValueError(f"unexpected RAD-ChestCT shape for {path}: {volume_dhw.shape}")
        volume = volume_dhw.transpose(1, 2, 0).copy()
        spacing = (0.8, 0.8, 0.8)
        affine_dhw = np.zeros((4, 4), dtype=np.float64)
        affine_dhw[2, 0] = -0.8
        affine_dhw[1, 1] = -0.8
        affine_dhw[0, 2] = -0.8
        affine_dhw[3, 3] = 1.0
        center = (np.asarray(volume_dhw.shape, dtype=np.float64) - 1.0) / 2.0
        affine_dhw[:3, 3] = -affine_dhw[:3, :3] @ center
        # Permuting (D,H,W)->(H,W,D) permutes affine voxel columns likewise.
        affine = affine_dhw[:, [1, 2, 0, 3]]
        return volume, spacing, affine

    from mlarray import MLArray

    mla = MLArray.load(str(path))
    try:
        volume = np.asarray(mla.to_numpy(), dtype=np.float32).copy()  # (H, W, D), raw HU
        spacing = getattr(mla, "spacing", None)
        if spacing is None:
            spacing = getattr(getattr(mla, "meta", None), "spatial", None).spacing
        spacing = tuple(float(value) for value in spacing)
        affine = np.asarray(mla.affine, dtype=np.float64).copy()
    finally:
        mla.close()
    if volume.ndim != 3 or len(spacing) != 3 or affine.shape != (4, 4):
        raise ValueError(
            f"unexpected MLArray geometry for {path}: "
            f"shape={volume.shape}, spacing={spacing}, affine={affine.shape}"
        )
    return volume, spacing, affine


def _load_mla(path: str | Path) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load raw CT-RATE HU voxels and spacing for non-COLIPRI pipelines."""
    volume, spacing, _ = _load_mla_with_affine(path)
    return volume, spacing


def _resample_dhw(
    volume_dhw: np.ndarray,
    spacing_dhw: tuple[float, float, float],
    target_dhw: tuple[float, float, float],
    default_value: float = -1000.0,
) -> np.ndarray:
    """SimpleITK interpolation in the repository's (D,H,W) convention."""
    try:
        import SimpleITK as sitk
    except ModuleNotFoundError:
        # RadFinder's pinned environment intentionally does not include
        # SimpleITK.  Its released MONAI Spacingd path is linear interpolation
        # on a channel-first tensor, which is equivalent here for canonical
        # MLArray volumes (the shared MLArray mirror is already RAS).
        shape = np.maximum(
            1,
            np.rint(
                np.asarray(volume_dhw.shape, dtype=np.float64)
                * np.asarray(spacing_dhw, dtype=np.float64)
                / np.asarray(target_dhw, dtype=np.float64)
            ).astype(np.int64),
        )
        return (
            F.interpolate(
                torch.from_numpy(volume_dhw)[None, None],
                size=tuple(int(value) for value in shape),
                mode="trilinear",
                align_corners=False,
            )[0, 0]
            .numpy()
            .astype(np.float32, copy=False)
        )

    image = sitk.GetImageFromArray(volume_dhw)
    image.SetSpacing(tuple(reversed(spacing_dhw)))  # SimpleITK uses (W,H,D)
    old_size = np.asarray(image.GetSize(), dtype=np.int64)
    old_spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    target_whd = tuple(float(value) for value in reversed(target_dhw))
    new_size = np.maximum(1, np.rint(old_size * old_spacing / np.asarray(target_whd))).astype(int)
    resampler = sitk.ResampleImageFilter()
    resampler.SetInterpolator(sitk.sitkLinear)
    resampler.SetOutputSpacing(target_whd)
    resampler.SetSize([int(value) for value in new_size])
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetDefaultPixelValue(default_value)
    return np.asarray(sitk.GetArrayFromImage(resampler.Execute(image)), dtype=np.float32)


def _center_crop_pad(x: np.ndarray, target: tuple[int, int, int], pad_value: float) -> np.ndarray:
    slices = []
    pads = []
    for current, wanted in zip(x.shape, target):
        start = max((current - wanted) // 2, 0)
        stop = min(start + wanted, current)
        slices.append(slice(start, stop))
        missing = wanted - (stop - start)
        pads.append((missing // 2, missing - missing // 2))
    cropped = x[tuple(slices)]
    return np.pad(cropped, pads, mode="constant", constant_values=pad_value)


def _ctclip_input(volume_hw_d: np.ndarray, spacing_hwd: tuple[float, float, float]) -> torch.Tensor:
    volume_dhw = volume_hw_d.transpose(2, 0, 1)
    spacing_dhw = (spacing_hwd[2], spacing_hwd[0], spacing_hwd[1])
    x = np.clip(volume_dhw, -1000.0, 1000.0)
    target = (1.5, 0.75, 0.75)
    shape = [max(1, int(x.shape[i] * spacing_dhw[i] / target[i])) for i in range(3)]
    x = F.interpolate(
        torch.from_numpy(x)[None, None], size=shape, mode="trilinear", align_corners=False
    )[0, 0]
    x = x / 1000.0
    x = torch.from_numpy(_center_crop_pad(x.numpy(), (240, 480, 480), -1.0))
    return x[None, None]


@lru_cache(maxsize=1)
def _colipri_processor():
    """Instantiate COLIPRI's released RAS->2-mm->HU->192-cube processor once."""
    from colipri.processor import get_processor

    return get_processor(image_only=True)


def _colipri_input(volume_whd: np.ndarray, affine: np.ndarray) -> torch.Tensor:
    """Apply COLIPRI's released processor to an MLArray volume exactly.

    TorchIO's ``(C, W, H, D)`` output from ``to_images_batch`` is the tensor
    convention that COLIPRI passes straight to ``model.encode_image``. It must
    not be manually transposed after the physical RAS orientation step.
    """
    import torchio as tio

    if volume_whd.ndim != 3 or tuple(np.asarray(affine).shape) != (4, 4):
        raise ValueError(
            "COLIPRI expects a 3-D MLArray volume and a 4x4 physical affine, "
            f"got {volume_whd.shape} and {np.asarray(affine).shape}"
        )
    image = tio.ScalarImage(
        tensor=torch.from_numpy(np.ascontiguousarray(volume_whd, dtype=np.float32))[None],
        affine=np.asarray(affine, dtype=np.float64),
    )
    processor = _colipri_processor()
    batch = processor.to_images_batch(processor.process_images(image))
    if tuple(batch.shape) != (1, 1, 192, 192, 192):
        raise RuntimeError(f"unexpected released COLIPRI output shape: {tuple(batch.shape)}")
    return batch.contiguous()


def _windowed_input(
    volume_hw_d: np.ndarray,
    spacing_hwd: tuple[float, float, float],
    pixdim: tuple[float, float, float],
    window: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (N,1,H,W,D) windows and a (1,3) grid, matching RadFinder."""
    x = np.clip(np.nan_to_num(volume_hw_d.transpose(2, 0, 1), nan=-1000.0, posinf=1000.0, neginf=-1000.0), -1000, 1000)
    x = (x + 1000.0) / 2000.0
    x = _resample_dhw(
        x,
        (spacing_hwd[2], spacing_hwd[0], spacing_hwd[1]),
        (pixdim[2], pixdim[0], pixdim[1]),
        default_value=0.0,
    ).transpose(1, 2, 0)  # (H,W,D)

    crop_shape = []
    for size, patch in zip(x.shape, window):
        multiple = size // patch
        crop_shape.append(multiple * patch if multiple > 0 else size)
    cropped = _center_crop_pad(
        x,
        tuple(max(size, patch) for size, patch in zip(crop_shape, window)),
        0.0,
    )
    # The helper above pads a short axis to its window and otherwise preserves
    # the largest multiple; its target is therefore exactly window-divisible.
    grid = tuple(int(cropped.shape[i] // window[i]) for i in range(3))
    patches = (
        torch.from_numpy(cropped)
        .view(grid[0], window[0], grid[1], window[1], grid[2], window[2])
        .permute(0, 2, 4, 1, 3, 5)
        .reshape(-1, window[0], window[1], window[2])
        .unsqueeze(1)
    )
    return patches, torch.tensor([grid], dtype=torch.int32)


def _build_ctclip(checkpoint: Path, device: torch.device):
    from ct_clip import CTCLIP
    from transformer_maskgit import CTViT
    from transformers import BertModel, BertTokenizer

    cxr_revision = "5157bdba1437a3aed316dacb1a5b68edf96b9902"
    tokenizer = BertTokenizer.from_pretrained(
        "microsoft/BiomedVLP-CXR-BERT-specialized", do_lower_case=True, revision=cxr_revision
    )
    text_encoder = BertModel.from_pretrained(
        "microsoft/BiomedVLP-CXR-BERT-specialized", revision=cxr_revision
    )
    text_encoder.resize_token_embeddings(len(tokenizer))
    image_encoder = CTViT(
        dim=512,
        codebook_size=8192,
        image_size=480,
        patch_size=20,
        temporal_patch_size=10,
        spatial_depth=4,
        temporal_depth=4,
        dim_head=32,
        heads=8,
    )
    model = CTCLIP(
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        dim_image=294912,
        dim_text=768,
        dim_latent=512,
        extra_latent_projection=False,
        use_mlm=False,
        downsample_image_embeds=False,
        use_all_token_embeds=False,
    )
    # The released checkpoint contains the legacy Hugging Face
    # ``position_ids`` buffer, while the pinned CXR-BERT implementation does
    # not register it in its state dict.  This is the same harmless mismatch
    # documented in the upstream CT-CLIP loading issue; all learned weights
    # remain loaded strictly.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state.pop("text_transformer.embeddings.position_ids", None)
    model.load_state_dict(state)
    return model.to(device).eval()


def _build_colipri(checkpoint: Path, device: torch.device):
    from accelerate import init_empty_weights, load_checkpoint_and_dispatch
    from colipri.checkpoint import load_model_config
    from hydra.utils import instantiate

    config = load_model_config()
    with init_empty_weights():
        model = instantiate(config)
    model = load_checkpoint_and_dispatch(model, str(checkpoint), device_map={"": str(device)})
    return model.eval()


def _load_jolia(model_id: str, revision: str, device: torch.device):
    import sys

    from huggingface_hub import hf_hub_download, snapshot_download
    from transformers import AutoModel

    local_snapshot = Path(model_id).is_dir()
    hub_repo = "raidium/Jolia" if local_snapshot else model_id
    snapshot = model_id if local_snapshot else snapshot_download(model_id, revision=revision)
    required_code = (
        "configuration_jolia.py",
        "modeling_jolia.py",
        "preprocessing_jolia.py",
        "jolia_atlas_encoders.py",
        "jolia_multimodal_msa.py",
    )
    # Do not hand Transformers the HF cache snapshot directly.  Its custom
    # code files are often symlinks into ``blobs/``; after an interrupted or
    # deduplicated download those links can still look present while pointing
    # at a missing blob (the error then misleadingly names the Python file).
    # Materialize the code/config files and keep large weights linked.
    source_dir = Path(snapshot)
    # A pre-materialized snapshot is safe to share across concurrent workers.
    # Re-running the copy loop from several workers races on unlink()/symlink()
    # and can make an otherwise complete Jolia checkout look corrupted.
    if source_dir.name.endswith("_materialized") and all(
        (source_dir / filename).is_file() for filename in required_code + ("config.json",)
    ):
        snapshot = str(source_dir)
        sys.path.insert(0, snapshot)
        from preprocessing_jolia import JoliaPreprocessor

        model = AutoModel.from_pretrained(
            snapshot, trust_remote_code=True, torch_dtype=torch.float32
        ).to(device).eval()
        return model, JoliaPreprocessor(), snapshot

    materialized = source_dir.parent / f"{source_dir.name}_materialized"
    materialized.mkdir(parents=True, exist_ok=True)
    materialized_names = set(required_code) | {"config.json"}
    for filename in materialized_names:
        source = source_dir / filename
        if not source.is_file():
            source = Path(
                hf_hub_download(
                    hub_repo,
                    filename,
                    revision=revision,
                    force_download=True,
                )
            )
        destination = materialized / filename
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        shutil.copy2(source, destination, follow_symlinks=True)
    for source in source_dir.iterdir():
        if (not source.is_file() and not source.is_symlink()) or source.name in materialized_names:
            continue
        destination = materialized / source.name
        if destination.exists() or destination.is_symlink():
            destination.unlink()
        try:
            resolved = source.resolve(strict=True)
        except FileNotFoundError:
            resolved = Path(
                hf_hub_download(
                    hub_repo,
                    source.name,
                    revision=revision,
                    force_download=True,
                )
            ).resolve(strict=True)
        os.symlink(resolved, destination)
    snapshot = str(materialized)
    sys.path.insert(0, snapshot)
    from preprocessing_jolia import JoliaPreprocessor

    model = AutoModel.from_pretrained(
        snapshot, trust_remote_code=True, torch_dtype=torch.float32
    ).to(device).eval()
    return model, JoliaPreprocessor(), snapshot


def _load_radfinder(model_id: str, revision: str, device: torch.device):
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    snapshot = model_id if Path(model_id).is_dir() else snapshot_download(model_id, revision=revision)
    model = AutoModel.from_pretrained(snapshot, trust_remote_code=True).to(device).eval()
    return model, snapshot


def _load_spectre(config_path: Path, device: torch.device):
    from radfinder.models.load_model import FeatMode, create_siglip
    from radfinder.utils.config import load_config_without_types

    config = load_config_without_types(config_path)
    model = create_siglip(config, image_feat_mode=FeatMode.FULL, text_feat_mode=FeatMode.NONE)
    # Keep the object returned by the external implementation explicitly;
    # older SPECTRE wrappers have occasionally returned ``None`` from a
    # mutating eval/to helper instead of returning ``self``.
    model = model.to(device)
    model.eval()
    return model, config


def _model_dtype(model) -> torch.dtype:
    for parameter in model.parameters():
        return parameter.dtype
    return torch.float32


def _ctclip_image_embedding(model, image: torch.Tensor) -> torch.Tensor:
    """Extract CT-CLIP's projected image latent without a text batch.

    The released CTCLIP class exposes only the multimodal ``forward`` method;
    its image-only path is the same visual-token mean and projection used by
    that method before the CLIP similarity calculation.
    """
    encoded = model.visual_transformer(image, return_encoded_tokens=True)
    encoded = encoded.mean(dim=1).reshape(encoded.shape[0], -1)
    return F.normalize(model.to_visual_latent(encoded), dim=-1)


def _prepare_one(args, item: dict, runtime: dict):
    name = args.model
    if name == "colipri":
        volume, _spacing, affine = _load_mla_with_affine(item["volume_path"])
        return _colipri_input(volume, affine)
    volume, spacing = _load_mla(item["volume_path"])
    if name == "ctclip":
        return _ctclip_input(volume, spacing)
    if name == "jolia":
        return runtime["preprocessor"](volume, resolution=spacing).unsqueeze(0)
    if name in {"radfinder", "spectre"}:
        return _windowed_input(volume, spacing, runtime["pixdim"], runtime["window"])
    raise AssertionError(name)


def _window_mask(grid: torch.Tensor, device: torch.device) -> torch.Tensor:
    grid = grid.to(device=device, dtype=torch.int64)
    max_grid = tuple(int(value) for value in grid.max(dim=0).values.tolist())
    mask = torch.zeros((len(grid), *max_grid), dtype=torch.bool, device=device)
    for index, shape in enumerate(grid.tolist()):
        mask[index, : shape[0], : shape[1], : shape[2]] = True
    return mask


def _encode_prepared_batch(args, prepared: list, runtime: dict) -> list[torch.Tensor]:
    """Encode a batch of CPU-preprocessed inputs, preserving manifest order."""
    model = runtime["model"]
    device = runtime["device"]
    name = args.model
    amp = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )
    with torch.inference_mode():
        with amp:
            if name in {"ctclip", "colipri", "jolia"}:
                x = torch.cat(prepared, dim=0).to(device=device, dtype=_model_dtype(model), non_blocking=True)
                if name == "ctclip":
                    embeddings = _ctclip_image_embedding(model, x)
                elif name == "colipri":
                    embeddings = model.encode_image(x, pool=True, project=True, normalize=True)
                else:
                    embeddings = model(x).pooler_output
                return [embedding.float().cpu() for embedding in embeddings]

            patches = torch.cat([item[0] for item in prepared], dim=0).to(
                device=device, dtype=_model_dtype(model), non_blocking=True
            )
            grid = torch.cat([item[1] for item in prepared], dim=0).to(device)
            if name == "radfinder":
                embeddings = model.encode_image_retrieval(patches, grid)
            else:
                output = model.forward_image_only(
                    {"image": patches, "image_grid_shape": grid, "window_mask": _window_mask(grid, device)}
                )
                embeddings = output.image_embeddings
            return [embedding.float().cpu() for embedding in embeddings]


def _encode_one(args, item: dict, runtime: dict) -> torch.Tensor:
    return _encode_prepared_batch(args, [_prepare_one(args, item, runtime)], runtime)[0]


def _encode_prepared_resilient(args, prepared: list, runtime: dict) -> list[torch.Tensor]:
    """Encode a batch, recursively halving it if the GPU cannot hold it."""
    try:
        return _encode_prepared_batch(args, prepared, runtime)
    except RuntimeError as exc:
        if runtime["device"].type != "cuda" or "out of memory" not in str(exc).lower():
            raise
        if len(prepared) == 1:
            raise
        next_size = max(1, len(prepared) // 2)
        print(
            f"batch_size={len(prepared)} OOM; retrying chunks of {next_size}",
            file=sys.stderr,
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
        outputs: list[torch.Tensor] = []
        for start in range(0, len(prepared), next_size):
            outputs.extend(_encode_prepared_resilient(args, prepared[start : start + next_size], runtime))
        return outputs


class FeatureCache:
    def __init__(self, out_dir: Path, n_rows: int, identity: dict):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.features_path = out_dir / "features.npy"
        self.valid_path = out_dir / "valid.npy"
        self.identity_path = out_dir / "identity.json"
        if self.identity_path.exists():
            existing = json.loads(self.identity_path.read_text())
            if existing.get("manifest_sha256") != identity.get("manifest_sha256") or existing.get("model") != identity.get("model"):
                raise RuntimeError(f"feature-cache identity mismatch: {existing} vs {identity}")
        else:
            self.identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        self.n_rows = n_rows
        self.features = None
        self.valid = None
        if self.features_path.exists() and self.valid_path.exists():
            self.features = np.load(self.features_path, mmap_mode="r+")
            self.valid = np.load(self.valid_path, mmap_mode="r+")
            if self.features.shape[0] != n_rows or self.valid.shape != (n_rows,):
                raise ValueError("existing feature cache has incompatible row count")

    def write(self, index: int, feature: torch.Tensor, *, flush: bool = True) -> None:
        vector = feature.detach().cpu().numpy().astype(np.float16, copy=False).reshape(-1)
        if self.features is None:
            self.features = np.lib.format.open_memmap(
                self.features_path, mode="w+", dtype=np.float16, shape=(self.n_rows, len(vector))
            )
            self.valid = np.lib.format.open_memmap(
                self.valid_path, mode="w+", dtype=np.bool_, shape=(self.n_rows,)
            )
            self.valid[:] = False
            identity = json.loads(self.identity_path.read_text())
            identity["embedding_dim"] = len(vector)
            self.identity_path.write_text(json.dumps(identity, indent=2) + "\n")
        if self.features.shape[1] != len(vector):
            raise ValueError(f"embedding dimension changed: {self.features.shape[1]} vs {len(vector)}")
        self.features[index] = vector
        self.valid[index] = True

        if flush:
            self.flush()

    def flush(self) -> None:
        if self.features is not None:
            self.features.flush()
        if self.valid is not None:
            self.valid.flush()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("ctclip", "colipri", "spectre", "radfinder", "jolia"), required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--mlarray-root", type=Path,
                        help="CT-RATE MLArray root; fills volume_path for canonical manifests")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path, help="rendered RadFinder/SPECTRE model config")
    parser.add_argument("--hf-model", default=None)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4, help="CPU preprocessing workers")
    parser.add_argument("--prefetch", type=int, default=8, help="Prepared volumes kept ahead of the GPU")
    parser.add_argument("--skip-errors", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, _stop)
    signal.signal(signal.SIGTERM, _stop)

    manifest, items = _load_manifest(args.manifest)
    if args.mlarray_root is not None:
        # The immutable paper manifests intentionally contain identifiers but
        # no machine-specific paths.  Resolve them only at runtime, keeping
        # the manifest hash and row ordering unchanged.
        imgs_dir = args.mlarray_root / "imgs"
        items = [
            {
                **item,
                "volume_path": str(imgs_dir / item.get("filename", f"ctrate__{item['volume_id']}.mla")),
            }
            for item in items
        ]
    if args.max_samples is not None:
        items = items[: args.max_samples]
    device = torch.device(args.device)
    if device.type == "cuda":
        # CPU resampling runs in the prefetch pool.  Without a cap, every
        # worker creates a large intra-op thread team and starves the GPU.
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        try:
            import SimpleITK as sitk

            sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        except ModuleNotFoundError:
            pass
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    hf_model = args.hf_model or {
        "radfinder": "lmb-freiburg/radfinder",
        "jolia": "raidium/Jolia",
    }.get(args.model)
    if args.model in {"ctclip", "colipri"}:
        if args.checkpoint is None:
            parser.error(f"--checkpoint is required for {args.model}")
        model = (
            _build_ctclip(args.checkpoint, device)
            if args.model == "ctclip"
            else _build_colipri(args.checkpoint, device)
        )
        runtime = {"model": model, "device": device}
    elif args.model == "jolia":
        model, preprocessor, snapshot = _load_jolia(hf_model, args.revision, device)
        runtime = {"model": model, "preprocessor": preprocessor, "device": device, "snapshot": snapshot}
    elif args.model == "radfinder":
        model, snapshot = _load_radfinder(hf_model, args.revision, device)
        runtime = {
            "model": model,
            "device": device,
            "snapshot": snapshot,
            "pixdim": tuple(float(v) for v in model.config.image_preprocessing.get("pixdim", (0.75, 0.75, 3.0))),
            "window": tuple(int(v) for v in model.config.image_preprocessing.get("sliding_window_size", (128, 128, 32))),
        }
    else:
        if args.config is None:
            parser.error("--config is required for spectre")
        model, config = _load_spectre(args.config, device)
        runtime = {
            "model": model,
            "device": device,
            "pixdim": tuple(float(v) for v in config["backbone_kwargs"]["pixdim"]),
            "window": tuple(int(v) for v in config["backbone_kwargs"]["sliding_window_size"]),
        }

    default_batch_sizes = {
        # CT-CLIP is the memory-heavy path; its image encoder is still fed a
        # batch of two when possible and automatically falls back on OOM.
        "ctclip": 2,
        "colipri": 4,
        "radfinder": 2,
        "spectre": 2,
        "jolia": 8,
    }
    batch_size = max(1, args.batch_size or default_batch_sizes[args.model])
    workers = max(1, args.workers)
    prefetch = max(batch_size, args.prefetch)

    identity = {
        "model": args.model,
        "manifest_sha256": manifest["manifest_sha256"],
        "revision": args.revision,
        "hf_model": hf_model,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "config": str(args.config) if args.config else None,
        "preprocessing": "released_model_pipeline_v1",
    }
    cache = FeatureCache(args.out, len(items), identity)
    already = int(cache.valid[:].sum()) if cache.valid is not None else 0
    print(
        f"{args.model}: {len(items)} rows, {already} cached, device={device}, "
        f"batch_size={batch_size}, workers={workers}, prefetch={prefetch}",
        flush=True,
    )
    active = [
        (index, item)
        for index, item in enumerate(items)
        if cache.valid is None or not bool(cache.valid[index])
    ]
    monitor = _GpuMonitor(
        device,
        interval_s=float(os.environ.get("GPU_UTIL_INTERVAL", "1")),
    )
    monitor.start()
    pending: deque[tuple[int, dict, object]] = deque()
    next_active = 0

    def refill(executor: ThreadPoolExecutor) -> None:
        nonlocal next_active
        while next_active < len(active) and len(pending) < prefetch:
            index, item = active[next_active]
            pending.append((index, item, executor.submit(_prepare_one, args, item, runtime)))
            next_active += 1

    try:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="preprocess") as executor:
            refill(executor)
            progress = tqdm(total=len(active), desc=f"{args.model} embeddings")
            while pending:
                group: list[tuple[int, dict, object]] = []
                while pending and len(group) < batch_size:
                    group.append(pending.popleft())
                    refill(executor)

                prepared_rows: list[tuple[int, dict, object]] = []
                for index, item, future in group:
                    try:
                        prepared_rows.append((index, item, future.result()))
                    except Exception:
                        if not args.skip_errors:
                            raise
                        print(f"SKIP index={index} file={item['filename']}", file=sys.stderr, flush=True)
                        progress.update(1)

                if prepared_rows:
                    outputs = _encode_prepared_resilient(
                        args, [row[2] for row in prepared_rows], runtime
                    )
                    for (index, item, _), output in zip(prepared_rows, outputs):
                        cache.write(index, output, flush=False)
                        progress.update(1)
                    cache.flush()
                if STOP_REQUESTED:
                    raise SystemExit(75)
            progress.close()
    finally:
        monitor.finish()
    valid = int(cache.valid[:].sum()) if cache.valid is not None else 0
    print(f"wrote {valid}/{len(items)} valid rows to {args.out}", flush=True)


if __name__ == "__main__":
    main()
