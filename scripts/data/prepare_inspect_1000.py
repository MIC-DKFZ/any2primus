#!/usr/bin/env python3
"""Create the fixed 1,000-study INSPECT retrieval pool as canonical 1-mm MLArrays.

Conversion uses canonical RAS orientation (``nib.as_closest_canonical``) and
1-mm isotropic linear resampling; each evaluated model then applies its own
native input preprocessor.

The selection is rows 0--999 of ``study_mapping_20250611.tsv`` in file order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from mlarray import MLArray, Meta
from nibabel.funcs import as_closest_canonical
from nibabel.processing import resample_to_output


@dataclass(frozen=True)
class Item:
    source_index: int
    impression_id: int
    patient_id: str
    image_id: str
    report: str
    source_nifti: str

    @property
    def filename(self) -> str:
        return f"inspect__{self.image_id}.mla"

    def manifest_row(self) -> dict[str, Any]:
        return {
            "index": self.source_index,
            "impression_id": self.impression_id,
            "patient_id": self.patient_id,
            "volume_id": self.image_id,
            "filename": self.filename,
            "report": self.report,
            "source_nifti": self.source_nifti,
        }


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _affine_components(affine: np.ndarray) -> tuple[list[float], list[float], list[list[float]]]:
    matrix = np.asarray(affine, dtype=np.float64)
    linear = matrix[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    spacing = np.where(spacing == 0, 1.0, spacing)
    direction = linear / spacing
    return spacing.tolist(), matrix[:3, 3].tolist(), direction.tolist()


def build_items(source: Path, max_samples: int) -> list[Item]:
    mapping = pd.read_csv(source / "study_mapping_20250611.tsv", sep="\t")
    impressions = pd.read_csv(source / "impressions_20250611.tsv", sep="\t")
    report_by_id = impressions.set_index("impression_id")["impressions"].to_dict()
    required = {"impression_id", "person_id", "image_id"}
    missing = required - set(mapping.columns)
    if missing:
        raise ValueError(f"study mapping is missing columns: {sorted(missing)}")

    selected: list[Item] = []
    # The dataset currently has an image for each of its first 1,000 mapping
    # rows.  Keep the explicit existence check so a source revision cannot
    # silently substitute later rows while claiming the same protocol.
    for source_index, row in mapping.iloc[:max_samples].iterrows():
        image_id = str(row["image_id"]).strip()
        source_nifti = source / "CTPA" / f"{image_id}.nii.gz"
        if not source_nifti.is_file():
            raise FileNotFoundError(
                f"INSPECT source row {source_index} ({image_id}) has no CTPA NIfTI: {source_nifti}"
            )
        report = str(report_by_id.get(row["impression_id"], "") or "").strip()
        if not report:
            raise ValueError(f"INSPECT source row {source_index} ({image_id}) has an empty impression")
        selected.append(
            Item(
                source_index=int(source_index),
                impression_id=int(row["impression_id"]),
                patient_id=str(row["person_id"]),
                image_id=image_id,
                report=report,
                source_nifti=str(source_nifti),
            )
        )
    if len(selected) != max_samples:
        raise RuntimeError(f"expected {max_samples} selected studies, got {len(selected)}")
    return selected


def _convert_one(item: Item, imgs_dir: str, spacing_mm: tuple[float, float, float]) -> tuple[str, bool, tuple[int, int, int]]:
    output = Path(imgs_dir) / item.filename
    if output.is_file():
        # A completed MLArray is published atomically, therefore presence is a
        # safe resume marker.  Do not open every existing output over NFS.
        return item.image_id, False, ()

    nii = nib.load(item.source_nifti)
    canonical = as_closest_canonical(nii)
    resampled = resample_to_output(canonical, voxel_sizes=spacing_mm, order=1)
    array = np.asarray(resampled.get_fdata(dtype=np.float32), dtype=np.float32)
    if array.ndim != 3 or not np.isfinite(array).all():
        raise ValueError(f"{item.image_id}: invalid resampled CT array {array.shape}")
    spacing, origin, direction = _affine_components(resampled.affine)
    source_meta = {
        "dataset_name": "inspect",
        "sample_id": item.image_id,
        "classification": {},
        "report_text": item.report,
        "findings": "",
        "impression": item.report,
        "source_image_path": item.source_nifti,
        "source": "INSPECT full / CTPA",
        "conversion": {
            "orientation": "as_closest_canonical",
            "target_spacing_mm": list(spacing_mm),
            "interpolation_order": 1,
            "script": "scripts/prepare_inspect_retrieval_1000.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    mla = MLArray(
        np.ascontiguousarray(array),
        spacing=spacing,
        origin=origin,
        direction=direction,
        meta=Meta(source={"data": _jsonable(source_meta)}, is_seg=False),
    )
    temporary = output.with_name(f".{output.stem}.{os.getpid()}.tmp.mla")
    try:
        mla.save(str(temporary))
        os.replace(temporary, output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return item.image_id, True, tuple(int(value) for value in array.shape)


def _manifest_payload(items: list[Item], source: Path, spacing_mm: tuple[float, float, float]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "protocol": "inspect_ctpa_first_1000_v1",
        "dataset": "INSPECT: A multimodal dataset for pulmonary embolism diagnosis and prognosis",
        "source_root": str(source),
        "selection": {
            "mapping": "study_mapping_20250611.tsv",
            "order": "source row order",
            "rows": [0, len(items) - 1],
            "count": len(items),
            "report_field": "impressions_20250611.tsv:impressions",
        },
        "mlarray_conversion": {
            "reference": "CT-CLIP/data_preprocess/preprocess_to_mlarray.py",
            "orientation": "nib.as_closest_canonical",
            "target_spacing_mm": list(spacing_mm),
            "interpolation": "linear (nibabel order=1)",
            "stored_values": "float32 HU after NIfTI scaling",
        },
        "items": [item.manifest_row() for item in items],
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Path to INSPECT full/ directory")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--target-spacing", nargs=3, type=float, default=(1.0, 1.0, 1.0))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.max_samples != 1000:
        raise ValueError("this protocol is intentionally fixed to exactly --max-samples 1000")
    if args.workers < 1:
        raise ValueError("--workers must be at least one")

    source = args.source.resolve()
    imgs_dir = args.output_root / "imgs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    items = build_items(source, args.max_samples)
    spacing_mm = tuple(float(value) for value in args.target_spacing)
    manifest = _manifest_payload(items, source, spacing_mm)

    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"INSPECT protocol: {len(items)} studies, source rows 0--{len(items) - 1}, "
        f"target spacing={spacing_mm}; manifest={args.output_root / 'manifest.json'}",
        flush=True,
    )
    completed = 0
    written = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(_convert_one, item, str(imgs_dir), spacing_mm) for item in items]
        for future in as_completed(futures):
            image_id, created, shape = future.result()
            completed += 1
            written += int(created)
            if completed % 20 == 0 or completed == len(items):
                suffix = f", latest={image_id} shape={shape}" if created else f", latest={image_id} (cached)"
                print(f"converted {completed}/{len(items)} ({written} newly written){suffix}", flush=True)
    summary = {
        "manifest_sha256": manifest["manifest_sha256"],
        "n": len(items),
        "newly_written": written,
        "output_root": str(args.output_root),
    }
    (args.output_root / "conversion_complete.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
