#!/usr/bin/env python3
"""Convert raw Hugging Face CT-RATE NIfTI volumes and CSVs into canonical 1-mm MLArrays.

Reads ``<raw_root>/dataset`` (produced by ``scripts/data/download_ct_rate.py``)
and writes blosc2-compressed MLArray volumes to ``<out>/imgs/ctrate__<id>.mla``
(and, when TotalSegmentator masks exist under ``dataset/ts_seg/ts_total/``,
aligned masks to ``<out>/segs/ctrate__<id>_seg.mla``).

Each volume is reoriented to canonical RAS (``nibabel.as_closest_canonical``),
linearly resampled to 1-mm isotropic spacing, and saved with its paired English
radiology report (``findings``, ``impression``, ``report_text``) and 18-finding
multi-abnormality labels embedded in MLArray metadata. Existing outputs are
skipped so interrupted runs resume cleanly.

Usage:
    python scripts/data/prepare_ct_rate_mlarray.py \
        --raw-root data/ct_rate_raw/dataset \
        --out data/ct_rate_mlarray \
        --workers 16
"""

from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from mlarray import Meta, MLArray
from nibabel.funcs import as_closest_canonical
from nibabel.processing import resample_from_to, resample_to_output
from tqdm import tqdm


@dataclass(frozen=True)
class VolumeRecord:
    sample_id: str
    image_path: str
    segmentation_path: str | None
    classification: dict[str, int]
    report_text: str
    findings: str | None
    impression: str | None
    source_metadata: dict[str, Any]


def _strip_nii_suffix(name: str) -> str:
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return name


def _sanitize_id(value: str) -> str:
    value = value.strip().replace(" ", "_").replace("/", "_").replace("\\", "_")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _iter_nii_files(folder: Path):
    for root, _, files in os.walk(folder):
        root_path = Path(root)
        for name in sorted(files):
            if name.endswith(".nii.gz") or name.endswith(".nii"):
                yield root_path / name


def _affine_components(
    affine: np.ndarray,
) -> tuple[list[float], list[float], list[list[float]]]:
    mat = np.asarray(affine, dtype=np.float64)
    linear = mat[:3, :3]
    spacing = np.linalg.norm(linear, axis=0)
    spacing = np.where(spacing == 0, 1.0, spacing)
    direction = linear / spacing
    return spacing.tolist(), mat[:3, 3].tolist(), direction.tolist()


def _seg_lookup_keys(name: str) -> list[str]:
    base = _strip_nii_suffix(name).strip().lower()
    if not base:
        return []
    keys = [base]
    if base.endswith("_0000"):
        keys.append(base[:-5])
    for suffix in ("_seg", "-seg", "_mask", "-mask", "_label", "-label", "_labels", "-labels", "_ts", "-ts", "_totalseg", "-totalseg"):
        if base.endswith(suffix) and len(base) > len(suffix):
            keys.append(base[: -len(suffix)])
    return list(dict.fromkeys(k for k in keys if k))


def collect_records(raw_root: Path, splits: list[str], max_samples: int | None) -> list[VolumeRecord]:
    split_specs = {
        "train": (
            "train_fixed",
            "train_reports.csv",
            "train_predicted_labels.csv",
            "train_metadata.csv",
        ),
        "valid": (
            "valid_fixed",
            "validation_reports.csv",
            "valid_predicted_labels.csv",
            "validation_metadata.csv",
        ),
    }
    records: list[VolumeRecord] = []
    seg_matches = 0

    for split in splits:
        split_folder, report_name, labels_name, meta_name = split_specs[split]
        data_folder = raw_root / split_folder
        if not data_folder.exists():
            print(f"[warn] skipping {split}; folder not found: {data_folder}")
            continue

        reports_csv = raw_root / "radiology_text_reports" / report_name
        labels_csv = raw_root / "multi_abnormality_labels" / labels_name
        meta_csv = raw_root / "metadata" / meta_name
        seg_root = raw_root / "ts_seg" / "ts_total" / split_folder

        report_map: dict[str, tuple[str, str]] = {}
        if reports_csv.exists():
            for _, row in pd.read_csv(reports_csv).iterrows():
                vol = str(row["VolumeName"])
                f_txt = str(row.get("Findings_EN", "")) if pd.notna(row.get("Findings_EN", "")) else ""
                i_txt = str(row.get("Impressions_EN", "")) if pd.notna(row.get("Impressions_EN", "")) else ""
                report_map[vol] = (f_txt, i_txt)

        label_cols: list[str] = []
        label_map: dict[str, dict[str, int]] = {}
        if labels_csv.exists():
            ldf = pd.read_csv(labels_csv)
            label_cols = [c for c in ldf.columns if c != "VolumeName"]
            for _, row in ldf.iterrows():
                label_map[str(row["VolumeName"])] = {
                    col: int(row[col]) if pd.notna(row[col]) else 0 for col in label_cols
                }

        meta_map: dict[str, dict[str, Any]] = {}
        if meta_csv.exists():
            for _, row in pd.read_csv(meta_csv).iterrows():
                meta_map[str(row["VolumeName"])] = _jsonable(row.to_dict())

        seg_files: dict[str, str] = {}
        if seg_root.exists():
            for seg_file in _iter_nii_files(seg_root):
                for key in _seg_lookup_keys(seg_file.name) + _seg_lookup_keys(seg_file.parent.name):
                    seg_files.setdefault(key, str(seg_file))

        for image_file in _iter_nii_files(data_folder):
            volume_name = image_file.name
            volume_id = _strip_nii_suffix(volume_name)
            seg_path = None
            for cand in (volume_name, volume_id):
                for key in _seg_lookup_keys(cand):
                    if key in seg_files:
                        seg_path = seg_files[key]
                        break
                if seg_path:
                    break
            if seg_path:
                seg_matches += 1

            findings, impression = report_map.get(volume_name, ("", ""))
            report_text = " ".join(x for x in (impression, findings) if x).strip()
            records.append(
                VolumeRecord(
                    sample_id=volume_id,
                    image_path=str(image_file),
                    segmentation_path=seg_path,
                    classification=label_map.get(volume_name, {c: 0 for c in label_cols}),
                    report_text=report_text,
                    findings=findings or None,
                    impression=impression or None,
                    source_metadata=meta_map.get(volume_name, {}),
                )
            )
            if max_samples is not None and len(records) >= max_samples:
                break

    print(f"Collected {len(records)} CT-RATE volumes ({seg_matches} with TotalSegmentator masks).")
    return records


def _save_atomic(mla: MLArray, output_path: Path) -> None:
    tmp = output_path.with_name(f".{output_path.stem}.{os.getpid()}.tmp.mla")
    try:
        mla.save(str(tmp))
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _convert_one(
    record: VolumeRecord,
    imgs_dir: str,
    segs_dir: str,
    spacing_mm: tuple[float, float, float],
    overwrite: bool,
) -> tuple[str, str]:
    base = _sanitize_id(f"ctrate__{record.sample_id}")
    img_out = Path(imgs_dir) / f"{base}.mla"
    seg_out = Path(segs_dir) / f"{base}_seg.mla"

    need_img = overwrite or not img_out.is_file()
    need_seg = record.segmentation_path is not None and (overwrite or not seg_out.is_file())
    if not need_img and not need_seg:
        return record.sample_id, "skipped"

    try:
        nii = nib.load(record.image_path)
        canonical = as_closest_canonical(nii)
        resampled = resample_to_output(canonical, voxel_sizes=spacing_mm, order=1)
        affine = resampled.affine if resampled.affine is not None else np.eye(4, dtype=np.float64)
        spacing, origin, direction = _affine_components(affine)

        meta_dict = {
            "dataset_name": "ctrate",
            "sample_id": record.sample_id,
            "classification": record.classification,
            "report_text": record.report_text,
            "findings": record.findings,
            "impression": record.impression,
            "source_metadata": record.source_metadata,
            "conversion": {
                "orientation": "as_closest_canonical",
                "target_spacing_mm": list(spacing_mm),
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            },
        }

        if need_img:
            arr = np.asarray(resampled.get_fdata(dtype=np.float32), dtype=np.float32)
            mla = MLArray(
                np.ascontiguousarray(arr),
                spacing=spacing,
                origin=origin,
                direction=direction,
                meta=Meta(source=_jsonable(meta_dict), is_seg=False),
            )
            _save_atomic(mla, img_out)

        if need_seg and record.segmentation_path is not None:
            seg_can = as_closest_canonical(nib.load(record.segmentation_path))
            seg_res = resample_from_to(seg_can, resampled, order=0)
            seg_arr = np.rint(np.asarray(seg_res.get_fdata(), dtype=np.float32)).astype(np.int32)
            seg_meta = dict(meta_dict, is_segmentation=True)
            seg_mla = MLArray(
                np.ascontiguousarray(seg_arr),
                spacing=spacing,
                origin=origin,
                direction=direction,
                meta=Meta(source=_jsonable(seg_meta), is_seg=True),
            )
            _save_atomic(seg_mla, seg_out)

        return record.sample_id, "ok"
    except Exception as exc:  # noqa: BLE001
        return record.sample_id, f"error: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Path to raw CT-RATE dataset directory (containing train_fixed/, valid_fixed/, metadata/, etc.).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output MLArray root (creates <out>/imgs and <out>/segs).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "valid"),
        default=["train", "valid"],
    )
    parser.add_argument(
        "--target-spacing",
        nargs=3,
        type=float,
        default=(1.0, 1.0, 1.0),
        help="Canonical isotropic spacing in mm (default: 1.0 1.0 1.0).",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    imgs_dir = args.out / "imgs"
    segs_dir = args.out / "segs"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    segs_dir.mkdir(parents=True, exist_ok=True)

    records = collect_records(args.raw_root, args.splits, args.max_samples)
    spacing_mm = tuple(float(v) for v in args.target_spacing)

    ok = skipped = errors = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(_convert_one, rec, str(imgs_dir), str(segs_dir), spacing_mm, args.overwrite)
            for rec in records
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="CT-RATE -> MLArray"):
            sample_id, status = fut.result()
            if status == "ok":
                ok += 1
            elif status == "skipped":
                skipped += 1
            else:
                errors += 1
                print(f"  [error] {sample_id}: {status}", flush=True)

    print(f"Done: converted={ok}, skipped={skipped}, errors={errors} -> {args.out}")


if __name__ == "__main__":
    main()
