#!/usr/bin/env python3
"""Build immutable, checksummed CT-RATE retrieval protocol manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from any2primus.data.mlarray_ct_rate_report import (
    MLArrayCTRateReportDataset,
    _extract_text,
    _read_source_data_fast,
)
from any2primus.data.splits import ctrate_patient_id, resolve_ctrate_val_patients


def normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def sha256_json(payload: object) -> str:
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_json(path: Path, payload: object) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def volume_stem(name: str) -> str:
    name = Path(name).name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".mla"):
        return name[:-4].removeprefix("ctrate__")
    return Path(name).stem.removeprefix("ctrate__")


def study_id(name: str) -> str:
    stem = volume_stem(name)
    match = re.match(r"^(train|valid)_(\d+)_([A-Za-z0-9]+)_\d+$", stem)
    if not match:
        raise ValueError(f"cannot parse CT-RATE study from {name!r}")
    return f"{match.group(1)}_{match.group(2)}_{match.group(3)}"


def report_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def internal_manifest(args: argparse.Namespace) -> dict:
    ds = MLArrayCTRateReportDataset(
        mlarray_root=args.mlarray_root,
        split="val",
        num_slices=8,
        img_size=32,
        augment=False,
        hu_preset="lung",
        max_samples=args.internal_max_samples,
        text_field="findings_impression",
        scan_texts=True,
        dedup_text=True,
        cache_dir=args.file_list_cache_dir,
    )
    items = []
    for filename in ds.files:
        data = _read_source_data_fast(ds.imgs_dir / filename)
        text = _extract_text(data, "findings_impression")
        items.append(
            {
                "volume_id": volume_stem(filename),
                "filename": filename,
                "patient_id": ctrate_patient_id(filename),
                "study_id": study_id(filename),
                "report": text,
                "report_sha256": hashlib.sha256(normalize_text(text).encode()).hexdigest(),
            }
        )
    return {
        "protocol": "anymc3d_internal_val_dedup_findings_impression",
        "description": "patient-held-out subset of upstream train; deduplicated combined findings+impression",
        "items": items,
    }


def official_manifests(args: argparse.Namespace) -> list[dict]:
    rows = report_rows(args.official_reports_csv)
    no_chest = {
        volume_stem(line.strip())
        for line in args.no_chest_valid.read_text().splitlines()
        if line.strip()
    }
    metadata_rows = report_rows(args.official_metadata_csv)
    metadata = {volume_stem(row["VolumeName"]): row for row in metadata_rows}
    available_mla = {
        volume_stem(path.name): path.name
        for path in (args.mlarray_root / "imgs").glob("ctrate__valid_*.mla")
    }

    raw_items = []
    for row in rows:
        vid = volume_stem(row["VolumeName"])
        # Preserve the released CSV fields verbatim.  The COLIPRI protocol
        # deduplicates the raw ``Findings_EN`` field; stripping whitespace
        # here would collapse two distinct fields and turn its 1,493 pairs
        # into 1,491.
        findings = str(row.get("Findings_EN", "") or "")
        impression = str(row.get("Impressions_EN", "") or "")
        text = (findings + " " + impression).strip()
        raw_items.append(
            {
                "volume_id": vid,
                "filename": available_mla.get(vid),
                "nifti_name": row["VolumeName"],
                "patient_id": "_".join(vid.split("_")[:2]),
                "study_id": study_id(vid),
                "findings": findings,
                "impression": impression,
                "report": text,
                "report_sha256": hashlib.sha256(normalize_text(text).encode()).hexdigest(),
                "is_non_chest": vid in no_chest,
                "metadata": {
                    "Rows": metadata.get(vid, {}).get("Rows"),
                    "Columns": metadata.get(vid, {}).get("Columns"),
                    "XYSpacing": metadata.get(vid, {}).get("XYSpacing"),
                    "ZSpacing": metadata.get(vid, {}).get("ZSpacing"),
                    "NumberofSlices": metadata.get(vid, {}).get("NumberofSlices"),
                    "Manufacturer": metadata.get(vid, {}).get("Manufacturer"),
                    "ManufacturerModelName": metadata.get(vid, {}).get(
                        "ManufacturerModelName"
                    ),
                },
            }
        )

    full = {
        "protocol": "ctrate_official_valid_all_reconstructions",
        "description": "all 3039 upstream validation reconstructions; duplicate reports retained",
        "items": raw_items,
    }

    # COLIPRI's released clarification removes *studies* that contain a
    # non-chest reconstruction, then deduplicates the raw ``Findings_EN``
    # field.  It is important not to remove only the flagged reconstruction:
    # that would silently retain another reconstruction from the same
    # non-chest study.  Likewise, do not normalize before de-duplicating; the
    # authors specify equality of the CSV field itself, which produces their
    # published 1,493-pair protocol on the released CT-RATE files.
    no_chest_studies = {
        study_id(item["volume_id"])
        for item in raw_items
        if item["is_non_chest"]
    }
    by_study: dict[str, list[dict]] = defaultdict(list)
    for item in raw_items:
        if item["study_id"] not in no_chest_studies:
            by_study[item["study_id"]].append(item)

    def column_key(item: dict) -> tuple[int, str]:
        raw = item["metadata"].get("Columns")
        try:
            columns = int(float(raw))
        except (TypeError, ValueError):
            columns = 10**9
        return columns, item["volume_id"]

    one_per_study = [min(items, key=column_key) for _, items in sorted(by_study.items())]
    colipri_items, seen = [], set()
    for item in one_per_study:
        key = item["findings"]
        if not key or key in seen:
            continue
        seen.add(key)
        colipri_items.append(item)
    colipri = {
        "protocol": "colipri_no_chest_smallest_columns_dedup_findings_en",
        "description": "COLIPRI author clarification: remove non-chest studies and exactly deduplicate Findings_EN; expected 1493 report-volume pairs",
        "items": colipri_items,
    }
    return [full, colipri]


def validate_manifest(manifest: dict, train_patients: set[str]) -> dict:
    items = manifest["items"]
    volume_ids = [item["volume_id"] for item in items]
    reports = [normalize_text(item.get("report", "")) for item in items]
    patients = [item["patient_id"] for item in items]
    return {
        "n_items": len(items),
        "n_unique_volumes": len(set(volume_ids)),
        "n_unique_reports": len(set(reports)),
        "n_unique_patients": len(set(patients)),
        "duplicate_volume_ids": sum(count - 1 for count in Counter(volume_ids).values()),
        "duplicate_reports": sum(count - 1 for count in Counter(reports).values()),
        "empty_reports": sum(not report for report in reports),
        "missing_mlarray_files": sum(not item.get("filename") for item in items),
        "patient_overlap_with_internal_train": len(set(patients) & train_patients),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mlarray-root", type=Path, required=True)
    parser.add_argument("--official-reports-csv", type=Path, required=True)
    parser.add_argument("--official-metadata-csv", type=Path, required=True)
    parser.add_argument("--no-chest-valid", type=Path, required=True)
    parser.add_argument("--file-list-cache-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--internal-max-samples", type=int, default=4000)
    args = parser.parse_args()

    for required in (
        args.mlarray_root / "imgs",
        args.official_reports_csv,
        args.official_metadata_csv,
        args.no_chest_valid,
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.file_list_cache_dir.mkdir(parents=True, exist_ok=True)

    upstream_train_files = [
        path.name
        for path in (args.mlarray_root / "imgs").glob("ctrate__train_*.mla")
        if "_seg" not in path.name
    ]
    # The project's internal validation set is carved out of upstream
    # ``train`` at the patient level.  Auditing against *all* upstream train
    # patients would therefore report every internal validation patient as a
    # leak.  Reconstruct the actual model-training set with the same canonical
    # splitter used by every CT-RATE dataset class.
    heldout = resolve_ctrate_val_patients(str(args.mlarray_root / "imgs"))
    train_patients = {
        ctrate_patient_id(name)
        for name in upstream_train_files
        if ctrate_patient_id(name) not in heldout
    }
    manifests = [internal_manifest(args), *official_manifests(args)]
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": {
            "official_reports_csv": file_sha256(args.official_reports_csv),
            "official_metadata_csv": file_sha256(args.official_metadata_csv),
            "no_chest_valid": file_sha256(args.no_chest_valid),
        },
        "protocols": {},
    }
    for manifest in manifests:
        manifest["created_utc"] = summary["created_utc"]
        manifest["manifest_sha256"] = sha256_json(manifest["items"])
        checks = validate_manifest(manifest, train_patients)
        manifest["checks"] = checks
        path = args.out_dir / f"{manifest['protocol']}.json"
        atomic_write_json(path, manifest)
        summary["protocols"][manifest["protocol"]] = {
            "path": str(path),
            "sha256": manifest["manifest_sha256"],
            **checks,
        }
        print(f"{manifest['protocol']}: {checks} sha256={manifest['manifest_sha256']}")

    expected = {
        "ctrate_official_valid_all_reconstructions": 3039,
        "colipri_no_chest_smallest_columns_dedup_findings_en": 1493,
    }
    for protocol, count in expected.items():
        actual = summary["protocols"][protocol]["n_items"]
        if actual != count:
            raise RuntimeError(f"{protocol}: expected {count} rows, got {actual}")
    atomic_write_json(args.out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
