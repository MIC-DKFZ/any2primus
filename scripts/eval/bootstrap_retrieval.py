#!/usr/bin/env python3
"""Patient-level paired bootstrap confidence intervals for retrieval embeddings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_bundle(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    required = {"patient_ids", "i2t_ranks", "t2i_ranks", "t2i_patient_ids"}
    missing = required - set(data.files)
    if missing:
        raise ValueError(f"{path}: missing {sorted(missing)}")
    return {key: data[key] for key in data.files}


def metrics(bundle: dict, i2t_indices=None, t2i_indices=None) -> dict[str, float]:
    i2t = bundle["i2t_ranks"] if i2t_indices is None else bundle["i2t_ranks"][i2t_indices]
    t2i = bundle["t2i_ranks"] if t2i_indices is None else bundle["t2i_ranks"][t2i_indices]
    result = {}
    for k in (1, 5, 10):
        result[f"i2t/R@{k}"] = float(np.mean(i2t < k) * 100)
        result[f"t2i/R@{k}"] = float(np.mean(t2i < k) * 100)
    result["mean_R@1"] = 0.5 * (result["i2t/R@1"] + result["t2i/R@1"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    first = load_bundle(args.first)
    second = load_bundle(args.second) if args.second else None
    if second is not None:
        if not np.array_equal(first["patient_ids"], second["patient_ids"]):
            raise ValueError("paired bootstrap requires identical patient order")
        if not np.array_equal(first["t2i_patient_ids"], second["t2i_patient_ids"]):
            raise ValueError("paired bootstrap requires identical text-query order")
        if (
            "volume_ids" in first
            and "volume_ids" in second
            and not np.array_equal(first["volume_ids"], second["volume_ids"])
        ):
            raise ValueError("paired bootstrap requires identical volume order")

    patient_ids = np.asarray(first["patient_ids"]).astype(str)
    text_patient_ids = np.asarray(first["t2i_patient_ids"]).astype(str)
    patients = np.unique(np.concatenate([patient_ids, text_patient_ids]))
    image_rows = {patient: np.flatnonzero(patient_ids == patient) for patient in patients}
    text_rows = {patient: np.flatnonzero(text_patient_ids == patient) for patient in patients}
    rng = np.random.default_rng(args.seed)
    keys = ("i2t/R@1", "i2t/R@5", "i2t/R@10", "t2i/R@1", "t2i/R@5", "t2i/R@10", "mean_R@1")
    first_samples = {key: [] for key in keys}
    delta_samples = {key: [] for key in keys}

    point_first = metrics(first)
    point_second = metrics(second) if second else None
    for _ in range(args.replicates):
        sampled_patients = rng.choice(patients, size=len(patients), replace=True)
        image_indices = np.concatenate([image_rows[patient] for patient in sampled_patients])
        text_indices = np.concatenate([text_rows[patient] for patient in sampled_patients])
        m_first = metrics(first, image_indices, text_indices)
        for key in keys:
            first_samples[key].append(m_first[key])
        if second is not None:
            m_second = metrics(second, image_indices, text_indices)
            for key in keys:
                delta_samples[key].append(m_first[key] - m_second[key])

    def interval(values: list[float]) -> dict[str, float]:
        low, high = np.percentile(values, [2.5, 97.5])
        return {"mean": float(np.mean(values)), "ci95_low": float(low), "ci95_high": float(high)}

    result = {
        "first": str(args.first),
        "second": str(args.second) if args.second else None,
        "replicates": args.replicates,
        "seed": args.seed,
        "n_patients": len(patients),
        "n_image_queries": len(patient_ids),
        "n_text_queries": len(text_patient_ids),
        "bootstrap_unit": "patient-clustered queries; the candidate pool and per-query ranks are fixed",
        "point_first": point_first,
        "point_second": point_second,
        "first_intervals": {key: interval(values) for key, values in first_samples.items()},
    }
    if second is not None:
        result["paired_first_minus_second"] = {
            key: interval(values) for key, values in delta_samples.items()
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
