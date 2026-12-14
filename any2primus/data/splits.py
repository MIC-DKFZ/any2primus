"""Deterministic, patient-grouped CT-RATE train/val/test split assignment.

CT-RATE ships with an official two-way train/valid partition. We treat the
official ``valid`` split as the held-out ``test`` pool and carve an internal
``val`` selection set out of the official ``train`` split by grouping on
patient ID so no patient straddles two splits. ``val`` is sized to match the
number of distinct patients in the official ``valid`` split.
"""

from __future__ import annotations

import os
from functools import lru_cache


def group_holdout(ids: list[str], n_holdout: int, position: str = "end") -> frozenset[str]:
    """Deterministically hold out ``n_holdout`` distinct sorted IDs."""
    unique = sorted(set(ids))
    if n_holdout >= len(unique):
        return frozenset(unique)
    if position == "end":
        chosen = unique[-n_holdout:] if n_holdout > 0 else []
    elif position == "start":
        chosen = unique[:n_holdout]
    else:
        raise ValueError(f"Unknown position: {position!r} (expected 'start' or 'end')")
    return frozenset(chosen)


def ctrate_patient_id(filename: str) -> str:
    """``ctrate__train_23_a_1.mla`` -> ``train_23``."""
    stem = filename.split("ctrate__", 1)[-1]
    parts = stem.split("_")
    return f"{parts[0]}_{parts[1]}"


@lru_cache(maxsize=None)
def resolve_ctrate_val_patients(imgs_dir: str, position: str = "end") -> frozenset[str]:
    """Canonical patient-grouped CT-RATE internal validation split."""
    all_files = os.listdir(imgs_dir)
    train_patients = [
        ctrate_patient_id(f)
        for f in all_files
        if f.startswith("ctrate__train_") and f.endswith(".mla") and "_seg" not in f
    ]
    test_patients = {
        ctrate_patient_id(f)
        for f in all_files
        if f.startswith("ctrate__valid_") and f.endswith(".mla") and "_seg" not in f
    }
    return group_holdout(train_patients, n_holdout=len(test_patients), position=position)
