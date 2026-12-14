"""
CT-RATE image↔report dataset for contrastive (CLIP/SigLIP) pretraining.

Backed by the same mlarray (.mla) files as :mod:`mlarray_ct_rate`, but instead of
returning the 18 binary labels it returns the paired radiology report text. Each
.mla embeds three text fields in its metadata under ``source/data``:

    findings     — detailed radiological observations (~1-2k chars)
    impression   — short diagnostic summary
    report_text  — the full report

``text_field`` selects which is used; the default ``findings_impression``
concatenates findings + impression (truncated by the text tokenizer's
max_length). Volumes with an empty selected field are dropped at index time.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from mlarray import MLArray
from torch.utils.data import Dataset

from .mlarray_ct_rate import CT_RATE_LABELS
from .splits import ctrate_patient_id, resolve_ctrate_val_patients
from .transforms import (
    MULTI_WINDOW_SETS,
    HUWindowing,
    MultiHUWindowing,
    resolve_norm,
    sample_slices,
    slices_to_tensor,
    slices_to_tensor_multichannel,
)


def _read_source_data(mla: Any) -> dict | None:
    try:
        return mla.meta.to_mapping()["source"]["data"]
    except (KeyError, AttributeError):
        return None


def _read_source_data_fast(path: str | Path) -> dict | None:
    """Read just the .mla metadata via a lazy mmap open (~30x faster than load).

    Used for the construction-time text scan so we don't decompress the full
    volume of every candidate file (which is the 5-7 s/file NFS bottleneck)."""
    try:
        return MLArray.open(str(path)).meta.to_mapping()["source"]["data"]
    except Exception:
        return None


def _extract_text(data: dict | None, text_field: str) -> str:
    if not data:
        return ""
    if text_field == "findings_impression":
        f = str(data.get("findings", "") or "").strip()
        i = str(data.get("impression", "") or "").strip()
        return (f + " " + i).strip()
    return str(data.get(text_field, "") or "").strip()


def _split_sentences(text: str) -> list[str]:
    """Naive sentence split on periods; keeps clauses that carry findings.

    Radiology reports are terse, period-delimited statements, so a plain split
    on '.' recovers individual findings well enough for shuffle/dropout aug.
    """
    parts = [s.strip() for s in text.replace("\n", " ").split(".")]
    return [s for s in parts if s]


def _augment_text(text: str, rng: np.random.Generator, drop_prob: float = 0.1) -> str:
    """Sentence-level text augmentation for contrastive robustness (train only).

    - Shuffles the order of sentences (report statements are order-independent).
    - Randomly drops sentences with probability ``drop_prob`` (keeps >=1), acting
      as a light regulariser against memorising exact report wording.
    The image↔report pairing is preserved: content is a subset/reordering of the
    same report, never text from another study.
    """
    sents = _split_sentences(text)
    if len(sents) <= 1:
        return text
    keep = [s for s in sents if rng.random() >= drop_prob]
    if not keep:
        keep = [sents[int(rng.integers(len(sents)))]]
    rng.shuffle(keep)
    return ". ".join(keep) + "."


class MLArrayCTRateReportDataset(Dataset):
    """CT-RATE volumes paired with their radiology report text.

    Returns ``(x, text)`` where ``x`` is (S, 3, H, W) and ``text`` is a string.
    Use :func:`clip_collate` so the DataLoader keeps the texts as a list (they
    are tokenized batch-wise on the main process, not in workers).
    """

    def __init__(
        self,
        mlarray_root: str | Path,
        split: str = "train",  # "train" | "val" | "test" (fixed; see .splits)
        num_slices: int = 96,
        img_size: int = 224,
        augment: bool = True,
        hu_preset: str = "lung",
        max_samples: int | None = None,
        text_field: str = "findings_impression",
        scan_texts: bool = True,
        dedup_text: bool = False,
        text_augment: bool = False,
        cache_dir: str | Path | None = None,
        return_raw_slices: bool = False,
        normalization: str | None = None,
        return_labels: bool = False,
        slice_axis: int = 0,
        nested_subset: bool = False,
    ):
        if slice_axis not in (0, 1, 2):
            raise ValueError(f"slice_axis must be 0 (axial), 1 (sagittal), or 2 (coronal); got {slice_axis}")
        self.imgs_dir = Path(mlarray_root) / "imgs"
        self.split = split
        self.num_slices = num_slices
        self.img_size = img_size
        self.slice_axis = slice_axis
        self.augment = augment and (split == "train")
        self.text_augment = text_augment and (split == "train")
        self.return_labels = return_labels
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.dedup_text = dedup_text
        # Per-backbone input normalisation (ImageNet vs SigLIP/PE [-1,1]).
        self.norm_mean, self.norm_std = resolve_norm(normalization)
        # Multi-window: 3 complementary HU windows as the 3 input channels
        self.return_raw_slices = return_raw_slices
        if return_raw_slices and (self.augment or hu_preset not in MULTI_WINDOW_SETS):
            raise ValueError("raw-slice mode requires deterministic multi-window input")
        # (lung saturates soft tissue/calcium; the reports describe mediastinal /
        # cardiac / effusion findings a single lung window cannot show).
        self.multi_window = hu_preset in MULTI_WINDOW_SETS
        if self.multi_window:
            self.windowing = MultiHUWindowing(MULTI_WINDOW_SETS[hu_preset])
        else:
            self.windowing = HUWindowing.from_preset(hu_preset)
        self.text_field = text_field

        # File-list cache: the filtered/deduped list depends only on
        # (split, text_field, max_samples, dedup, scan) and is deterministic, so
        # scan it ONCE and reuse. Essential at multi-node scale — without it every
        # rank cold-scans all ~47k .mla metadata (a GPFS storm at 128 ranks).
        cache_path = None
        if cache_dir is not None:
            # "_v2" bumps the cache key: pre-3-way-split caches for "train"/"valid"
            # named the same files but covered a different (unsplit) file universe.
            cache_path = (
                Path(cache_dir) / f"filelist_v2_{split}_{text_field}_max{max_samples}"
                f"_dedup{int(dedup_text)}_scan{int(scan_texts)}_nest{int(nested_subset)}.json"
            )
            if cache_path.exists():
                with open(cache_path) as fh:
                    self.files = json.load(fh)["files"]
                print(
                    f"  MLArray CT-RATE/report {split}: {len(self.files)} volumes "
                    f"(from cache {cache_path.name}, multi_window={self.multi_window}, "
                    f"img_aug={self.augment}, text_aug={self.text_augment})"
                )
                return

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
            if nested_subset:
                # Prefix of one fixed permutation so subsets are strictly nested
                # (e.g. 500 ⊂ 1500 ⊂ 4700 ⊂ 15000 ⊂ full) for data-scaling runs.
                idx = rng.permutation(len(all_files))[:max_samples]
            else:
                idx = rng.choice(len(all_files), size=max_samples, replace=False)
            all_files = [all_files[i] for i in sorted(idx)]

        # Drop volumes whose selected text field is empty (cannot form a pair).
        # scan_texts loads metadata for each candidate file once up front; with a
        # max_samples cap this is cheap, and it guarantees clean retrieval pairs.
        # dedup_text additionally keeps only one volume per unique report — needed
        # for a clean retrieval metric, since CT-RATE has several reconstructions
        # per study that share the same report (otherwise duplicate texts would
        # act as false distractors on the off-diagonal).
        deduped = 0
        if scan_texts:
            kept, seen = [], set()
            for f in all_files:
                try:
                    data = _read_source_data_fast(self.imgs_dir / f)
                    txt = _extract_text(data, text_field)
                except Exception:
                    continue
                if not txt:
                    continue
                if dedup_text:
                    key = " ".join(txt.lower().split())
                    if key in seen:
                        deduped += 1
                        continue
                    seen.add(key)
                kept.append(f)
            dropped = len(all_files) - len(kept) - deduped
            all_files = kept
        else:
            dropped = 0

        self.files = all_files
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # DDP ranks can cold-start simultaneously. A shared temporary
            # filename lets one rank replace it while another is still
            # writing; publish from a per-process temp path instead.
            tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.tmp")
            with open(tmp, "w") as fh:
                json.dump({"files": self.files}, fh)
            tmp.replace(cache_path)  # atomic
        print(
            f"  MLArray CT-RATE/report {split}: {len(self.files)} volumes "
            f"(text_field={text_field}, dropped {dropped} empty, {deduped} dup-report, "
            f"multi_window={self.multi_window}, img_aug={self.augment}, "
            f"text_aug={self.text_augment})"
        )

    def __len__(self) -> int:
        return len(self.files)

    def class_frequencies(self) -> np.ndarray:
        """Positive frequency of each CT-RATE pathology in this file list."""
        cache_path = None
        if self.cache_dir is not None:
            cache_path = self.cache_dir / (
                f"labelstats_{self.split}_{self.text_field}_n{len(self.files)}"
                f"_dedup{int(self.dedup_text)}.json"
            )
            if cache_path.exists():
                values = json.loads(cache_path.read_text())["frequencies"]
                return np.asarray(values, dtype=np.float32)

        positives = np.zeros(len(CT_RATE_LABELS), dtype=np.float64)
        count = 0
        for fname in self.files:
            data = _read_source_data_fast(self.imgs_dir / fname) or {}
            classification = data.get("classification") or {}
            positives += np.asarray(
                [float(classification.get(name, 0.0)) for name in CT_RATE_LABELS],
                dtype=np.float64,
            )
            count += 1
        frequencies = (positives / max(count, 1)).astype(np.float32)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"frequencies": frequencies.tolist()}))
            tmp.replace(cache_path)
        return frequencies

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, str] | tuple[torch.Tensor, str, torch.Tensor]:
        for attempt in range(5):
            try:
                path = self.imgs_dir / self.files[(idx + attempt) % len(self.files)]
                mla = MLArray.load(str(path))
                volume = mla.to_numpy().transpose(2, 0, 1)  # (D, H, W)
                if self.return_raw_slices:
                    sel = np.linspace(0, volume.shape[0] - 1, self.num_slices, dtype=int)
                    # CT values are effectively integer HU; fp16 halves transfer and
                    # pinned-prefetch memory without losing clinically relevant values.
                    raw = np.asarray(volume[sel], dtype=np.float16)
                    x = torch.from_numpy(np.ascontiguousarray(raw))
                else:
                    volume = volume.astype(np.float32, copy=False)
                    # Reorient so the slicing axis is axis 0; downstream selection
                    # (linspace over axis 0) is then identical for all 3 directions.
                    if self.slice_axis == 1:
                        volume = volume.transpose(1, 0, 2)  # (H, D, W) — sagittal
                    elif self.slice_axis == 2:
                        volume = volume.transpose(2, 0, 1)  # (W, D, H) — coronal
                    if self.multi_window:
                        # Window only selected slices; all windows are pointwise, so
                        # this is identical to windowing the full volume before sampling.
                        sel = np.linspace(0, volume.shape[0] - 1, self.num_slices, dtype=int)
                        slices = self.windowing(volume[sel]).transpose(1, 0, 2, 3)
                        x = slices_to_tensor_multichannel(
                            slices,
                            self.img_size,
                            self.augment,
                            mean=self.norm_mean,
                            std=self.norm_std,
                        )
                    else:
                        volume = self.windowing(volume)
                        slices = sample_slices(volume, self.num_slices, axis=0)
                        x = slices_to_tensor(
                            slices,
                            self.img_size,
                            self.augment,
                            mean=self.norm_mean,
                            std=self.norm_std,
                        )
                source_data = _read_source_data(mla)
                text = _extract_text(source_data, self.text_field)
                if not text:
                    continue
                if self.text_augment:
                    text = _augment_text(text, np.random.default_rng())
                if self.return_labels:
                    classification = (source_data or {}).get("classification") or {}
                    labels = torch.tensor(
                        [float(classification.get(name, 0.0)) for name in CT_RATE_LABELS],
                        dtype=torch.float32,
                    )
                    return x, text, labels
                return x, text
            except Exception:
                continue
        # Degenerate fallback (keeps the batch shape valid).
        x = (
            torch.zeros(self.num_slices, 512, 512, dtype=torch.float16)
            if self.return_raw_slices
            else torch.zeros(self.num_slices, 3, self.img_size, self.img_size)
        )
        if self.return_labels:
            return x, "no report available", torch.zeros(len(CT_RATE_LABELS))
        return x, "no report available"


def clip_collate(
    batch: list[tuple[torch.Tensor, str]],
) -> tuple[torch.Tensor | list[torch.Tensor], list[str]]:
    """Collate fixed images, or retain variable-H/W raw CTs for GPU resizing."""
    samples = [b[0] for b in batch]
    xs = samples if samples[0].ndim == 3 else torch.stack(samples, dim=0)
    texts = [b[1] for b in batch]
    return xs, texts


def build_clip_ct_rate_loaders(
    mlarray_root: str,
    batch_size: int = 8,
    num_slices: int = 96,
    img_size: int = 224,
    num_workers: int = 8,
    hu_preset: str = "lung",
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    text_field: str = "findings_impression",
    prefetch_factor: int = 2,
    img_augment: bool = True,
    text_augment: bool = False,
    distributed: bool = False,
    scan_texts: bool = True,
    cache_dir: str | None = None,
    gpu_preprocess: bool = False,
    normalization: str | None = None,
    include_test: bool = False,
    slice_axis: int = 0,
    nested_train_subset: bool = False,
) -> (
    tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]
    | tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]
):
    # scan_texts=False skips the per-file metadata scan at construction (which
    # filters empty-text volumes). At large DDP scale every rank scans all ~47k
    # files independently — a filesystem metadata storm — so throughput/scaling
    # runs disable it (a few volumes with empty text fall back to a placeholder
    # string in __getitem__, harmless for a speed benchmark).
    train_ds = MLArrayCTRateReportDataset(
        mlarray_root,
        split="train",
        num_slices=num_slices,
        img_size=img_size,
        augment=img_augment,
        hu_preset=hu_preset,
        max_samples=max_train_samples,
        text_field=text_field,
        text_augment=text_augment,
        scan_texts=scan_texts,
        cache_dir=cache_dir,
        return_raw_slices=gpu_preprocess,
        normalization=normalization,
        slice_axis=slice_axis,
        nested_subset=nested_train_subset,
    )
    val_ds = MLArrayCTRateReportDataset(
        mlarray_root,
        split="val",
        num_slices=num_slices,
        img_size=img_size,
        augment=False,
        hu_preset=hu_preset,
        max_samples=max_val_samples,
        text_field=text_field,
        scan_texts=scan_texts,
        normalization=normalization,
        # dedup needs the metadata scan; skip it (and the clean-pool guarantee)
        # when scanning is disabled for large-scale throughput runs.
        dedup_text=scan_texts,
        cache_dir=cache_dir,
        return_raw_slices=gpu_preprocess,
        slice_axis=slice_axis,
    )
    test_loader = None
    if include_test:
        # Fixed held-out set (the official upstream "valid" split). Not used for
        # model selection — only meant for a final read-out at the end.
        test_ds = MLArrayCTRateReportDataset(
            mlarray_root,
            split="test",
            num_slices=num_slices,
            img_size=img_size,
            augment=False,
            hu_preset=hu_preset,
            max_samples=max_val_samples,
            text_field=text_field,
            scan_texts=scan_texts,
            normalization=normalization,
            dedup_text=scan_texts,
            cache_dir=cache_dir,
            return_raw_slices=gpu_preprocess,
            slice_axis=slice_axis,
        )
    # Under DDP each rank sees a disjoint shard of the training set via a
    # DistributedSampler (shuffle lives on the sampler, so DataLoader shuffle is
    # off). The validation loader stays un-sharded — retrieval is evaluated over
    # the full pool on rank 0 only.
    # max_train_samples=0 means the caller only wants val_loader (e.g. a
    # retrieval-only evaluation script) — RandomSampler rejects an empty
    # dataset, so skip building a train_loader entirely rather than crash.
    train_loader = None
    if len(train_ds) > 0:
        train_sampler = None
        if distributed:
            from torch.utils.data.distributed import DistributedSampler

            train_sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True)
        train_loader = torch.utils.data.DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            collate_fn=clip_collate,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
        )
    val_loader = torch.utils.data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=clip_collate,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    if not include_test:
        return train_loader, val_loader
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=clip_collate,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
    return train_loader, val_loader, test_loader
