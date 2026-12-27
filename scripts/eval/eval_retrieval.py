#!/usr/bin/env python3
"""Evaluate AnyMC3D teacher or distilled Primus on an immutable manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from mlarray import MLArray
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate_report import (
    MLArrayCTRateReportDataset,
    _extract_text,
    _read_source_data,
)
from any2primus.data.transforms import norm_for_backbone
from any2primus.hub import (
    DEFAULT_REPO_ID,
    PRETRAINED_MODELS,
    download_pretrained,
    preprocess_ct_volume,
)
from any2primus.model import PrimusGlobalCLIP, build_clip_model

STOP_REQUESTED = False


def request_stop(signum, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"signal {signum}: stop after the current retrieval batch", flush=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ManifestDataset(Dataset):
    def __init__(
        self,
        manifest: dict,
        mlarray_root: Path,
        mode: str,
        num_slices: int,
        img_size: int,
        hu_preset: str,
        normalization: str | None,
        student_variant: str = "joint3",
    ):
        self.items = manifest["items"]
        self.mlarray_root = mlarray_root
        self.imgs_dir = mlarray_root / "imgs"
        self.mode = mode
        self.num_slices = num_slices
        self.img_size = img_size
        self.hu_preset = hu_preset
        self.normalization = normalization
        self.student_variant = student_variant
        self.teacher_ds = None
        if mode == "teacher":
            self.teacher_ds = MLArrayCTRateReportDataset(
                mlarray_root=mlarray_root,
                split="test",
                num_slices=num_slices,
                img_size=img_size,
                augment=False,
                hu_preset=hu_preset,
                text_field="findings_impression",
                scan_texts=False,
                normalization=normalization,
            )

    def __len__(self) -> int:
        return len(self.items)

    def _filename(self, item: dict) -> str:
        filename = item.get("filename")
        if not filename:
            filename = f"ctrate__{item['volume_id']}.mla"
        return filename

    def __getitem__(self, index: int):
        item = self.items[index]
        path = self.imgs_dir / self._filename(item)
        if not path.exists():
            raise FileNotFoundError(path)
        text = item.get("report", "")
        if self.mode == "teacher":
            # Reuse the canonical teacher preprocessing on exactly this file.
            ds = self.teacher_ds
            assert ds is not None
            original = ds.files
            try:
                ds.files = [path.name]
                x, _ = ds[0]
            finally:
                ds.files = original
        else:
            mla = MLArray.load(str(path))
            try:
                volume = mla.to_numpy().astype(np.float32, copy=False).transpose(2, 0, 1)
                spacing_raw = [float(v) for v in mla.spacing]
                spacing = [spacing_raw[2], spacing_raw[0], spacing_raw[1]]
                if not text:
                    text = _extract_text(_read_source_data(mla), "findings_impression")
            finally:
                mla.close()
            x = preprocess_ct_volume(volume, variant=self.student_variant, spacing_zyx=spacing)
        return x, text, item["patient_id"], item["volume_id"]


def collate(batch):
    x, text, patients, volumes = zip(*batch)
    return torch.stack(x), list(text), list(patients), list(volumes)


def load_teacher(config_path: Path, checkpoint: Path, device: torch.device):
    cfg = yaml.safe_load(config_path.read_text())
    model = build_clip_model(cfg["model"], img_size=cfg["dataset"]["img_size"]).to(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("model", payload))
    return model.eval(), cfg


def load_student(
    checkpoint: Path,
    text_checkpoint: Path,
    text_config: Path,
    device: torch.device,
    head_index: int = -1,
    input_channels: int = 1,
    input_shape: tuple[int, int, int] = (160, 160, 160),
):
    cfg = yaml.safe_load(text_config.read_text())
    kwargs = dict(
        input_shape=input_shape,
        input_channels=input_channels,
        proj_dim=cfg["model"].get("proj_dim", 512),
        objective=cfg["model"].get("objective", "siglip"),
        text_model_name=cfg["model"].get("text_model_name", "cxr_bert"),
        text_lora_rank=cfg["model"].get("text_lora_rank", 8),
        text_lora_alpha=cfg["model"].get("text_lora_alpha", 16.0),
        text_pretrained=False,
        text_max_length=cfg["model"].get("text_max_length", 256),
        text_pool=cfg["model"].get("text_pool", "auto"),
        grad_checkpointing=False,
    )
    if head_index < 0:
        model, _ = PrimusGlobalCLIP.from_distilled_checkpoint(checkpoint, **kwargs)
    else:
        # Joint3 checkpoints contain a shared Primus encoder under
        # ``student.*`` and one CLIP projection under ``heads.{i}.*``.
        # Reuse the same loading convention as the classification evaluator.
        model = PrimusGlobalCLIP(**kwargs)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        state = payload["model"]
        shared = {
            key[len("student.") :]: value
            for key, value in state.items()
            if key.startswith("student.")
        }
        if not shared:
            raise RuntimeError("requested a multi-head retrieval head, but checkpoint has no student.* state")
        missing, unexpected = model.image_encoder.load_state_dict(shared, strict=False)
        allowed_missing = {"head.weight", "head.bias"}
        if set(missing) - allowed_missing or unexpected:
            raise RuntimeError(f"incompatible shared student state: missing={missing}, unexpected={unexpected}")
        prefix = f"heads.{head_index}."
        projection = {
            key[len(prefix) :]: value
            for key, value in state.items()
            if key.startswith(prefix)
        }
        if not projection:
            raise RuntimeError(f"checkpoint has no {prefix} projection")
        model.projection.load_state_dict(projection, strict=True)
    if not model.try_warm_start_text_tower(text_checkpoint, text_config):
        raise RuntimeError("failed to warm-start the shared text tower")
    return model.to(device).eval(), cfg


def retrieval_with_duplicate_reports(
    image: torch.Tensor, text: torch.Tensor, reports: list[str]
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    image = F.normalize(image.float(), dim=-1)
    text = F.normalize(text.float(), dim=-1)
    normalized = [" ".join(report.lower().split()) for report in reports]
    unique, first, label, lookup = [], [], [], {}
    for report in normalized:
        if report not in lookup:
            lookup[report] = len(unique)
            unique.append(report)
            first.append(len(label))
        label.append(lookup[report])
    unique_text = text[first]
    sim_i2t = image @ unique_text.T
    targets = torch.tensor(label)
    ranks_i2t = (sim_i2t > sim_i2t[torch.arange(len(image)), targets, None]).sum(1).numpy()
    sim_t2i = unique_text @ image.T
    ranks_t2i = []
    for text_index in range(len(unique)):
        positives = np.flatnonzero(np.asarray(label) == text_index)
        scores = sim_t2i[text_index]
        best_positive = scores[positives].max()
        ranks_t2i.append(int((scores > best_positive).sum()))
    ranks_t2i = np.asarray(ranks_t2i)

    def summarize(ranks: np.ndarray) -> dict[str, float]:
        return {
            "R@1": float(np.mean(ranks < 1) * 100),
            "R@5": float(np.mean(ranks < 5) * 100),
            "R@10": float(np.mean(ranks < 10) * 100),
            "median_rank": float(np.median(ranks) + 1),
        }

    i2t, t2i = summarize(ranks_i2t), summarize(ranks_t2i)
    metrics = {
        **{f"i2t/{key}": value for key, value in i2t.items()},
        **{f"t2i/{key}": value for key, value in t2i.items()},
        "mean_R@1": 0.5 * (i2t["R@1"] + t2i["R@1"]),
        "mean_R@5": 0.5 * (i2t["R@5"] + t2i["R@5"]),
        "mean_R@10": 0.5 * (i2t["R@10"] + t2i["R@10"]),
        "n_images": len(image),
        "n_unique_reports": len(unique),
    }
    return metrics, ranks_i2t, ranks_t2i, np.asarray(first)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", choices=("teacher", "student"), default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--hf-model",
        choices=tuple(PRETRAINED_MODELS),
        default=None,
        help="download a released Any2Primus checkpoint from Hugging Face Hub instead of passing local paths",
    )
    parser.add_argument("--hf-repo", default=DEFAULT_REPO_ID, help="Hugging Face repo ID for --hf-model")
    parser.add_argument(
        "--hf-head",
        default=None,
        help="head selector for multi-head --hf-model (e.g. dinov2, dinov3, pe336 or 0..2)",
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--text-checkpoint", type=Path)
    parser.add_argument("--text-config", type=Path)
    parser.add_argument("--head-index", type=int, default=-1,
                        help="-1 for a single-head checkpoint, 0..N for a multi-head checkpoint")
    parser.add_argument("--mlarray-root", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--embeddings-out", type=Path)
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    student_variant = "joint3"
    input_channels = 1
    input_shape = (160, 160, 160)
    if args.hf_model:
        if args.model == "teacher":
            parser.error("--hf-model only supports --model student")
        args.model = "student"
        head_sel = args.hf_head if args.hf_head is not None else (args.head_index if args.head_index >= 0 else None)
        assets = download_pretrained(
            args.hf_model, head=head_sel, with_text=True, repo_id=args.hf_repo
        )
        args.checkpoint = assets["checkpoint"]
        args.text_checkpoint = assets["text_checkpoint"]
        args.text_config = assets["text_config"]
        args.head_index = assets["head_index"]
        student_variant = assets["name"]
        input_channels = assets["input_channels"]
        input_shape = assets["input_shape"]
    else:
        if not args.model or not args.checkpoint:
            parser.error("--model and --checkpoint are required unless --hf-model is given")

    manifest = json.loads(args.manifest.read_text())
    if args.max_samples:
        manifest["items"] = manifest["items"][: args.max_samples]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model == "teacher":
        if not args.config:
            parser.error("--config is required for teacher")
        model, cfg = load_teacher(args.config, args.checkpoint, device)
        ds_cfg = cfg["dataset"]
        mode = "teacher"
    else:
        if not args.text_checkpoint or not args.text_config:
            parser.error("--text-checkpoint and --text-config are required for student")
        model, cfg = load_student(
            args.checkpoint,
            args.text_checkpoint,
            args.text_config,
            device,
            args.head_index,
            input_channels=input_channels,
            input_shape=input_shape,
        )
        ds_cfg = cfg["dataset"]
        mode = "student"

    normalization = ds_cfg.get("normalization") or (
        norm_for_backbone(cfg.get("model", {}).get("backbone_name", ""))
        if mode == "teacher"
        else None
    )
    dataset = ManifestDataset(
        manifest,
        args.mlarray_root,
        mode,
        ds_cfg.get("num_slices", 96),
        ds_cfg.get("img_size", 224),
        ds_cfg.get("hu_preset", "multi"),
        normalization,
        student_variant=student_variant,
    )
    embeddings_out = args.embeddings_out or args.out.with_suffix(".npz")
    embeddings_out.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = embeddings_out.with_suffix(".cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_identity = {
        "model": args.model,
        "manifest_sha256": manifest.get("manifest_sha256") or file_sha256(args.manifest),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "head_index": args.head_index if args.model == "student" else None,
        "text_checkpoint_sha256": file_sha256(args.text_checkpoint)
        if args.model == "student" and args.text_checkpoint
        else None,
        **(
            {"normalization": normalization}
            if args.model == "teacher" and normalization != "imagenet"
            else {}
        ),
    }
    identity_path = cache_dir / "identity.json"
    if identity_path.exists():
        existing_identity = json.loads(identity_path.read_text())
        if existing_identity != cache_identity:
            raise RuntimeError(
                f"embedding cache identity mismatch at {cache_dir}: "
                f"existing={existing_identity}, requested={cache_identity}"
            )
    else:
        identity_path.write_text(json.dumps(cache_identity, indent=2) + "\n")
    embedding_dim = int(cfg["model"].get("proj_dim", 512))

    def cache_array(name: str):
        path = cache_dir / f"{name}.npy"
        expected = (len(dataset), embedding_dim)
        if path.exists():
            array = np.load(path, mmap_mode="r+")
            if array.shape != expected or array.dtype != np.float32:
                raise ValueError(
                    f"{path}: expected {expected}/float32, got {array.shape}/{array.dtype}"
                )
            return array
        return np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=expected)

    image_cache = cache_array("image")
    text_cache = cache_array("text")
    valid_path = cache_dir / "valid.npy"
    if valid_path.exists():
        valid = np.load(valid_path, mmap_mode="r+")
    else:
        valid = np.lib.format.open_memmap(
            valid_path, mode="w+", dtype=np.bool_, shape=(len(dataset),)
        )
        valid[:] = False
        valid.flush()
    if valid.shape != (len(dataset),):
        raise ValueError(f"{valid_path}: expected {(len(dataset),)}, got {valid.shape}")
    start = int(np.flatnonzero(~valid)[0]) if not bool(np.all(valid)) else len(dataset)
    subset = torch.utils.data.Subset(dataset, range(start, len(dataset)))
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
        pin_memory=True,
    )
    row = start
    print(f"resume row {start}/{len(dataset)}", flush=True)
    with torch.inference_mode():
        for x, text, _patient, _volume in tqdm(
            loader, desc=f"{args.model}/{manifest['protocol']}"
        ):
            x = x.to(device, non_blocking=True)
            encoded = model.text_tower.tokenize(text)
            ids = encoded["input_ids"].to(device)
            mask = encoded["attention_mask"].to(device)
            with autocast("cuda", enabled=device.type == "cuda"):
                image_batch = model.encode_image(x).float().cpu().numpy()
                text_batch = model.encode_text(ids, mask).float().cpu().numpy()
            hi = row + len(text)
            image_cache[row:hi] = image_batch
            text_cache[row:hi] = text_batch
            image_cache.flush()
            text_cache.flush()
            valid[row:hi] = True
            valid.flush()
            row = hi
            if STOP_REQUESTED:
                sys.exit(75)
    image = torch.from_numpy(np.asarray(image_cache).copy())
    text = torch.from_numpy(np.asarray(text_cache).copy())
    reports = [str(item.get("report", "")) for item in manifest["items"]]
    patients = [str(item["patient_id"]) for item in manifest["items"]]
    volumes = [str(item["volume_id"]) for item in manifest["items"]]
    result, ranks_i2t, ranks_t2i, unique_report_rows = retrieval_with_duplicate_reports(
        image, text, reports
    )
    payload = {
        "model": args.model,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": cache_identity["checkpoint_sha256"],
        "head_index": args.head_index if args.model == "student" else None,
        "manifest": str(args.manifest),
        "manifest_sha256": manifest.get("manifest_sha256"),
        "protocol": manifest["protocol"],
        "metrics": result,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    np.savez(
        embeddings_out,
        img_embs=image.numpy(),
        txt_embs=text.numpy(),
        patient_ids=np.asarray(patients),
        volume_ids=np.asarray(volumes),
        reports=np.asarray(reports),
        i2t_ranks=ranks_i2t,
        t2i_ranks=ranks_t2i,
        t2i_patient_ids=np.asarray(patients)[unique_report_rows],
        t2i_report_rows=unique_report_rows,
        manifest_sha256=manifest.get("manifest_sha256", ""),
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
