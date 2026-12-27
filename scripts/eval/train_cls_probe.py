#!/usr/bin/env python3
"""Frozen classification linear probes for distilled PrimusV3S checkpoints."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate import CT_RATE_LABELS, MLArrayCTRateDataset
from any2primus.distill import build_student
from any2primus.hub import DEFAULT_REPO_ID, PRETRAINED_MODELS, download_pretrained
from any2primus.model import PrimusGlobalCLIP
from any2primus.utils import compute_auroc, format_auroc_table


def parse_shape(value: str) -> tuple[int, int, int]:
    shape = tuple(int(part) for part in value.split(","))
    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise argparse.ArgumentTypeError("input shape must be D,H,W with positive integers")
    return shape


class CacheDataset(Dataset):
    def __init__(self, cache_dir: str | Path, split: str):
        self.root = Path(cache_dir)
        self.split = split
        self.meta = np.load(self.root / f"meta_{split}.npz", allow_pickle=True)
        self.labels = self.meta["labels"].astype(np.float32)
        self.index = [
            i for i in range(len(self.labels))
            if (self.root / split / f"vol_{i:06d}.npy").is_file()
        ]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, row):
        i = self.index[row]
        x = np.load(self.root / self.split / f"vol_{i:06d}.npy").astype(np.float32)
        tensor = torch.from_numpy(x)
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        return tensor, torch.from_numpy(self.labels[i])


def _student_volume(x: torch.Tensor, size: int) -> torch.Tensor:
    return F.interpolate(
        x[:, :1], size=(size, size), mode="bilinear", align_corners=False
    ).permute(1, 0, 2, 3).contiguous()


class RawCTRateDataset(Dataset):
    def __init__(self, root: str | Path, split: str, num_slices: int, size: int,
                 max_samples: int | None):
        self.base = MLArrayCTRateDataset(
            root, split=split, num_slices=num_slices, img_size=224, augment=False,
            hu_preset="lung", max_samples=max_samples, normalization="imagenet",
        )
        self.size = size

    def __len__(self):
        return len(self.base)

    def __getitem__(self, row):
        x, labels = self.base[row]
        return _student_volume(x, self.size), labels


def feature_paths(out_dir: Path, split: str):
    return (
        out_dir / f"features_{split}.npy",
        out_dir / f"labels_{split}.npy",
        out_dir / f"features_{split}.progress",
    )


@torch.no_grad()
def extract_features(model, ds, out_dir: Path, split: str, batch_size: int, workers: int, device):
    out_dir.mkdir(parents=True, exist_ok=True)
    path, labels_path, progress = feature_paths(out_dir, split)
    if path.exists():
        features = np.load(path, mmap_mode="r+")
        if features.shape != (len(ds), model.embed_dim) or features.dtype != np.float16:
            raise ValueError(f"Invalid existing feature file {path}: {features.shape}/{features.dtype}")
    else:
        features = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=(len(ds), model.embed_dim)
        )
    labels_exist = labels_path.exists()
    labels = np.lib.format.open_memmap(
        labels_path, mode="r+" if labels_exist else "w+",
        dtype=np.float32, shape=(len(ds), len(CT_RATE_LABELS)),
    )
    start = int(progress.read_text()) if progress.exists() else 0
    if start and not labels_exist:
        start = 0
    if start >= len(ds):
        print(f"{split} features already complete", flush=True)
        return
    loader = DataLoader(
        Subset(ds, range(start, len(ds))),
        batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
        prefetch_factor=1 if workers > 0 else None,
    )
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    row = start
    for x, y in tqdm(loader, desc=f"distilled Primus features/{split}"):
        with autocast("cuda"):
            z = model.encode(x.to(device, non_blocking=True)).float()
        batch = z.cpu().numpy().astype(np.float16)
        features[row:row + len(batch)] = batch
        labels[row:row + len(batch)] = y.numpy()
        row += len(batch)
        if row % max(batch_size * 16, 16) == 0 or row == len(ds):
            features.flush()
            labels.flush()
            progress.write_text(f"{row}\n")
    features.flush()
    labels.flush()
    progress.write_text(f"{len(ds)}\n")
    print(f"{split} peak GPU allocated={torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)


class FeatureDataset(Dataset):
    def __init__(self, path: Path, labels: np.ndarray):
        self.features = np.load(path, mmap_mode="r")
        self.labels = labels.astype(np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (
            torch.from_numpy(np.asarray(self.features[i], dtype=np.float32)),
            torch.from_numpy(self.labels[i]),
        )


@torch.no_grad()
def evaluate(head, loader, device):
    head.eval()
    predictions, labels = [], []
    for x, y in loader:
        with autocast("cuda"):
            predictions.append(torch.sigmoid(head(x.to(device))).float().cpu().numpy())
        labels.append(y.numpy())
    return compute_auroc(np.concatenate(labels), np.concatenate(predictions), CT_RATE_LABELS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument(
        "--hf-model",
        choices=tuple(PRETRAINED_MODELS),
        default=None,
        help="download a released Any2Primus vision checkpoint from Hugging Face Hub",
    )
    ap.add_argument("--hf-repo", default=DEFAULT_REPO_ID)
    ap.add_argument("--input-channels", type=int, default=None)
    ap.add_argument("--model-family", choices=("distilled", "global_clip"), default="distilled")
    ap.add_argument("--model-config", type=Path)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache-dir")
    source.add_argument("--mlarray-root")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--probe-batch-size", type=int, default=256)
    ap.add_argument("--extract-batch-size", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--max-extract-samples", type=int)
    ap.add_argument("--max-valid-samples", type=int)
    ap.add_argument("--input-shape", type=parse_shape, default=None)
    args = ap.parse_args()

    if args.hf_model:
        assets = download_pretrained(args.hf_model, with_text=False, repo_id=args.hf_repo)
        args.checkpoint = str(assets["checkpoint"])
        args.model_family = "distilled"
        if args.input_channels is None:
            args.input_channels = assets["input_channels"]
        if args.input_shape is None:
            args.input_shape = assets["input_shape"]
    else:
        if not args.checkpoint:
            ap.error("--checkpoint is required unless --hf-model is given")
        if args.input_channels is None:
            args.input_channels = 1
        if args.input_shape is None:
            args.input_shape = (96, 160, 160)

    device = torch.device("cuda")
    torch.backends.cudnn.enabled = False
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.model_family == "global_clip":
        if args.model_config is None:
            raise ValueError("--model-config is required for --model-family global_clip")
        cfg = yaml.safe_load(args.model_config.read_text())
        model_cfg = cfg["model"]
        model = PrimusGlobalCLIP(
            input_shape=args.input_shape,
            proj_dim=model_cfg.get("proj_dim", 512),
            objective=model_cfg.get("objective", "siglip"),
            text_model_name=model_cfg.get("text_model_name", "cxr_bert"),
            text_lora_rank=model_cfg.get("text_lora_rank", 8),
            text_lora_alpha=model_cfg.get("text_lora_alpha", 16.0),
            text_pretrained=False,
            text_max_length=model_cfg.get("text_max_length", 256),
            text_pool=model_cfg.get("text_pool", "auto"),
            grad_checkpointing=False,
            vision_lora_rank=model_cfg.get("vision_lora_rank", 0),
            vision_lora_alpha=model_cfg.get("vision_lora_alpha", 16.0),
            vision_lora_dropout=model_cfg.get("vision_lora_dropout", 0.0),
            vision_lora_targets=model_cfg.get("vision_lora_targets", "attention"),
        ).to(device)
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        model = model.image_encoder
    else:
        model = build_student(
            "primus_v3s", input_channels=args.input_channels, input_shape=args.input_shape
        ).to(device)
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state = ck.get("model", ck)
        if any(key.startswith("student.") for key in state):
            state = {
                key[len("student.") :]: value
                for key, value in state.items()
                if key.startswith("student.")
            }
        missing, unexpected = model.load_state_dict(state, strict=False)
        if set(missing) - {"head.weight", "head.bias"} or unexpected:
            raise RuntimeError(
                f"Incompatible student checkpoint: missing={missing}, unexpected={unexpected}"
            )
    model.eval()
    torch.cuda.reset_peak_memory_stats(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    print(f"Loaded distilled Primus checkpoint: {args.checkpoint}", flush=True)

    if args.mlarray_root:
        train_raw = RawCTRateDataset(
            args.mlarray_root, "train", args.input_shape[0], args.input_shape[1],
            args.max_extract_samples,
        )
        valid_raw = RawCTRateDataset(
            args.mlarray_root, "val", args.input_shape[0], args.input_shape[1],
            args.max_valid_samples,
        )
    else:
        train_raw = CacheDataset(args.cache_dir, "train")
        valid_raw = CacheDataset(args.cache_dir, "valid")
        if args.max_extract_samples is not None:
            train_raw.index = train_raw.index[: args.max_extract_samples]
        if args.max_valid_samples is not None:
            valid_raw.index = valid_raw.index[: args.max_valid_samples]
    extract_features(model, train_raw, out_dir, "train", args.extract_batch_size, args.num_workers, device)
    extract_features(model, valid_raw, out_dir, "valid", args.extract_batch_size, args.num_workers, device)

    train_path, train_labels, train_progress = feature_paths(out_dir, "train")
    valid_path, valid_labels, valid_progress = feature_paths(out_dir, "valid")
    if int(train_progress.read_text()) != len(train_raw) or int(valid_progress.read_text()) != len(valid_raw):
        raise RuntimeError("feature extraction incomplete")
    train_ds = FeatureDataset(train_path, np.load(train_labels, mmap_mode="r"))
    valid_ds = FeatureDataset(valid_path, np.load(valid_labels, mmap_mode="r"))
    train_loader = DataLoader(train_ds, batch_size=args.probe_batch_size, shuffle=True, num_workers=2, pin_memory=True)
    valid_loader = DataLoader(valid_ds, batch_size=args.probe_batch_size, shuffle=False, num_workers=2, pin_memory=True)

    head = nn.Linear(model.embed_dim, len(CT_RATE_LABELS)).to(device)
    freqs = np.clip(train_ds.labels.mean(0), 1e-4, 1 - 1e-4)
    pos_weight = torch.tensor((1 - freqs) / freqs, dtype=torch.float32, device=device)
    optimizer = AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    warmup_steps = max(1, args.warmup_epochs * len(train_loader))
    warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(
        optimizer, T_max=max(1, (args.epochs - args.warmup_epochs) * len(train_loader)), eta_min=1e-6
    )
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
    scaler = GradScaler("cuda")
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        head.train()
        losses = []
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast("cuda"):
                loss = F.binary_cross_entropy_with_logits(head(x), y, pos_weight=pos_weight)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            losses.append(float(loss.item()))
        metrics = evaluate(head, valid_loader, device)
        mean = metrics["mean_auroc"]
        payload = {"epoch": epoch, "model": head.state_dict(), "best": best, "val_metrics": metrics}
        print(f"Probe epoch {epoch:3d} loss={np.mean(losses):.4f} elapsed={time.time()-t0:.0f}s val_auroc={mean:.4f}", flush=True)
        if mean > best:
            best = mean
            payload["best"] = best
            torch.save(payload, out_dir / "best.pt")
            print(f"new best {best:.4f}", flush=True)
            print(format_auroc_table(metrics, title=f"distilled Primus probe epoch {epoch}"), flush=True)
        torch.save(payload, out_dir / "last.pt")
    print(f"distilled Primus probe complete. best={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
