#!/usr/bin/env python3
"""Supervised CT-RATE transfer for a dense-distilled Primus student.

The input volumes are the already materialized 2 mm cache used by the
distillation jobs.  ``linear`` trains only a new CT-RATE head, ``lora`` trains
that head and EVA attention adapters, and ``full`` fine-tunes the whole
student.  Individual and four-head dense-distillation checkpoints are both
accepted; for the latter the shared encoder is loaded from ``student.*``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate import CT_RATE_LABELS
from any2primus.distill import build_student
from any2primus.hub import DEFAULT_REPO_ID, PRETRAINED_MODELS, download_pretrained
from any2primus.model.lora import LoRALinear
from any2primus.utils import compute_auroc, format_auroc_table

_STOP = False


def parse_shape(value: str) -> tuple[int, int, int]:
    shape = tuple(int(part) for part in value.split(","))
    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise argparse.ArgumentTypeError("input shape must be D,H,W with positive integers")
    return shape


def parse_layers(value: str) -> tuple[int, ...]:
    try:
        layers = tuple(int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("feature layers must be comma-separated integers") from exc
    if not layers or min(layers) < 1 or len(set(layers)) != len(layers):
        raise argparse.ArgumentTypeError("feature layers must be unique positive integers")
    return layers


def request_stop(signum, _frame) -> None:
    global _STOP
    _STOP = True
    print(f"Signal {signum}: checkpoint requested after current update", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class VolumeDataset(Dataset):
    def __init__(self, cache_dir: str | Path, labels_cache: str | Path, split: str,
                 max_samples: int | None, augment: bool, noise_std: float = 0.01,
                 intensity_scale: float = 0.05):
        self.root = Path(cache_dir)
        self.split = split
        self.augment = augment
        self.noise_std = noise_std
        self.intensity_scale = intensity_scale
        meta = np.load(self.root / f"meta_{split}.npz", allow_pickle=True)
        self.labels = np.load(Path(labels_cache) / f"labels_{split}.npy", mmap_mode="r").astype(np.float32)
        if self.labels.shape[0] != len(meta["files"]):
            raise ValueError(f"{split}: labels/cache row count mismatch")
        self.rows = np.asarray(
            [i for i in range(len(self.labels)) if (self.root / split / f"vol_{i:06d}.npy").is_file()],
            dtype=np.int64,
        )
        if max_samples is not None:
            self.rows = self.rows[:max_samples]
        if not len(self.rows):
            raise RuntimeError(f"No cached volumes found for {split} in {self.root}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = int(self.rows[index])
        image = np.load(self.root / self.split / f"vol_{row:06d}.npy").astype(np.float32)
        image = torch.from_numpy(image.copy())
        if image.ndim == 3:
            image = image.unsqueeze(0)
        label = torch.from_numpy(self.labels[row].copy())
        if self.augment:
            # Do not mirror the D / cranio-caudal axis: it changes anatomy in
            # a way that is not a plausible chest-CT acquisition.  Left-right
            # and anterior-posterior in-plane mirroring remain useful here.
            for axis in (2, 3):
                if torch.rand(()) < 0.5:
                    image = torch.flip(image, (axis,))
            if self.intensity_scale > 0:
                image = image * (1 + torch.empty(()).uniform_(-self.intensity_scale, self.intensity_scale))
            if self.noise_std > 0 and torch.rand(()) < 0.5:
                image = image + torch.randn_like(image) * self.noise_std
        return image, label


class IntermediateLayerHead(nn.Module):
    """Fresh two-layer CT-RATE head over concatenated intermediate features."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.activation(self.fc1(self.norm(features)))))


def load_student(checkpoint: str | Path, input_shape: tuple[int, int, int],
                 num_classes: int = len(CT_RATE_LABELS),
                 warm_start_head: str | Path | None = None,
                 feature_layers: tuple[int, ...] | None = None,
                 head_hidden_dim: int | None = None, head_dropout: float = 0.1,
                 input_channels: int = 1) -> nn.Module:
    model = build_student("primus_v3s", num_classes=num_classes, input_channels=input_channels,
                          input_shape=input_shape, grad_checkpointing=True)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = payload.get("model", payload)
    if any(key.startswith("student.") for key in state):
        state = {key[len("student."):]: value for key, value in state.items()
                 if key.startswith("student.")}
    # A multi-head checkpoint also stores per-teacher heads; the shared student
    # head is not a supervised CT-RATE head, so always replace it below.
    state = {key: value for key, value in state.items()
             if not key.startswith("heads.") and not key.startswith("head.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if {key for key in missing if not key.startswith("head.")} or unexpected:
        raise RuntimeError(f"Incompatible student checkpoint: missing={missing}, unexpected={unexpected}")
    # Downstream checkpoints normally contain a task head, but historically
    # this loader replaced it unconditionally.  For a probe-to-full run we
    # deliberately retain the trained linear-probe head and only unfreeze it
    # together with the encoder in the caller.
    if feature_layers:
        model.classification_feature_layers = feature_layers
        def encode_intermediate(x: torch.Tensor) -> torch.Tensor:
            return torch.cat(
                [model.pool_tokens(tokens) for tokens in model.encode_tokens_at_layers(x, feature_layers)], dim=-1
            )

        model.encode = encode_intermediate  # type: ignore[method-assign]
        model.head = IntermediateLayerHead(
            model.embed_dim * len(feature_layers), head_hidden_dim or model.embed_dim,
            num_classes, head_dropout,
        )
    else:
        model.head = nn.Linear(model.embed_dim, num_classes)
    if warm_start_head:
        head_payload = torch.load(warm_start_head, map_location="cpu", weights_only=False, mmap=True)
        head_state = head_payload.get("model", head_payload)
        task_head_state = {key[len("head."):]: value for key, value in head_state.items()
                           if key.startswith("head.")}
        if not task_head_state:
            raise RuntimeError(f"Warm-start checkpoint has no classification head: {warm_start_head}")
        try:
            model.head.load_state_dict(task_head_state, strict=True)
        except RuntimeError as exc:
            raise RuntimeError(f"Incompatible warm-start classification head: {warm_start_head}") from exc
        print(f"Loaded classification head from {warm_start_head}", flush=True)
    return model


def enable_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0) -> int:
    model.requires_grad_(False)
    suffixes = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj")
    targets = [(name, module) for name, module in model.named_modules()
               if isinstance(module, nn.Linear) and name.endswith(suffixes)]
    if not targets:
        raise RuntimeError("No Primus EVA attention projections found for LoRA")
    for name, linear in targets:
        parent_name, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), attr, LoRALinear(linear, rank=rank, alpha=alpha))
    return len(targets)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             label_names: list[str] = CT_RATE_LABELS) -> dict:
    model.eval()
    scores, labels = [], []
    for image, label in loader:
        with autocast("cuda", dtype=torch.bfloat16):
            scores.append(torch.sigmoid(model(image.to(device, non_blocking=True))).float().cpu().numpy())
        labels.append(label.numpy())
    return compute_auroc(np.concatenate(labels), np.concatenate(scores), label_names)


def save_state(path: Path, model: nn.Module, optimizer, scheduler, epoch: int, step: int,
               best: float, args: argparse.Namespace, metrics: dict | None = None) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step,
                "best": best, "val_metrics": metrics or {}, "args": vars(args)}, tmp)
    tmp.replace(path)


def main() -> None:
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
    ap.add_argument("--warm-start-head", default=None,
                    help="optional downstream checkpoint whose classification head initializes this run")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--labels-cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mode", choices=("linear", "lora", "full"), required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-train-samples", type=int, default=10000)
    ap.add_argument("--max-valid-samples", type=int, default=500)
    ap.add_argument("--max-test-samples", type=int, default=None)
    ap.add_argument("--label-names-json", type=Path, default=None,
                    help="JSON list for non-CT-RATE transfer datasets")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--encoder-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--input-shape", type=parse_shape, default=None)
    ap.add_argument("--feature-layers", type=parse_layers, default=None,
                    help="one-indexed EVA layers to pool and concatenate (for example 8,9)")
    ap.add_argument("--head-hidden-dim", type=int, default=None,
                    help="hidden width of the fresh two-layer intermediate-feature head")
    ap.add_argument("--head-dropout", type=float, default=0.1)
    ap.add_argument("--augment-noise-std", type=float, default=0.01)
    ap.add_argument("--augment-intensity-scale", type=float, default=0.05)
    args = ap.parse_args()
    if args.hf_model:
        assets = download_pretrained(args.hf_model, with_text=False, repo_id=args.hf_repo)
        args.checkpoint = str(assets["checkpoint"])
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
            args.input_shape = (160, 160, 160)
    label_names = (json.loads(args.label_names_json.read_text())
                   if args.label_names_json else list(CT_RATE_LABELS))

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    seed_everything(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.enabled = True
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")

    train_ds = VolumeDataset(args.cache_dir, args.labels_cache, "train", args.max_train_samples, augment=True,
                             noise_std=args.augment_noise_std, intensity_scale=args.augment_intensity_scale)
    valid_ds = VolumeDataset(args.cache_dir, args.labels_cache, "valid", args.max_valid_samples, augment=False)
    test_ds = None
    if (Path(args.cache_dir) / "meta_test.npz").is_file():
        test_ds = VolumeDataset(args.cache_dir, args.labels_cache, "test", args.max_test_samples, augment=False)
    worker_kw = {"num_workers": args.num_workers, "pin_memory": True,
                 "persistent_workers": args.num_workers > 0,
                 "prefetch_factor": 1 if args.num_workers > 0 else None}
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **worker_kw)
    valid_loader = DataLoader(valid_ds, batch_size=max(1, args.batch_size), shuffle=False, **worker_kw)
    test_loader = (DataLoader(test_ds, batch_size=max(1, args.batch_size), shuffle=False, **worker_kw)
                   if test_ds is not None else None)

    model = load_student(args.checkpoint, args.input_shape, len(label_names), args.warm_start_head,
                         args.feature_layers, args.head_hidden_dim, args.head_dropout,
                         input_channels=args.input_channels).to(device)
    if args.mode == "linear":
        model.requires_grad_(False)
        model.head.requires_grad_(True)
    elif args.mode == "lora":
        n_lora = enable_lora(model)
        model.head.requires_grad_(True)
        print(f"Enabled classification LoRA on {n_lora} attention projections", flush=True)
    else:
        model.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{args.mode}: train={len(train_ds)} valid={len(valid_ds)}; trainable={sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    freqs = np.clip(train_ds.labels[train_ds.rows].mean(0), 1e-4, 1 - 1e-4)
    pos_weight = torch.tensor((1.0 - freqs) / freqs, dtype=torch.float32, device=device)
    head_lr = args.lr or (1e-3 if args.mode == "linear" else 3e-4)
    if args.mode == "linear":
        optimizer = AdamW(trainable, lr=head_lr, weight_decay=args.weight_decay)
    elif args.mode == "lora":
        adapter = [p for name, p in model.named_parameters() if p.requires_grad and "head." not in name]
        optimizer = AdamW([{"params": adapter, "lr": args.encoder_lr}, {"params": model.head.parameters(), "lr": head_lr}], weight_decay=args.weight_decay)
    else:
        encoder = [p for name, p in model.named_parameters() if p.requires_grad and "head." not in name]
        optimizer = AdamW([{"params": encoder, "lr": args.encoder_lr}, {"params": model.head.parameters(), "lr": head_lr}], weight_decay=args.weight_decay)
    updates_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    warmup = max(1, args.warmup_epochs * updates_per_epoch)
    total = max(warmup + 1, args.epochs * updates_per_epoch)
    scheduler = SequentialLR(optimizer,
                             [LinearLR(optimizer, start_factor=1e-3, total_iters=warmup),
                              CosineAnnealingLR(optimizer, T_max=max(1, total - warmup), eta_min=1e-6)],
                             milestones=[warmup])
    start_epoch, global_step, best = 1, 0, 0.0
    resume = out_dir / "last.pt" if args.resume == "auto" else Path(args.resume)
    if args.resume and resume.is_file():
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, global_step, best = state["epoch"] + 1, state["step"], state["best"]
        print(f"Resumed {resume}: epoch={start_epoch-1} best={best:.4f}", flush=True)

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        if args.mode == "linear":
            model.eval()
            model.head.train()
        loss_sum, started = 0.0, time.time()
        for batch_step, (image, label) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}"), 1):
            with autocast("cuda", dtype=torch.bfloat16):
                logits = model(image.to(device, non_blocking=True))
                loss = F.binary_cross_entropy_with_logits(logits, label.to(device, non_blocking=True), pos_weight=pos_weight)
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
            if batch_step % args.grad_accum == 0 or batch_step == len(train_loader):
                nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
            if _STOP:
                save_state(out_dir / "last.pt", model, optimizer, scheduler, epoch - 1, global_step, best, args)
                sys.exit(0)
        metrics = evaluate(model, valid_loader, device, label_names)
        score = float(metrics["mean_auroc"])
        improved = score > best
        best = max(best, score)
        save_state(out_dir / "last.pt", model, optimizer, scheduler, epoch, global_step, best, args, metrics)
        if improved:
            save_state(out_dir / "best.pt", model, optimizer, scheduler, epoch, global_step, best, args, metrics)
            print(format_auroc_table(metrics, title=f"{args.mode} epoch {epoch}"), flush=True)
        print(f"epoch={epoch} loss={loss_sum/len(train_loader):.4f} time={time.time()-started:.0f}s val_auroc={score:.4f} best={best:.4f}", flush=True)
    if test_loader is not None:
        selected = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(selected["model"])
        test_metrics = evaluate(model, test_loader, device, label_names)
        (out_dir / "test.json").write_text(json.dumps(test_metrics, indent=2) + "\n")
        print(f"test mean AUROC={test_metrics['mean_auroc']:.4f}", flush=True)
    print(f"complete: best mean AUROC={best:.4f}", flush=True)


if __name__ == "__main__":
    main()
