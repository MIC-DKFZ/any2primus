#!/usr/bin/env python3
"""Deterministic CT-RATE transfer learning for released external image towers.

This runner deliberately consumes the compact 1-mm MLArray/Blosc2 mirror.
Every batch is transformed with the released model-specific pipeline from
``scripts/baselines/extract_features.py``; only CT-CLIP's published 0.75-mm
in-plane target requires an upsample from that shared source.  It supports the
same five-epoch, 10k/500 classification matrix as p3: frozen linear head,
rank-8 image-attention LoRA, and image-encoder full fine tuning.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from external_input_cache import InputCache

from extract_features import (
    COLIPRI_PREPROCESSING_ID,
    _GpuMonitor,
    _build_colipri,
    _build_ctclip,
    _colipri_input,
    _ctclip_image_embedding,
    _ctclip_input,
    _load_jolia,
    _load_mla,
    _load_mla_with_affine,
    _load_radfinder,
    _load_spectre,
    _model_dtype,
    _window_mask,
    _windowed_input,
)


CT_RATE_LABELS = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly", "Pericardial effusion",
    "Coronary artery wall calcification", "Hiatal hernia", "Lymphadenopathy", "Emphysema",
    "Atelectasis", "Lung nodule", "Lung opacity", "Pulmonary fibrotic sequela", "Pleural effusion",
    "Mosaic attenuation pattern", "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]
STOP_REQUESTED = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def request_stop(signum, _frame) -> None:
    global STOP_REQUESTED
    STOP_REQUESTED = True
    print(f"received signal {signum}; will checkpoint after the current update", flush=True)


class LoRALinear(nn.Module):
    """Small, dependency-free LoRA wrapper that preserves the released weights."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        factory_kwargs = {"device": base.weight.device, "dtype": base.weight.dtype}
        self.down = nn.Linear(base.in_features, rank, bias=False, **factory_kwargs)
        self.up = nn.Linear(rank, base.out_features, bias=False, **factory_kwargs)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    @property
    def weight(self) -> torch.Tensor:
        """Materialized weight for callers such as MultiheadAttention.

        PyTorch's MultiheadAttention reads ``out_proj.weight`` directly
        instead of invoking the projection module's forward method.
        """
        return self.base.weight + (self.up.weight @ self.down.weight) * self.scale

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # A few released checkpoints contain unregistered attention modules
        # that are left on CPU by the top-level ``to(device)`` call.  LoRA
        # wrapping exposes those modules to the forward path, so migrate this
        # wrapper lazily to the input device before the first adapted pass.
        if self.base.weight.device != x.device:
            self.to(device=x.device)
        return F.linear(x, self.weight, self.bias)


def _selection(items: list[dict], split: str, maximum: int | None, seed: int) -> list[dict]:
    selected = [item for item in items if item["split"] == split]
    if maximum is None or len(selected) <= maximum:
        return selected
    order = np.random.default_rng(seed + {"train": 0, "val": 1, "test": 2}[split]).permutation(len(selected))
    return [selected[int(index)] for index in np.sort(order[:maximum])]


class PreparedVolumeDataset(Dataset):
    """CPU-worker preprocessing from MLArray to each released image input."""

    def __init__(
        self,
        items: list[dict],
        model: str,
        pixdim: tuple[float, float, float] | None = None,
        window: tuple[int, int, int] | None = None,
        jolia_snapshot: str | None = None,
        augment: bool = False,
        input_cache: Path | None = None,
    ):
        self.items, self.model = items, model
        self.pixdim, self.window = pixdim, window
        self.jolia_snapshot, self.augment = jolia_snapshot, augment
        self._jolia_preprocessor = None
        preprocessing_id = COLIPRI_PREPROCESSING_ID if model == "colipri" else None
        self.input_cache = InputCache(input_cache, model, preprocessing_id) if input_cache else None
        if self.input_cache:
            self.input_cache.validate_items(items)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_jolia_preprocessor"] = None
        return state

    def _jolia(self):
        if self._jolia_preprocessor is None:
            if self.jolia_snapshot is None:
                raise RuntimeError("missing Jolia code snapshot")
            sys.path.insert(0, self.jolia_snapshot)
            from preprocessing_jolia import JoliaPreprocessor

            self._jolia_preprocessor = JoliaPreprocessor()
        return self._jolia_preprocessor

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        if self.input_cache:
            prepared = self.input_cache.load(item["filename"])
        else:
            if self.model == "colipri":
                volume, _spacing, affine = _load_mla_with_affine(item["volume_path"])
                prepared = _colipri_input(volume, affine)
            else:
                volume, spacing = _load_mla(item["volume_path"])
            if self.model == "ctclip":
                prepared = _ctclip_input(volume, spacing)
            elif self.model == "colipri":
                pass  # already processed above with the released TorchIO pipeline
            elif self.model == "jolia":
                prepared = self._jolia()(volume, resolution=spacing).unsqueeze(0)
            else:
                if self.pixdim is None or self.window is None:
                    raise RuntimeError(f"missing window preprocessing parameters for {self.model}")
                prepared = _windowed_input(volume, spacing, self.pixdim, self.window)
        return prepared, torch.tensor(item["labels"], dtype=torch.float32), item["filename"]


def collate_prepared(rows):
    inputs, labels, filenames = zip(*rows)
    return list(inputs), torch.stack(labels), list(filenames)


def build_runtime(args: argparse.Namespace, device: torch.device) -> dict:
    if args.model == "ctclip":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for ctclip")
        model = _build_ctclip(args.checkpoint, device)
        return {"model": model, "device": device}
    if args.model == "colipri":
        if args.checkpoint is None:
            raise ValueError("--checkpoint is required for colipri")
        return {"model": _build_colipri(args.checkpoint, device), "device": device}
    if args.model == "jolia":
        identifier = args.hf_model or "raidium/Jolia"
        model, preprocessor, snapshot = _load_jolia(identifier, args.revision, device)
        return {
            "model": model,
            "device": device,
            "jolia_snapshot": snapshot,
            "jolia_preprocessor": preprocessor,
        }
    if args.model == "radfinder":
        model, _ = _load_radfinder(args.hf_model or "lmb-freiburg/radfinder", args.revision, device)
        config = model.config.image_preprocessing
        return {
            "model": model, "device": device,
            "pixdim": tuple(float(value) for value in config.get("pixdim", (0.75, 0.75, 3.0))),
            "window": tuple(int(value) for value in config.get("sliding_window_size", (128, 128, 32))),
        }
    if args.config is None:
        raise ValueError("--config is required for spectre")
    model, config = _load_spectre(args.config, device)
    return {
        "model": model, "device": device,
        "pixdim": tuple(float(value) for value in config["backbone_kwargs"]["pixdim"]),
        "window": tuple(int(value) for value in config["backbone_kwargs"]["sliding_window_size"]),
    }


def forward_features(model_name: str, runtime: dict, prepared: list) -> torch.Tensor:
    model, device = runtime["model"], runtime["device"]
    if model_name in {"ctclip", "colipri", "jolia"}:
        image = torch.cat(prepared).to(device, dtype=_model_dtype(model), non_blocking=True)
        if model_name == "ctclip":
            return _ctclip_image_embedding(model, image)
        if model_name == "colipri":
            return model.encode_image(image, pool=True, project=True, normalize=True)
        return model(image).pooler_output
    patches = torch.cat([entry[0] for entry in prepared]).to(device, dtype=_model_dtype(model), non_blocking=True)
    grid = torch.cat([entry[1] for entry in prepared]).to(device)
    if model_name == "radfinder":
        # RadFinder's retrieval embedding is unnormalized (norm ~4e3) and only
        # used through cosine similarity; unit-normalize it like CT-CLIP/COLIPRI
        # so the linear head is not ill-conditioned.
        return F.normalize(model.encode_image_retrieval(patches, grid), dim=-1)
    output = model.forward_image_only({"image": patches, "image_grid_shape": grid, "window_mask": _window_mask(grid, device)})
    return output.image_embeddings


def replace_image_attention_with_lora(model: nn.Module, rank: int, alpha: float) -> int:
    model.requires_grad_(False)
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "to_q", "to_k", "to_v", "qkv", "proj")
    targets = []
    for name, module in model.named_modules():
        lower = name.lower()
        if isinstance(module, nn.Linear) and name.endswith(suffixes) and "text" not in lower:
            targets.append((name, module))
    if not targets:
        raise RuntimeError("no image-attention linear layers matched generic LoRA targets")
    for name, linear in targets:
        parent_name, attr = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), attr, LoRALinear(linear, rank=rank, alpha=alpha))
    return len(targets)


def image_trainable_only(model: nn.Module) -> None:
    for name, parameter in model.named_parameters():
        parameter.requires_grad_("text" not in name.lower())


def enable_gradient_checkpointing(model: nn.Module) -> int:
    """Enable the checkpointing hooks exposed by released image towers."""
    enabled = 0
    method = getattr(model, "gradient_checkpointing_enable", None)
    if callable(method):
        try:
            method(gradient_checkpointing_kwargs={"use_reentrant": False})
            enabled += 1
        except (NotImplementedError, ValueError):
            pass
    for module in model.modules():
        if hasattr(module, "grad_checkpoint_every"):
            module.grad_checkpoint_every = 1
            enabled += 1
    if not enabled:
        print("gradient checkpointing requested but the model exposes no hook", flush=True)
    return enabled


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, label_names: list[str]) -> dict:
    aucs, aps = {}, {}
    for index, name in enumerate(label_names):
        aucs[name] = float(roc_auc_score(labels[:, index], probabilities[:, index]))
        aps[name] = float(average_precision_score(labels[:, index], probabilities[:, index]))
    return {"per_class_auroc": aucs, "mean_auroc": float(np.mean(list(aucs.values()))), "per_class_auprc": aps, "mean_auprc": float(np.mean(list(aps.values())))}


@torch.no_grad()
def validate(model_name: str, runtime: dict, head: nn.Module, loader: DataLoader,
             label_names: list[str]) -> dict:
    runtime["model"].eval()
    head.eval()
    predictions, labels = [], []
    for prepared, target, _ in tqdm(loader, desc="validation", leave=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = head(forward_features(model_name, runtime, prepared))
        predictions.append(torch.sigmoid(prediction).float().cpu().numpy())
        labels.append(target.numpy())
    return compute_metrics(np.concatenate(labels), np.concatenate(predictions), label_names)


class WandbLogger:
    def __init__(self, args: argparse.Namespace, out_dir: Path):
        self.run = None
        try:
            import wandb

            self.run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                name=args.wandb_name or out_dir.name,
                config=json.loads(json.dumps(vars(args), default=str)),
                mode=args.wandb_mode,
            )
        except Exception as error:
            print(f"W&B unavailable; continuing without remote logging: {error}", flush=True)

    def log(self, payload: dict, step: int) -> None:
        if self.run is not None:
            self.run.log(payload, step=step)

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()


def save_state(path: Path, runtime: dict, head: nn.Module, optimizer, scheduler, epoch: int, step: int, best: float, args) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save({"encoder": runtime["model"].state_dict(), "head": head.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "epoch": epoch, "step": step, "best": best, "args": vars(args)}, temporary)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("ctclip", "colipri", "radfinder", "spectre", "jolia"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=("linear", "lora", "full"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--hf-model")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--model-dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=12)
    parser.add_argument("--prefetch-factor", type=int, default=4)
    parser.add_argument("--input-cache", type=Path, help="validated cache of original-preprocessed model inputs")
    parser.add_argument("--max-train-samples", type=int, default=10000)
    parser.add_argument("--max-valid-samples", type=int, default=500)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--encoder-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-train-steps", type=int, default=0, help="throughput smoke only")
    parser.add_argument("--wandb-project", default="any2primus-ctrate-transfer")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-name", default=None)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=os.environ.get("WANDB_MODE", "online"))
    args = parser.parse_args()

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    payload = json.loads(args.manifest.read_text())
    label_names = list(payload.get("label_names", CT_RATE_LABELS))
    train_items = _selection(payload["items"], "train", args.max_train_samples, args.seed)
    valid_items = _selection(payload["items"], "val", args.max_valid_samples, args.seed)
    test_items = _selection(payload["items"], "test", args.max_test_samples, args.seed)
    if not valid_items:
        valid_items = _selection(payload["items"], "test", args.max_valid_samples, args.seed)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    (out_dir / "selection.json").write_text(json.dumps({"manifest_sha256": payload["manifest_sha256"], "train": [item["filename"] for item in train_items], "valid": [item["filename"] for item in valid_items], "test": [item["filename"] for item in test_items]}, indent=2) + "\n")

    runtime = build_runtime(args, device)
    if args.model_dtype == "bfloat16":
        runtime["model"].to(dtype=torch.bfloat16)
    if args.gradient_checkpointing:
        print(
            f"enabled gradient checkpointing on {enable_gradient_checkpointing(runtime['model'])} modules",
            flush=True,
        )
    batch_defaults = {"ctclip": 1, "colipri": 4, "radfinder": 1, "spectre": 1, "jolia": 16}
    batch_size = args.batch_size or batch_defaults[args.model]
    dataset_kwargs = {"pixdim": runtime.get("pixdim"), "window": runtime.get("window"), "jolia_snapshot": runtime.get("jolia_snapshot"), "input_cache": args.input_cache}
    train_dataset = PreparedVolumeDataset(train_items, args.model, augment=True, **dataset_kwargs)
    valid_dataset = PreparedVolumeDataset(valid_items, args.model, augment=False, **dataset_kwargs)
    test_dataset = PreparedVolumeDataset(test_items, args.model, augment=False, **dataset_kwargs)
    loader_kwargs = {"batch_size": batch_size, "num_workers": args.num_workers, "pin_memory": True, "persistent_workers": args.num_workers > 0, "collate_fn": collate_prepared}
    if args.num_workers:
        loader_kwargs.update({"prefetch_factor": args.prefetch_factor, "multiprocessing_context": "spawn"})
    train_loader = DataLoader(train_dataset, shuffle=True, drop_last=True, **loader_kwargs)
    valid_loader = DataLoader(valid_dataset, shuffle=False, drop_last=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, drop_last=False, **loader_kwargs)

    base = runtime["model"]
    if args.mode == "linear":
        base.requires_grad_(False)
    elif args.mode == "lora":
        count = replace_image_attention_with_lora(base, args.lora_rank, args.lora_alpha)
        print(f"enabled rank-{args.lora_rank} LoRA on {count} image attention linears", flush=True)
    else:
        image_trainable_only(base)

    prepared, _, _ = next(iter(train_loader))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        feature_dim = int(forward_features(args.model, runtime, prepared).shape[-1])
    head = nn.Linear(feature_dim, len(label_names), device=device)
    trainable = [parameter for parameter in list(base.parameters()) + list(head.parameters()) if parameter.requires_grad]
    encoder_parameters = [parameter for parameter in base.parameters() if parameter.requires_grad]
    optimizer = AdamW(
        [{"params": encoder_parameters, "lr": args.encoder_lr}, {"params": head.parameters(), "lr": args.head_lr}],
        weight_decay=args.weight_decay,
    ) if encoder_parameters else AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.weight_decay)
    updates_per_epoch = max(1, math.ceil(len(train_loader) / args.grad_accum))
    warmup = max(1, args.warmup_epochs * updates_per_epoch)
    scheduler = SequentialLR(optimizer, [LinearLR(optimizer, start_factor=1e-3, total_iters=warmup), CosineAnnealingLR(optimizer, T_max=max(1, args.epochs * updates_per_epoch - warmup), eta_min=1e-6)], milestones=[warmup])
    frequencies = np.clip(np.asarray([item["labels"] for item in train_items]).mean(0), 1e-4, 1 - 1e-4)
    pos_weight = torch.as_tensor((1.0 - frequencies) / frequencies, device=device)
    logger, monitor = WandbLogger(args, out_dir), _GpuMonitor(device, float(os.environ.get("GPU_UTIL_INTERVAL", "1")))
    print(f"{args.model}/{args.mode}: train={len(train_dataset)} valid={len(valid_dataset)} batch={batch_size} trainable={sum(parameter.numel() for parameter in trainable) / 1e6:.2f}M", flush=True)
    monitor.start()
    best, global_step, start_epoch = -float("inf"), 0, 1
    resume_path = out_dir / "last.pt"
    if args.resume and resume_path.is_file():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        base.load_state_dict(state["encoder"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        global_step = int(state["step"])
        best = float(state["best"])
        print(
            f"resumed {resume_path}: epoch={start_epoch - 1} step={global_step} best={best:.4f}",
            flush=True,
        )
    optimizer.zero_grad(set_to_none=True)
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            base.train(args.mode != "linear")
            head.train()
            started, loss_sum = time.time(), 0.0
            for batch_step, (prepared, target, _) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}"), 1):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = head(forward_features(args.model, runtime, prepared))
                    loss = F.binary_cross_entropy_with_logits(logits, target.to(device, non_blocking=True), pos_weight=pos_weight)
                (loss / args.grad_accum).backward()
                loss_sum += float(loss.detach())
                if batch_step % args.grad_accum == 0 or batch_step == len(train_loader):
                    nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1
                if batch_step % 20 == 0:
                    logger.log({"train/loss": loss_sum / batch_step, "train/lr": scheduler.get_last_lr()[0], "train/epoch": epoch}, global_step)
                if args.max_train_steps and batch_step >= args.max_train_steps:
                    print(f"throughput smoke: {batch_step} batches in {time.time() - started:.1f}s", flush=True)
                    return
                if STOP_REQUESTED:
                    save_state(out_dir / "last.pt", runtime, head, optimizer, scheduler, epoch - 1, global_step, best, args)
                    return
            metrics = validate(args.model, runtime, head, valid_loader, label_names)
            score = metrics["mean_auroc"]
            save_state(out_dir / "last.pt", runtime, head, optimizer, scheduler, epoch, global_step, max(best, score), args)
            if score > best:
                best = score
                save_state(out_dir / "best.pt", runtime, head, optimizer, scheduler, epoch, global_step, best, args)
            (out_dir / f"epoch_{epoch:02d}.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
            logger.log({"epoch": epoch, "train/loss": loss_sum / len(train_loader), "val/mean_auroc": metrics["mean_auroc"], "val/mean_auprc": metrics["mean_auprc"]}, global_step)
            print(f"epoch={epoch} time={time.time() - started:.1f}s mean_auroc={score:.4f} best={best:.4f}", flush=True)
        best_state = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
        base.load_state_dict(best_state["encoder"])
        head.load_state_dict(best_state["head"])
        test_metrics = validate(args.model, runtime, head, test_loader, label_names)
        (out_dir / "test.json").write_text(json.dumps(test_metrics, indent=2, sort_keys=True) + "\n")
        logger.log({"test/mean_auroc": test_metrics["mean_auroc"], "test/mean_auprc": test_metrics["mean_auprc"]}, global_step)
        print(f"test: mean_auroc={test_metrics['mean_auroc']:.4f} mean_auprc={test_metrics['mean_auprc']:.4f}", flush=True)
    finally:
        monitor.finish()
        logger.finish()


if __name__ == "__main__":
    main()
