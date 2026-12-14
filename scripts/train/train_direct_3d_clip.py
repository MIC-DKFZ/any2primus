#!/usr/bin/env python3
"""Table 2a: Direct 3D PrimusV3-S CLIP control (no 2D teacher / no distillation).

Trains a randomly initialized PrimusV3-S (73.5M params) and CXR-BERT + LoRA
text tower directly on 2-mm 160^3 CT--report pairs via SigLIP loss. Supports:
  - Standard batch=8 control (``configs/ablations/direct3d_n8.yaml``)
  - Batch=512 GradCache + cross-rank all-gather (``configs/ablations/direct3d_n512.yaml``)
  - Regularized batch=512 with weight decay 0.05 + laterality-safe 3D & report
    augmentation (``configs/ablations/direct3d_n512_reg.yaml``)

Usage:
    # Single-GPU or multi-GPU (e.g. 4 or 16 GPUs with torchrun)
    torchrun --nproc_per_node=4 scripts/train/train_direct_3d_clip.py \
        --config configs/ablations/direct3d_n512_reg.yaml \
        --set dataset.cache_dir=data/cache_2mm160 \
        --set output.dir=runs/direct3d_n512_reg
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
import torch.nn.functional as F
import yaml
from torch.amp import GradScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset, DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_teacher as _tt

from any2primus.data.mlarray_ct_rate_report import _augment_text
from any2primus.model import PrimusGlobalCLIP
from any2primus.utils import (
    WandbLogger,
    cleanup_distributed,
    format_retrieval_table,
    get_world_size,
    init_distributed,
    is_main,
    load_config,
)


def _request_stop(signum, _frame):
    _tt._STOP = True
    print(f"\n[signal {signum}] graceful stop requested -- checkpoint & exit.", flush=True)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CTRateCachedReportDataset(Dataset):
    """2-mm 160^3 cached CT volumes paired with ``reports_{split}.json``."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        max_samples: int | None = None,
        text_augment: bool = False,
    ):
        self.root = Path(cache_dir)
        self.split = split
        self.text_augment = text_augment and split == "train"
        meta = np.load(self.root / f"meta_{split}.npz", allow_pickle=True)
        n = len(meta["files"])
        reports_path = self.root / f"reports_{split}.json"
        if not reports_path.exists():
            raise FileNotFoundError(
                f"{reports_path} is missing — run scripts/data/attach_reports_to_cache.py first"
            )
        reports = json.loads(reports_path.read_text(encoding="utf-8"))
        if len(reports) != n:
            raise ValueError(f"{reports_path} has {len(reports)} rows, expected {n}")
        self.index = [
            i for i in range(n)
            if reports[i].strip() and (self.root / split / f"vol_{i:06d}.npy").is_file()
        ]
        if max_samples is not None and max_samples < len(self.index):
            self.index = self.index[:max_samples]
        self.reports = reports
        print(f"Direct 3D cache {split}: {len(self.index)}/{n} usable rows", flush=True)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, row: int) -> tuple[torch.Tensor, str]:
        i = self.index[row]
        x = np.load(self.root / self.split / f"vol_{i:06d}.npy").astype(np.float32)
        text = self.reports[i]
        if self.text_augment:
            text = _augment_text(text, np.random.default_rng())
        return torch.from_numpy(x).unsqueeze(0), text


class SafeVolumeAugmentor3D:
    """Laterality-safe 3D rotation, scale, shift, intensity gain/offset, and noise (no flips)."""

    def __init__(
        self,
        max_rot_deg: float = 10.0,
        scale: tuple[float, float] = (0.9, 1.1),
        max_shift: float = 0.1,
        gain: tuple[float, float] = (0.9, 1.1),
        offset_std: float = 0.05,
        noise_std: float = 0.02,
        p_noise: float = 0.5,
    ):
        self.max_rot = math.radians(max_rot_deg)
        self.scale = scale
        self.max_shift = max_shift
        self.gain = gain
        self.offset_std = offset_std
        self.noise_std = noise_std
        self.p_noise = p_noise

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        b, dev = x.shape[0], x.device
        ang = (torch.rand(b, 3, device=dev) * 2 - 1) * self.max_rot
        cx, cy, cz = torch.cos(ang).unbind(1)
        sx, sy, sz = torch.sin(ang).unbind(1)
        one, zero = torch.ones_like(cx), torch.zeros_like(cx)
        rx = torch.stack([one, zero, zero, zero, cx, -sx, zero, sx, cx], 1).view(b, 3, 3)
        ry = torch.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).view(b, 3, 3)
        rz = torch.stack([cz, -sz, zero, sz, cz, zero, zero, zero, one], 1).view(b, 3, 3)
        s = torch.empty(b, 1, 1, device=dev).uniform_(*self.scale)
        theta = torch.cat([rz @ ry @ rx / s, (torch.rand(b, 3, 1, device=dev) * 2 - 1) * self.max_shift], 2)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x + 1, grid, mode="bilinear", padding_mode="zeros", align_corners=False) - 1
        g = torch.empty(b, 1, 1, 1, 1, device=dev).uniform_(*self.gain)
        x = x * g + torch.randn(b, 1, 1, 1, 1, device=dev) * self.offset_std
        noisy = (torch.rand(b, 1, 1, 1, 1, device=dev) < self.p_noise).float()
        x = x + noisy * torch.randn_like(x) * self.noise_std
        return x.clamp_(-1, 1)


def _collate(batch: list[tuple[torch.Tensor, str]]):
    return torch.stack([b[0] for b in batch], dim=0), [b[1] for b in batch]


def build_loaders(cfg: dict):
    ds = cfg["dataset"]
    t = cfg["training"]
    train_ds = CTRateCachedReportDataset(
        ds["cache_dir"], "train", max_samples=ds.get("max_train_samples"), text_augment=ds.get("text_augment", False)
    )
    val_ds = CTRateCachedReportDataset(ds["cache_dir"], "valid", max_samples=ds.get("max_val_samples"))
    sampler = DistributedSampler(train_ds, shuffle=True, drop_last=True) if get_world_size() > 1 else None
    num_workers = ds.get("num_workers", 8)
    train_loader = DataLoader(
        train_ds,
        batch_size=t["batch_size"],
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_collate,
        persistent_workers=num_workers > 0,
        prefetch_factor=ds.get("prefetch_factor", 2) if num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=t.get("val_batch_size", t["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=_collate,
        persistent_workers=num_workers > 0,
        prefetch_factor=ds.get("prefetch_factor", 2) if num_workers > 0 else None,
    )
    return train_loader, val_loader


def build_model(cfg: dict, device: torch.device) -> PrimusGlobalCLIP:
    m = cfg["model"]
    input_shape = tuple(cfg["dataset"].get("input_shape", (160, 160, 160)))
    model = PrimusGlobalCLIP(
        input_shape=input_shape,
        proj_dim=m.get("proj_dim", 512),
        objective=m.get("objective", "siglip"),
        text_model_name=m.get("text_model_name", "cxr_bert"),
        text_lora_rank=m.get("text_lora_rank", 8),
        text_lora_alpha=m.get("text_lora_alpha", 16.0),
        text_pretrained=m.get("text_pretrained", True),
        text_max_length=m.get("text_max_length", 256),
        text_pool=m.get("text_pool", "auto"),
        grad_checkpointing=m.get("grad_checkpointing", True),
        vision_lora_rank=m.get("vision_lora_rank", 0),
    )
    return model.to(device)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", default=None, help="Checkpoint path or 'auto'")
    args = ap.parse_args()

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    cfg = load_config(args.config, args.overrides)
    rank, world_size, local_rank = init_distributed()
    distributed = world_size > 1
    device = torch.device(f"cuda:{local_rank}") if distributed else torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    _set_seed(int(cfg["training"].get("seed", 20260812)) + rank)
    out_dir = Path(cfg["output"]["dir"])
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    wandb_logger = WandbLogger(out_dir=out_dir, config=cfg, enabled=is_main())

    train_loader, val_loader = build_loaders(cfg)
    model = build_model(cfg, device)

    t = cfg["training"]
    encoder_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("image_encoder."):
            encoder_params.append(p)
        else:
            head_params.append(p)
    optimizer = AdamW(
        [
            {"params": encoder_params, "lr": t["encoder_lr"]},
            {"params": head_params, "lr": t["head_lr"]},
        ],
        weight_decay=t.get("weight_decay", 1e-4),
    )
    accum = t.get("grad_accumulation", 1)
    steps_per_epoch = math.ceil(len(train_loader) / accum)
    scheduler = _tt.build_scheduler(optimizer, cfg, steps_per_epoch)

    grad_cache = bool(t.get("grad_cache", False))
    if distributed and not grad_cache:
        raise RuntimeError("Multi-GPU direct 3D training uses GradCache + cross-rank all-gather (set grad_cache: true)")

    amp_name = t.get("amp_dtype", "fp16" if t.get("mixed_precision", True) else "none")
    scaler = GradScaler("cuda", enabled=(amp_name == "fp16") and device.type == "cuda")
    augmentor = SafeVolumeAugmentor3D() if t.get("augment_3d", False) else None

    start_epoch, best_metric = 1, 0.0
    resume_path = args.resume
    if resume_path == "auto":
        cands = [c for c in (out_dir / "last.pt", out_dir / "mid_epoch.pt") if c.exists()]
        resume_path = str(max(cands, key=lambda c: c.stat().st_mtime)) if cands else None
    if resume_path:
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        start_epoch = ck["epoch"] + 1
        best_metric = ck.get("best_metric", 0.0)
        if is_main():
            print(f"Resumed from {resume_path} (epoch={ck['epoch']}, best R@1={best_metric:.2f})", flush=True)

    eval_frac = cfg["output"].get("eval_interval_frac", 0.0)
    ckpt_interval = max(1, round(steps_per_epoch * eval_frac)) if eval_frac > 0 else 0

    def _checkpoint(epoch_tag: int, val_metrics: dict, mid_step: int | None = None):
        nonlocal best_metric
        metric = val_metrics["mean_R@1"]
        ck = {
            "epoch": epoch_tag,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "val_metrics": val_metrics,
            "best_metric": max(best_metric, metric),
        }
        if mid_step is not None:
            ck["mid_epoch_step"] = mid_step
            torch.save(ck, out_dir / "mid_epoch.pt")
        else:
            torch.save(ck, out_dir / "last.pt")
        if metric > best_metric:
            best_metric = metric
            torch.save(ck, out_dir / "best.pt")
            print(f"  * New best mean R@1: {best_metric:.2f}", flush=True)

    def _save_mid(epoch: int, step: int, running_loss: float):
        if is_main():
            val_metrics = _tt.validate(model, val_loader, device)
            print(format_retrieval_table(val_metrics, title=f"Epoch {epoch} step {step}"))
            _checkpoint(epoch - 1, val_metrics, mid_step=step)
        if distributed:
            torch.distributed.barrier()

    for epoch in range(start_epoch, t["epochs"] + 1):
        t0 = time.time()
        if train_loader.sampler is not None:
            train_loader.sampler.set_epoch(epoch)
        train_loss = _tt.train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            scaler,
            device,
            cfg,
            epoch,
            mid_epoch_save_fn=_save_mid,
            ckpt_interval=ckpt_interval,
            augmentor=augmentor,
            grad_cache=grad_cache,
            step_log_fn=wandb_logger.log_step if is_main() else None,
        )
        if is_main():
            val_metrics = _tt.validate(model, val_loader, device)
            print(
                f"\nEpoch {epoch:3d}  loss={train_loss:.4f}  mean_R@1={val_metrics['mean_R@1']:.2f}  "
                f"mean_auc={val_metrics['mean_auc']:.4f}  ({time.time() - t0:.0f}s)"
            )
            print(format_retrieval_table(val_metrics, title=f"Epoch {epoch} Retrieval"))
            _checkpoint(epoch, val_metrics)
        if distributed:
            torch.distributed.barrier()

    if is_main():
        print(f"\nDirect 3D CLIP complete. Best mean R@1: {best_metric:.2f}")
    cleanup_distributed()


if __name__ == "__main__":
    main()
