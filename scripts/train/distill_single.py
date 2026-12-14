#!/usr/bin/env python3
"""Stage 2: Distill a single Stage 1 2D teacher into a native 3D PrimusV3-S student.

Supports:
  - Global-only distillation (``--dense-loss-weight 0``, Table 7 global 2-mm & Table 2c)
  - Global + dense spatial distillation (``--dense-distill --dense-loss-weight 0.25``,
    Tables 3 & 7 dense 2-mm)
  - Supervised CT-RATE full fine-tuning from a distilled checkpoint
    (``--supervised --init-from <ckpt>``, Table 5 full fine-tuning)

Usage:
    # Single-teacher global + dense distillation (Table 3 & Table 7 dense 2-mm)
    python scripts/train/distill_single.py \
        --cache-dir data/targets/dinov2 \
        --volume-cache-dir data/cache_2mm160 \
        --out-dir runs/stage2_single_dinov2_dense \
        --dense-distill --dense-loss-weight 0.25 --dense-reg-weight 0.1 \
        --epochs 20 --batch-size 4 --lr 3e-4 --weight-decay 1e-4 \
        --warmup-epochs 2 --eval-every 2 --aug-level 1 --ema-decay 0.999 --seed 3407

    # Global-only distillation (Table 7 global 2-mm)
    python scripts/train/distill_single.py \
        --cache-dir data/targets/dinov2 \
        --volume-cache-dir data/cache_2mm160 \
        --out-dir runs/stage2_single_dinov2_global \
        --epochs 20 --batch-size 4 --lr 3e-4 --weight-decay 1e-4 \
        --warmup-epochs 2 --eval-every 2 --aug-level 1 --ema-decay 0.999 --seed 3407
"""

from __future__ import annotations

import argparse
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate import CT_RATE_LABELS
from any2primus.distill import build_student
from any2primus.utils import (
    WandbLogger,
    compute_auroc,
    compute_retrieval_metrics,
    format_auroc_table,
    format_retrieval_table,
)

_STOP = False


def _request_stop(signum, _frame):
    global _STOP
    _STOP = True
    print(f"\n[signal {signum}] graceful stop requested — checkpointing and exiting.", flush=True)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_shape(value: str) -> tuple[int, int, int]:
    parts = tuple(int(p) for p in value.split(","))
    if len(parts) != 3 or any(p <= 0 for p in parts):
        raise argparse.ArgumentTypeError("input-shape must be D,H,W positive integers")
    return parts


class CachedVolumeDataset(Dataset):
    """Shared 2-mm 160^3 volume cache paired with global (+ optional dense) teacher targets."""

    def __init__(
        self,
        cache_dir: str | Path,
        split: str,
        volume_cache_dir: str | Path | None = None,
        aug_level: int = 0,
        return_emb: bool = True,
        return_dense: bool = False,
    ):
        self.target_dir = Path(cache_dir) / split
        self.vol_dir = Path(volume_cache_dir or cache_dir) / split
        meta = np.load(Path(cache_dir) / f"meta_{split}.npz", allow_pickle=True)
        self.files = meta["files"]
        self.labels = (
            meta["labels"].astype(np.float32)
            if "labels" in meta
            else np.zeros((len(self.files), len(CT_RATE_LABELS)), dtype=np.float32)
        )
        self.embs = meta["embs"].astype(np.float32) if (return_emb and "embs" in meta) else None
        self.txt_embs = meta["txt_embs"].astype(np.float32) if "txt_embs" in meta else None
        self.return_emb = return_emb
        self.return_dense = return_dense
        self.aug_level = aug_level
        self.index = [
            i
            for i in range(len(self.files))
            if (self.vol_dir / f"vol_{i:06d}.npy").is_file()
            and (not return_dense or (self.target_dir / f"dense_{i:06d}.npy").is_file())
        ]
        print(
            f"  cached {split}: {len(self.index)}/{len(self.files)} volumes "
            f"(dense={return_dense}, aug_level={aug_level})",
            flush=True,
        )

    def __len__(self) -> int:
        return len(self.index)

    def _augment(self, x: torch.Tensor, dense: torch.Tensor | None):
        if self.aug_level >= 1:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])
                if dense is not None:
                    dense = torch.flip(dense, dims=[1])
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
                if dense is not None:
                    dense = torch.flip(dense, dims=[2])
        return x, dense

    def __getitem__(self, k: int):
        i = self.index[k]
        vol = np.load(self.vol_dir / f"vol_{i:06d}.npy").astype(np.float32)
        x = torch.from_numpy(vol).unsqueeze(0)
        dense = (
            torch.from_numpy(np.load(self.target_dir / f"dense_{i:06d}.npy"))
            if self.return_dense
            else None
        )
        if self.aug_level > 0:
            x, dense = self._augment(x, dense)
        if self.return_emb:
            assert self.embs is not None
            emb = torch.from_numpy(self.embs[i])
            if dense is not None:
                return x, emb, dense, torch.from_numpy(self.labels[i])
            return x, emb, torch.from_numpy(self.labels[i])
        return x, torch.from_numpy(self.labels[i])


class FeatDistillWrapper(nn.Module):
    """PrimusV3-S trunk + global linear projection + optional dense token adapter."""

    def __init__(
        self,
        student: nn.Module,
        feat_dim: int = 512,
        dense_grid_size: int = 0,
        dense_dim: int = 1024,
    ):
        super().__init__()
        self.student = student
        self.proj = nn.Linear(student.head.in_features, feat_dim)
        self.dense_grid_size = dense_grid_size
        if dense_grid_size > 0:
            self.dense_adapter = nn.Sequential(
                nn.LayerNorm(student.head.in_features),
                nn.Linear(student.head.in_features, dense_dim),
            )
        else:
            self.dense_adapter = None

    def forward(self, x: torch.Tensor):
        if self.dense_adapter is None:
            return self.proj(self.student.encode(x))
        tokens = self.student.encode_tokens(x)
        global_pred = self.proj(self.student.pool_tokens(tokens))
        shape = self.student.token_grid_shape
        grid = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], *shape)
        grid = F.adaptive_avg_pool3d(grid, self.dense_grid_size).permute(0, 2, 3, 4, 1)
        dense_pred = self.dense_adapter(grid)
        return global_pred, dense_pred


class EMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)


@torch.no_grad()
def evaluate_retrieval(model: FeatDistillWrapper, val_ds: CachedVolumeDataset, loader: DataLoader, device):
    model.eval()
    img_embs = []
    dense_cos_sum = 0.0
    dense_count = 0
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        with autocast("cuda", enabled=(device.type == "cuda")):
            out = model(x)
            if isinstance(out, tuple):
                z, dense_pred = out
                dense_target = batch[2].to(device, non_blocking=True)
                dp = F.layer_norm(dense_pred.float(), (dense_pred.shape[-1],))
                dt = F.layer_norm(dense_target.float(), (dense_target.shape[-1],))
                dense_cos_sum += F.cosine_similarity(dp, dt, dim=-1).mean().item() * x.shape[0]
                dense_count += x.shape[0]
            else:
                z = out
        img_embs.append(F.normalize(z.float(), dim=-1).cpu())
    img = torch.cat(img_embs, dim=0)
    txt = F.normalize(torch.from_numpy(val_ds.txt_embs[val_ds.index]).float(), dim=-1)
    metrics = compute_retrieval_metrics(img, txt)
    if dense_count:
        metrics["dense_cosine"] = dense_cos_sum / dense_count
    return metrics


@torch.no_grad()
def evaluate_cls(model: nn.Module, loader: DataLoader, device, tta: bool = False) -> dict[str, float]:
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with autocast("cuda", enabled=(device.type == "cuda")):
            prob = torch.sigmoid(model(x)).float()
            if tta:
                prob = 0.5 * (prob + torch.sigmoid(model(torch.flip(x, dims=[4]))).float())
        preds.append(prob.cpu().numpy())
        labels.append(y.numpy())
    return compute_auroc(np.concatenate(labels), np.concatenate(preds), CT_RATE_LABELS)


def _save_distill_ckpt(
    path: Path,
    model: FeatDistillWrapper,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best: float,
    ema: EMA | None = None,
    use_ema: bool = False,
) -> None:
    if use_ema and ema is not None:
        sd = ema.shadow
        student_sd = {k[len("student.") :]: v for k, v in sd.items() if k.startswith("student.")}
        proj_sd = {k[len("proj.") :]: v for k, v in sd.items() if k.startswith("proj.")}
        dense_sd = {k[len("dense_adapter.") :]: v for k, v in sd.items() if k.startswith("dense_adapter.")}
    else:
        student_sd = model.student.state_dict()
        proj_sd = model.proj.state_dict()
        dense_sd = model.dense_adapter.state_dict() if model.dense_adapter is not None else None
    payload = {
        "epoch": epoch,
        "best": best,
        "model": student_sd,
        "proj": proj_sd,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
    }
    if dense_sd:
        payload["dense_adapter"] = dense_sd
    if ema is not None:
        payload["ema"] = ema.shadow
    torch.save(payload, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", required=True, help="Teacher target cache (meta_{split}.npz + optional dense_*.npy)")
    ap.add_argument("--volume-cache-dir", default=None, help="Shared 2-mm 160^3 volume cache (defaults to --cache-dir)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--input-shape", type=_parse_shape, default=(160, 160, 160))
    ap.add_argument("--feat-dim", type=int, default=512)
    ap.add_argument("--feat-mse-weight", type=float, default=1.0)
    ap.add_argument("--dense-distill", action="store_true")
    ap.add_argument("--dense-grid-size", type=int, default=10)
    ap.add_argument("--dense-dim", type=int, default=1024)
    ap.add_argument("--dense-loss-weight", type=float, default=0.25)
    ap.add_argument("--dense-reg-weight", type=float, default=0.1)
    ap.add_argument("--supervised", action="store_true", help="Supervised 18-class CT-RATE fine-tuning (Table 5)")
    ap.add_argument("--init-from", default=None, help="Initialize PrimusV3-S trunk from a distilled checkpoint")
    ap.add_argument("--tta", action="store_true", help="Left-right flip TTA for supervised eval")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--aug-level", type=int, default=1)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--resume", default=None, help="Checkpoint path or 'auto'")
    args = ap.parse_args()

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    _set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wandb_logger = WandbLogger(out_dir=out_dir, config=vars(args), enabled=True)

    train_ds = CachedVolumeDataset(
        args.cache_dir,
        "train",
        volume_cache_dir=args.volume_cache_dir,
        aug_level=args.aug_level,
        return_emb=not args.supervised,
        return_dense=args.dense_distill and not args.supervised,
    )
    val_ds = CachedVolumeDataset(
        args.cache_dir,
        "valid",
        volume_cache_dir=args.volume_cache_dir,
        aug_level=0,
        return_emb=not args.supervised,
        return_dense=args.dense_distill and not args.supervised,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
    )

    student = build_student("primus_v3s", num_classes=len(CT_RATE_LABELS), input_shape=args.input_shape)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck)
        if any(k.startswith("student.") for k in sd):
            sd = {k[len("student.") :]: v for k, v in sd.items() if k.startswith("student.")}
        sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
        missing, unexpected = student.load_state_dict(sd, strict=False)
        print(f"Initialized PrimusV3-S trunk from {args.init_from} (missing={missing}, unexpected={unexpected})")

    if args.supervised:
        model: nn.Module = student.to(device)
    else:
        model = FeatDistillWrapper(
            student,
            feat_dim=args.feat_dim,
            dense_grid_size=args.dense_grid_size if args.dense_distill else 0,
            dense_dim=args.dense_dim,
        ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(len(train_loader), 1)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    scheduler = (
        SequentialLR(
            optimizer,
            [
                LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps),
                CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=1e-6),
            ],
            milestones=[warmup_steps],
        )
        if warmup_steps > 0
        else CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-6)
    )
    scaler = GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None

    start_epoch, best = 1, 0.0
    resume_path = out_dir / "last.pt" if args.resume == "auto" else (Path(args.resume) if args.resume else None)
    if resume_path and resume_path.is_file():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if args.supervised:
            model.load_state_dict(ck["model"])
        else:
            assert isinstance(model, FeatDistillWrapper)
            model.student.load_state_dict(ck["model"])
            model.proj.load_state_dict(ck["proj"])
            if model.dense_adapter is not None and "dense_adapter" in ck:
                model.dense_adapter.load_state_dict(ck["dense_adapter"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])
        if ema is not None and "ema" in ck:
            ema.shadow = ck["ema"]
        start_epoch = ck["epoch"] + 1
        best = ck.get("best", 0.0)
        print(f"Resumed from {resume_path} (epoch={ck['epoch']}, best={best:.4f})", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            optimizer.zero_grad(set_to_none=True)
            if args.supervised:
                x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
                with autocast("cuda", enabled=(device.type == "cuda")):
                    loss = F.binary_cross_entropy_with_logits(model(x), y)
            else:
                x = batch[0].to(device, non_blocking=True)
                emb = batch[1].to(device, non_blocking=True)
                dense_target = batch[2].to(device, non_blocking=True) if args.dense_distill else None
                with autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(x)
                    if args.dense_distill:
                        pred, dense_pred = out
                    else:
                        pred, dense_pred = out, None
                    cos = F.cosine_similarity(pred.float(), emb.float(), dim=-1).mean()
                    mse = F.mse_loss(pred.float(), emb.float())
                    loss = (1.0 - cos) + args.feat_mse_weight * mse
                    if dense_pred is not None and dense_target is not None:
                        dp = F.layer_norm(dense_pred.float(), (dense_pred.shape[-1],))
                        dt = F.layer_norm(dense_target.float(), (dense_target.shape[-1],))
                        d_cos = F.cosine_similarity(dp, dt, dim=-1).mean()
                        d_reg = F.smooth_l1_loss(dp, dt)
                        loss = loss + args.dense_loss_weight * ((1.0 - d_cos) + args.dense_reg_weight * d_reg)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.item()
            if _STOP:
                break

        avg_loss = loss_sum / max(len(train_loader), 1)
        do_eval = (epoch % args.eval_every == 0) or (epoch == args.epochs) or _STOP
        if do_eval:
            if args.supervised:
                raw_m = evaluate_cls(model, val_loader, device, tta=args.tta)
                score, use_ema = raw_m["mean_auroc"], False
                if ema is not None:
                    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(ema.shadow, strict=True)
                    ema_m = evaluate_cls(model, val_loader, device, tta=args.tta)
                    model.load_state_dict(backup, strict=True)
                    if ema_m["mean_auroc"] > score:
                        raw_m, score, use_ema = ema_m, ema_m["mean_auroc"], True
                print(f"Epoch {epoch:2d} | loss={avg_loss:.4f} | val AUROC={score:.4f} ({time.time() - t0:.0f}s)")
                print(format_auroc_table(raw_m, title=f"Epoch {epoch} CT-RATE AUROC"))
                if score > best:
                    best = score
                    torch.save(
                        {"epoch": epoch, "best": best, "model": ema.shadow if use_ema and ema else model.state_dict()},
                        out_dir / "best.pt",
                    )
                torch.save(
                    {
                        "epoch": epoch,
                        "best": best,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "ema": ema.shadow if ema else None,
                    },
                    out_dir / "last.pt",
                )
            else:
                assert isinstance(model, FeatDistillWrapper)
                raw_m = evaluate_retrieval(model, val_ds, val_loader, device)
                score, use_ema = raw_m["mean_R@1"], False
                if ema is not None:
                    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(ema.shadow, strict=True)
                    ema_m = evaluate_retrieval(model, val_ds, val_loader, device)
                    model.load_state_dict(backup, strict=True)
                    if ema_m["mean_R@1"] > score:
                        raw_m, score, use_ema = ema_m, ema_m["mean_R@1"], True
                dc = f" | dense_cos={raw_m['dense_cosine']:.4f}" if "dense_cosine" in raw_m else ""
                print(f"Epoch {epoch:2d} | loss={avg_loss:.4f} | mean_R@1={score:.2f}{dc} ({time.time() - t0:.0f}s)")
                print(format_retrieval_table(raw_m, title=f"Epoch {epoch} Student Retrieval"))
                wandb_logger.log_epoch({"train/loss": avg_loss, "val": raw_m}, epoch=epoch)
                if score > best:
                    best = score
                    _save_distill_ckpt(out_dir / "best.pt", model, optimizer, scheduler, scaler, epoch, best, ema, use_ema)
                _save_distill_ckpt(out_dir / "last.pt", model, optimizer, scheduler, scaler, epoch, best, ema, False)
        if _STOP:
            sys.exit(0)

    print(f"Done. Best metric = {best:.4f} -> {out_dir}/best.pt")


if __name__ == "__main__":
    main()
