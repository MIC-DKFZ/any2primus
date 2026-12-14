#!/usr/bin/env python3
"""Dense-distill several CLIP teachers into one Primus with routed heads.

The student encoder is shared.  Each teacher gets its own global projection
and its own dense-token adapter, so incompatible teacher geometries are never
averaged together.  Teachers may have different global-embedding dimensions
and different dense-token channel widths (e.g. AnyMC3D's own 512-d CLIP heads
mixed with externally published models' native dims) -- both are read
per-teacher straight from each cache, never assumed to be shared.  All heads
see the same physical 2-mm/160^3 CT input cache.  A teacher whose cache has no
``txt_embs`` (no usable text tower, e.g. SPECTRE today) still trains normally
on its image-embedding target; only its retrieval-R@1 eval metric is skipped.
"""
from __future__ import annotations

import argparse
import math
import random
import signal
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

from any2primus.distill import build_student
from any2primus.utils import compute_retrieval_metrics, format_retrieval_table


_STOP = False


def _request_stop(signum, _frame) -> None:
    global _STOP
    _STOP = True
    print(f"\n[signal {signum}] graceful stop requested — checkpointing after this step.",
          flush=True)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MultiCLIPFeatureDataset(Dataset):
    """One 2-mm volume cache with aligned global/dense targets from N teachers.

    Each teacher keeps its own global-embedding dim and dense-channel width
    (``feature_dims``/``dense_dims``), so ``__getitem__`` returns per-teacher
    lists rather than a single stacked tensor -- use ``multi_teacher_collate``
    to batch them.
    """

    def __init__(
        self,
        volume_cache_dir: str,
        target_cache_dirs: list[str],
        split: str,
        aug_level: int = 0,
    ) -> None:
        self.volume_dir = Path(volume_cache_dir) / split
        self.target_dirs = [Path(path) / split for path in target_cache_dirs]
        self.metas = [
            np.load(Path(path) / f"meta_{split}.npz", allow_pickle=True)
            for path in target_cache_dirs
        ]
        if not self.metas:
            raise ValueError("at least one target cache is required")
        required = {"files", "embs"}
        for path, meta in zip(target_cache_dirs, self.metas):
            missing = required - set(meta.files)
            if missing:
                raise ValueError(f"{path}/meta_{split}.npz is missing {sorted(missing)}")
        files = self.metas[0]["files"]
        for path, meta in zip(target_cache_dirs[1:], self.metas[1:]):
            if not np.array_equal(files, meta["files"]):
                raise ValueError(f"target row order differs in {path}/meta_{split}.npz")
        self.embs = [meta["embs"].astype(np.float32) for meta in self.metas]
        self.feature_dims = [int(embedding.shape[1]) for embedding in self.embs]
        self.txt_embs = [
            meta["txt_embs"].astype(np.float32) if "txt_embs" in meta else None
            for meta in self.metas
        ]
        self.dense_dirs = self.target_dirs
        self.num_teachers = len(target_cache_dirs)
        self.n = len(files)
        self.aug_level = aug_level
        self.index = [
            i for i in range(self.n)
            if (self.volume_dir / f"vol_{i:06d}.npy").exists()
            and all((directory / f"dense_{i:06d}.npy").exists()
                    for directory in self.dense_dirs)
        ]
        if not self.index:
            raise RuntimeError(f"no complete {split} rows found in {self.volume_dir}")
        self.dense_dims = [
            int(np.load(directory / f"dense_{self.index[0]:06d}.npy", mmap_mode="r").shape[-1])
            for directory in self.dense_dirs
        ]
        if split == "valid":
            missing_text = [i for i, value in enumerate(self.txt_embs) if value is None]
            if missing_text:
                print(f"  [note] {split}: teachers at index {missing_text} have no txt_embs; "
                      f"their retrieval-R@1 metric will be skipped during eval", flush=True)
        print(f"  multi-CLIP {split}: {len(self.index)}/{self.n} volumes, "
              f"T={self.num_teachers}, feature_dims={self.feature_dims}, "
              f"dense_dims={self.dense_dims}, aug_level={aug_level}", flush=True)

    def __len__(self) -> int:
        return len(self.index)

    def _augment(
        self, x: torch.Tensor, dense_list: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.aug_level >= 1:
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[2])
                dense_list = [torch.flip(dense, dims=[1]) for dense in dense_list]
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[3])
                dense_list = [torch.flip(dense, dims=[2]) for dense in dense_list]
        if self.aug_level >= 2:
            # x is (1,D,H,W); each teacher's dense is (D,H,W,C) -- one fewer
            # leading axis than x, so the D-flip below targets dim 0, not 1.
            # Intensity perturbations deliberately keep the CLIP targets
            # unchanged.
            if torch.rand(1).item() < 0.5:
                x = torch.flip(x, dims=[1])
                dense_list = [torch.flip(dense, dims=[0]) for dense in dense_list]
            if torch.rand(1).item() < 0.7:
                scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.2
                shift = (torch.rand(1).item() - 0.5) * 0.2
                x = x * scale + shift
            if torch.rand(1).item() < 0.5:
                x = x + torch.randn_like(x) * (torch.rand(1).item() * 0.05)
            if torch.rand(1).item() < 0.3:
                _, depth, height, width = x.shape
                dd, dh, dw = depth // 4, height // 4, width // 4
                z = int(torch.randint(0, max(depth - dd, 1), (1,)).item())
                y = int(torch.randint(0, max(height - dh, 1), (1,)).item())
                xx = int(torch.randint(0, max(width - dw, 1), (1,)).item())
                x = x.clone()
                x[:, z:z + dd, y:y + dh, xx:xx + dw] = 0.0
        return x, dense_list

    def __getitem__(self, position: int):
        index = self.index[position]
        try:
            volume = np.load(self.volume_dir / f"vol_{index:06d}.npy").astype(np.float32)
            dense_list = [
                torch.from_numpy(np.load(directory / f"dense_{index:06d}.npy").astype(np.float32))
                for directory in self.dense_dirs
            ]
        except Exception as error:  # transient/corrupt NFS entries should not lose a job
            print(f"  [warn] bad cached row {index}: {error}; using neighbour", flush=True)
            return self.__getitem__((position + 1) % len(self.index))
        x = torch.from_numpy(volume).unsqueeze(0)
        if self.aug_level:
            x, dense_list = self._augment(x, dense_list)
        global_targets = [torch.from_numpy(values[index]) for values in self.embs]
        return x, global_targets, dense_list


def multi_teacher_collate(batch):
    """Batch (x, [per-teacher global], [per-teacher dense]) samples.

    Each teacher's global/dense tensors are stacked across the batch
    independently of the others, since teachers may have different trailing
    dims and can't be combined into one padded tensor.
    """
    xs, global_lists, dense_lists = zip(*batch)
    x = torch.stack(xs, dim=0)
    num_teachers = len(global_lists[0])
    global_targets = [
        torch.stack([sample[t] for sample in global_lists], dim=0) for t in range(num_teachers)
    ]
    dense_targets = [
        torch.stack([sample[t] for sample in dense_lists], dim=0) for t in range(num_teachers)
    ]
    return x, global_targets, dense_targets


class MultiHeadCLIPDistillWrapper(nn.Module):
    """Shared Primus encoder with independent global and dense output heads."""

    def __init__(
        self,
        student: nn.Module,
        feature_dims: list[int],
        dense_grid_size: int,
        dense_dims: list[int],
        dense_head_depth: int = 1,
    ) -> None:
        super().__init__()
        if not all(hasattr(student, name) for name in
                   ("encode_tokens", "pool_tokens", "token_grid_shape")):
            raise TypeError("multi-head dense distillation requires a spatial-token student")
        if len(feature_dims) != len(dense_dims):
            raise ValueError("feature_dims and dense_dims must list the same number of teachers")
        if dense_head_depth not in (1, 2):
            raise ValueError(f"dense_head_depth must be 1 or 2, got {dense_head_depth}")
        self.student = student
        self.dense_grid_size = dense_grid_size
        self.dense_head_depth = dense_head_depth
        in_features = student.head.in_features
        self.heads = nn.ModuleList(
            nn.Linear(in_features, dim) for dim in feature_dims
        )

        def make_dense_adapter(dim: int) -> nn.Sequential:
            if dense_head_depth == 1:
                return nn.Sequential(nn.LayerNorm(in_features), nn.Linear(in_features, dim))
            hidden = in_features  # 1x bottleneck-input width; matches the student's own embed dim
            return nn.Sequential(
                nn.LayerNorm(in_features),
                nn.Linear(in_features, hidden),
                nn.GELU(),
                nn.Linear(hidden, dim),
            )

        self.dense_adapters = nn.ModuleList(make_dense_adapter(dim) for dim in dense_dims)

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        tokens = self.student.encode_tokens(x)
        features = self.student.pool_tokens(tokens)
        global_predictions = [head(features) for head in self.heads]
        shape = self.student.token_grid_shape
        if tokens.shape[1] != math.prod(shape):
            raise ValueError(f"student returned {tokens.shape[1]} tokens; expected {shape}")
        grid = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], *shape)
        grid = F.adaptive_avg_pool3d(grid, self.dense_grid_size).permute(0, 2, 3, 4, 1)
        dense_predictions = [adapter(grid) for adapter in self.dense_adapters]
        return global_predictions, dense_predictions


class EMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {key: value.detach().clone() for key, value in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for key, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[key].mul_(self.decay).add_(value.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[key].copy_(value)

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)


@torch.no_grad()
def evaluate(model, dataset, loader, device, tags: list[str]) -> dict[str, float]:
    model.eval()
    images = [[] for _ in tags]
    dense_cos_sum = np.zeros(len(tags), dtype=np.float64)
    n_rows = 0
    for x, _global_targets, dense_targets in loader:
        x = x.to(device, non_blocking=True)
        dense_targets = [target.to(device, non_blocking=True) for target in dense_targets]
        with autocast("cuda"):
            global_predictions, dense_predictions = model(x)
        for teacher_index in range(len(tags)):
            images[teacher_index].append(
                F.normalize(global_predictions[teacher_index].float(), dim=-1).cpu()
            )
            prediction = F.layer_norm(
                dense_predictions[teacher_index].float(),
                (dense_predictions[teacher_index].shape[-1],),
            )
            target = F.layer_norm(
                dense_targets[teacher_index].float(), (dense_targets[teacher_index].shape[-1],)
            )
            dense_cos_sum[teacher_index] += (
                F.cosine_similarity(prediction, target, dim=-1).mean().item() * x.shape[0]
            )
        n_rows += x.shape[0]
    metrics: dict[str, float] = {}
    means = []
    for teacher_index, tag in enumerate(tags):
        metrics[f"{tag}/dense_cosine"] = float(dense_cos_sum[teacher_index] / max(n_rows, 1))
        text = dataset.txt_embs[teacher_index]
        if text is None:
            continue  # no usable text tower for this teacher (e.g. SPECTRE) -- dense-only
        text_t = torch.from_numpy(text[dataset.index]).float()
        teacher_metrics = compute_retrieval_metrics(torch.cat(images[teacher_index]), F.normalize(text_t, dim=-1))
        for key, value in teacher_metrics.items():
            if isinstance(value, (int, float)):
                metrics[f"{tag}/{key}"] = float(value)
        means.append(float(teacher_metrics["mean_R@1"]))
    metrics["mean_R@1"] = float(np.mean(means)) if means else float("nan")
    metrics["mean_dense_cosine"] = float(np.mean(dense_cos_sum / max(n_rows, 1)))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--volume-cache-dir", required=True)
    parser.add_argument("--target-cache-dirs", required=True,
                        help="comma-separated precompute_clip cache directories, in head order")
    parser.add_argument("--teacher-tags", required=True,
                        help="comma-separated names in the same order as --target-cache-dirs")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--dense-grid-size", type=int, default=10)
    parser.add_argument("--dense-dim", type=int, default=1024,
                        help="legacy/unused: each teacher's dense channel width is now read "
                             "directly from its cache (dense_{idx}.npy's own last dim), so "
                             "teachers no longer need to share one width. Kept only so existing "
                             "call sites (e.g. p2_07) that still pass this flag keep working.")
    parser.add_argument("--dense-head-depth", type=int, default=1, choices=[1, 2],
                        help="1 = current LayerNorm+Linear dense adapter (default, matches prior "
                             "behavior exactly); 2 = LayerNorm+Linear+GELU+Linear MLP dense "
                             "adapter (hidden width = student embed dim). Global heads are always "
                             "a plain Linear regardless of this flag.")
    parser.add_argument("--dense-loss-weight", type=float, default=0.25)
    parser.add_argument("--dense-reg-weight", type=float, default=0.1)
    parser.add_argument("--feat-mse-weight", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--aug-level", type=int, default=1, choices=[0, 1, 2],
                        help="0=none, 1=aligned H/W flips, 2=flips plus intensity, "
                             "noise, and 3-D cutout")
    parser.add_argument("--init-from", default=None,
                        help="warm-start the full routed model from an existing joint "
                             "checkpoint; a fresh optimizer/schedule is used. Only safe when "
                             "the new run's teacher order/dims/count match the checkpoint's -- "
                             "load_state_dict(strict=False) tolerates missing/extra teachers but "
                             "not a shape mismatch on a teacher present in both.")
    parser.add_argument("--dense-mixup-alpha", type=float, default=0.0,
                        help="if >0, add a dense-target-only mixed view drawn from "
                             "Beta(alpha, alpha), while preserving global supervision "
                             "on the clean view.")
    parser.add_argument("--dense-mix-view-weight", type=float, default=0.5,
                        help="weight of mixed dense loss when --dense-mixup-alpha > 0")
    parser.add_argument("--ckpt-every-steps", type=int, default=1000)
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    cache_dirs = [value for value in args.target_cache_dirs.split(",") if value]
    tags = [value for value in args.teacher_tags.split(",") if value]
    if len(cache_dirs) != len(tags) or len(cache_dirs) < 2:
        parser.error("--target-cache-dirs and --teacher-tags must list the same two or more teachers")
    if len(set(tags)) != len(tags):
        parser.error("--teacher-tags must be unique")
    if args.dense_grid_size <= 0:
        parser.error("--dense-grid-size must be positive")
    if args.dense_mixup_alpha < 0:
        parser.error("--dense-mixup-alpha must be non-negative")
    if not 0.0 <= args.dense_mix_view_weight <= 1.0:
        parser.error("--dense-mix-view-weight must be in [0, 1]")

    _set_seed(args.seed)
    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    torch.backends.cudnn.enabled = False
    device = torch.device("cuda")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_dataset = MultiCLIPFeatureDataset(
        args.volume_cache_dir, cache_dirs, "train", aug_level=args.aug_level
    )
    valid_dataset = MultiCLIPFeatureDataset(args.volume_cache_dir, cache_dirs, "valid")
    if train_dataset.feature_dims != valid_dataset.feature_dims:
        raise ValueError("train and valid global feature dimensions differ")
    if train_dataset.dense_dims != valid_dataset.dense_dims:
        raise ValueError("train and valid dense feature dimensions differ")
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        collate_fn=multi_teacher_collate,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        collate_fn=multi_teacher_collate,
    )
    student = build_student("primus_v3s", input_shape=(160, 160, 160))
    model = MultiHeadCLIPDistillWrapper(
        student, train_dataset.feature_dims, args.dense_grid_size, train_dataset.dense_dims,
        dense_head_depth=args.dense_head_depth,
    ).to(device)
    resume_path = out_dir / "last.pt" if args.resume == "auto" else (
        None if args.resume == "none" else Path(args.resume)
    )
    if args.init_from and not (resume_path is not None and resume_path.exists()):
        initial = torch.load(args.init_from, map_location=device, weights_only=False)
        state = initial.get("model", initial)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(f"Warm-started routed model from {args.init_from}; "
              f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
    print(f"Multi-head CLIP dense distill: tags={tags}, dense_head_depth={args.dense_head_depth}, "
          f"params={sum(parameter.numel() for parameter in model.parameters()) / 1e6:.2f}M, "
          f"train={len(train_dataset)} valid={len(valid_dataset)}, batch={args.batch_size}",
          flush=True)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = len(train_loader)
    warmup = LinearLR(optimizer, start_factor=1e-3, end_factor=1.0,
                      total_iters=max(args.warmup_epochs * steps, 1))
    cosine = CosineAnnealingLR(
        optimizer, T_max=max((args.epochs - args.warmup_epochs) * steps, 1), eta_min=1e-6
    )
    scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[args.warmup_epochs * steps])
    scaler = GradScaler("cuda")
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
    best, start_epoch = float("-inf"), 1
    if resume_path is not None and resume_path.exists():
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        if ema is not None and checkpoint.get("ema") is not None:
            ema.shadow = {key: value.to(device) for key, value in checkpoint["ema"].items()}
        best = float(checkpoint.get("best", best))
        start_epoch = int(checkpoint["epoch"]) + 1
        print(f"Resumed from {resume_path} at epoch {start_epoch - 1}; best={best:.4f}", flush=True)

    def save(epoch: int, metrics: dict, path: Path) -> None:
        torch.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "ema": ema.shadow if ema is not None else None, "best": best,
            "val_metrics": metrics, "teacher_tags": tags, "target_cache_dirs": cache_dirs,
            "volume_cache_dir": args.volume_cache_dir, "feature_dims": train_dataset.feature_dims,
            "dense_grid_size": args.dense_grid_size, "dense_dims": train_dataset.dense_dims,
            "dense_head_depth": args.dense_head_depth,
            "init_from": args.init_from, "dense_mixup_alpha": args.dense_mixup_alpha,
            "dense_mix_view_weight": args.dense_mix_view_weight,
        }, path)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        started = time.time()
        running_loss = running_global = running_dense = 0.0
        for step, (x, global_target, dense_target) in enumerate(tqdm(train_loader, desc=f"E{epoch}", leave=False), 1):
            x = x.to(device, non_blocking=True)
            global_target = [target.to(device, non_blocking=True) for target in global_target]
            dense_target = [target.to(device, non_blocking=True) for target in dense_target]
            mixed_x = mixed_dense_target = None
            if args.dense_mixup_alpha > 0:
                if x.shape[0] < 2:
                    raise ValueError("dense mixup requires batch-size at least 2")
                mix_lambda = float(np.random.beta(args.dense_mixup_alpha, args.dense_mixup_alpha))
                mix_perm = torch.randperm(x.shape[0], device=device)
                mixed_x = x.mul(mix_lambda).add(x[mix_perm], alpha=1.0 - mix_lambda)
                mixed_dense_target = [
                    target.mul(mix_lambda).add(target[mix_perm], alpha=1.0 - mix_lambda)
                    for target in dense_target
                ]
            with autocast("cuda"):
                global_prediction, dense_prediction = model(x)
                global_losses = []
                for prediction, target in zip(global_prediction, global_target):
                    prediction_f, target_f = prediction.float(), target.float()
                    cos = F.cosine_similarity(prediction_f, target_f, dim=-1).mean()
                    mse = ((prediction_f - target_f) ** 2).mean()
                    global_losses.append((1.0 - cos) + args.feat_mse_weight * mse)
                global_loss = torch.stack(global_losses).mean()

                def dense_term(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
                    prediction_f = F.layer_norm(prediction.float(), (prediction.shape[-1],))
                    target_f = F.layer_norm(target.float(), (target.shape[-1],))
                    cos = F.cosine_similarity(prediction_f, target_f, dim=-1).mean()
                    reg = F.smooth_l1_loss(prediction_f, target_f)
                    return (1.0 - cos) + args.dense_reg_weight * reg

                dense_loss = torch.stack([
                    dense_term(prediction, target)
                    for prediction, target in zip(dense_prediction, dense_target)
                ]).mean()
                if args.dense_mixup_alpha > 0:
                    # The global branch always sees the clean image/embedding
                    # pair. Only the spatial target is supervised on the
                    # mixed view, because dense targets are position-aligned
                    # under the same input interpolation.
                    _mixed_global, mixed_dense_prediction = model(mixed_x)
                    mixed_dense_loss = torch.stack([
                        dense_term(prediction, target)
                        for prediction, target in zip(mixed_dense_prediction, mixed_dense_target)
                    ]).mean()
                    dense_loss = ((1.0 - args.dense_mix_view_weight) * dense_loss
                                  + args.dense_mix_view_weight * mixed_dense_loss)
                loss = global_loss + args.dense_loss_weight * dense_loss
            if not torch.isfinite(loss):
                print(f"  [warn] non-finite loss at E{epoch} step {step}; skipping", flush=True)
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            running_loss += loss.item()
            running_global += global_loss.item()
            running_dense += dense_loss.item()
            if step % 50 == 0:
                print(f"  E{epoch} step {step}/{steps} loss={running_loss/step:.4f} "
                      f"global={running_global/step:.4f} dense={running_dense/step:.4f} "
                      f"lr={scheduler.get_last_lr()[0]:.2e}", flush=True)
            if args.ckpt_every_steps and step % args.ckpt_every_steps == 0:
                save(epoch - 1, {}, out_dir / "last.pt")
            if _STOP:
                save(epoch - 1, {}, out_dir / "last.pt")
                print(f"Checkpointed at E{epoch} step {step}; exiting cleanly.", flush=True)
                return
        message = (f"Epoch {epoch:3d} loss={running_loss/max(steps, 1):.4f} "
                   f"global={running_global/max(steps, 1):.4f} "
                   f"dense={running_dense/max(steps, 1):.4f} ({time.time()-started:.0f}s)")
        metrics = {}
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            metrics = evaluate(model, valid_dataset, valid_loader, device, tags)
            selected_model = "raw"
            selected_metrics = metrics
            if ema is not None:
                raw_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
                ema.copy_to(model)
                ema_metrics = evaluate(model, valid_dataset, valid_loader, device, tags)
                if ema_metrics["mean_R@1"] > metrics["mean_R@1"]:
                    selected_model, selected_metrics = "ema", ema_metrics
                else:
                    model.load_state_dict(raw_state)
            message += (f" mean_R@1={selected_metrics['mean_R@1']:.2f} "
                        f"dense_cos={selected_metrics['mean_dense_cosine']:.4f} ({selected_model})")
            print(message, flush=True)
            for tag in tags:
                print(format_retrieval_table(
                    {key.split('/', 1)[1]: value for key, value in selected_metrics.items()
                     if key.startswith(f"{tag}/") and key.split('/', 1)[1] != "dense_cosine"},
                    title=f"{tag} head epoch {epoch}",
                ), flush=True)
            if selected_metrics["mean_R@1"] > best:
                best = selected_metrics["mean_R@1"]
                save(epoch, selected_metrics, out_dir / "best.pt")
                print(f"  ★ new multi-head mean_R@1 {best:.2f} ({selected_model})", flush=True)
            if ema is not None and selected_model == "ema":
                model.load_state_dict(raw_state)
        else:
            print(message, flush=True)
        save(epoch, metrics, out_dir / "last.pt")
    print(f"Completed {args.epochs} epochs; best mean_R@1={best:.2f}", flush=True)


if __name__ == "__main__":
    main()
