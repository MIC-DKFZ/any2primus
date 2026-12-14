#!/usr/bin/env python3
"""Stage 1: Adapt a pretrained 2D slice-wise teacher with CT--report pairs (SigLIP/CLIP).

Supports single-GPU GradCache (for large contrastive batches on a single GPU),
multi-GPU DDP via standard ``torchrun`` (gathered global similarity matrix),
cosine-restart warm-start continuations (``--init-from``), and step-budgeted
data-scaling runs (``training.total_steps`` + ``dataset.nested_train_subset``
for Figure 1a).

Usage:
    # Single GPU or multi-GPU DDP (e.g. 8 or 16 GPUs)
    torchrun --nproc_per_node=4 scripts/train/train_teacher.py \
        --config configs/stage1/dinov2_70ep.yaml \
        --set dataset.root_dir=data/ct_rate_mlarray \
        --set output.dir=runs/stage1_dinov2_70ep

    # 20-epoch cosine-restart continuation (run twice for 70 + 20 + 20 epochs)
    torchrun --nproc_per_node=4 scripts/train/train_teacher.py \
        --config configs/stage1/dinov2_cont20.yaml \
        --init-from runs/stage1_dinov2_70ep/best.pt \
        --set output.dir=runs/stage1_dinov2_cont1
"""

from __future__ import annotations

import argparse
import json
import math
import random
import signal
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import yaml
from torch.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

from any2primus.data import build_clip_ct_rate_loaders
from any2primus.data.transforms import VolumeAugmentor, norm_for_backbone
from any2primus.model import build_clip_model
from any2primus.utils import (
    WandbLogger,
    amp_dtype,
    cleanup_distributed,
    compute_retrieval_metrics,
    distributed_contrastive_loss,
    format_retrieval_table,
    get_world_size,
    init_distributed,
    is_main,
    load_config,
    setup_perf,
)

_STOP = False


def _request_stop(signum, _frame):
    global _STOP
    _STOP = True
    print(f"\n[signal {signum}] graceful stop requested — checkpointing at next step.", flush=True)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Step budget (for dataset-size-independent data-scaling runs, Fig. 1a)
# ---------------------------------------------------------------------------


class _StopTraining(Exception):
    """Raised mid-epoch when the step budget is spent or early stopping fires."""


class StepBudget:
    """Global optimizer-step counter for compute-matched data-scaling studies."""

    def __init__(
        self,
        total_steps: int,
        eval_interval: int,
        patience: int = 0,
        samples_per_step: int = 1,
    ):
        self.total_steps = int(total_steps)
        self.eval_interval = int(eval_interval)
        self.patience = int(patience)
        self.samples_per_step = int(samples_per_step)
        self.step = 0
        self.stale_evals = 0
        self.stop_reason: str | None = None

    @property
    def samples_seen(self) -> int:
        return self.step * self.samples_per_step

    def advance(self) -> None:
        self.step += 1

    def due_for_eval(self) -> bool:
        return self.eval_interval > 0 and self.step % self.eval_interval == 0

    def note_eval(self, improved: bool) -> None:
        self.stale_evals = 0 if improved else self.stale_evals + 1
        if self.patience and self.stale_evals >= self.patience:
            self.stop_reason = (
                f"early stop: no mean_R@1 improvement in {self.stale_evals} evals "
                f"({self.stale_evals * self.eval_interval * self.samples_per_step} samples)"
            )

    def exhausted(self) -> bool:
        if self.stop_reason:
            return True
        if self.step >= self.total_steps:
            self.stop_reason = f"step budget spent ({self.total_steps} steps)"
            return True
        return False

    def state_dict(self) -> dict:
        return {"step": self.step, "stale_evals": self.stale_evals}

    def load_state_dict(self, state: dict) -> None:
        self.step = int(state.get("step", 0))
        self.stale_evals = int(state.get("stale_evals", 0))


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------


def build_loaders(cfg: dict, distributed: bool = False):
    ds = cfg["dataset"]
    t = cfg["training"]
    normalization = ds.get("normalization") or norm_for_backbone(cfg["model"]["backbone_name"])
    return build_clip_ct_rate_loaders(
        mlarray_root=ds["root_dir"],
        batch_size=t["batch_size"],
        num_slices=ds.get("num_slices", 96),
        img_size=ds.get("img_size", 224),
        num_workers=ds.get("num_workers", 8),
        hu_preset=ds.get("hu_preset", "multi"),
        max_train_samples=ds.get("max_train_samples"),
        max_val_samples=ds.get("max_val_samples"),
        text_field=ds.get("text_field", "findings_impression"),
        prefetch_factor=ds.get("prefetch_factor", 2),
        img_augment=ds.get("img_augment", False),
        text_augment=ds.get("text_augment", True),
        distributed=distributed,
        scan_texts=ds.get("scan_texts", True),
        cache_dir=ds.get("file_list_cache_dir"),
        normalization=normalization,
        slice_axis=ds.get("slice_axis", 0),
        nested_train_subset=ds.get("nested_train_subset", False),
    )


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    t = cfg["training"]
    if t.get("total_steps"):
        total_steps = int(t["total_steps"])
        warmup_steps = int(t.get("warmup_steps", 0))
    else:
        total_steps = t["epochs"] * steps_per_epoch
        warmup_steps = t.get("warmup_epochs", 1) * steps_per_epoch
    if warmup_steps > 0:
        warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
        cosine = CosineAnnealingLR(
            optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=1e-6
        )
        return SequentialLR(optimizer, [warmup, cosine], milestones=[warmup_steps])
    return CosineAnnealingLR(optimizer, T_max=max(total_steps, 1), eta_min=1e-6)


# ---------------------------------------------------------------------------
# Training & validation helpers (shared by train_direct_3d_clip.py)
# ---------------------------------------------------------------------------


def _encode(model, x, input_ids, attn, use_amp: bool, amp_dt: torch.dtype = torch.float16):
    with autocast("cuda", dtype=amp_dt, enabled=use_amp):
        img = model.encode_image(x)
        txt = model.encode_text(input_ids, attn)
    return img, txt


def _tokenize_batch(model, texts, device):
    enc = model.text_tower.tokenize(texts)
    return (
        enc["input_ids"].to(device, non_blocking=True),
        enc["attention_mask"].to(device, non_blocking=True),
        None,
    )


def _gradcache_step(
    model,
    buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer,
    scaler: GradScaler,
    use_amp: bool,
    amp_dt: torch.dtype = torch.float16,
) -> tuple[float, bool]:
    """GradCache optimizer step (Gao et al., 2021) with RNG replay for stochastic layers."""
    imgs, txts, rng_states = [], [], []
    with torch.no_grad():
        for x, ids, attn in buf:
            cuda_device = x.device if x.is_cuda else None
            rng_states.append(
                (
                    torch.get_rng_state(),
                    torch.cuda.get_rng_state(cuda_device) if cuda_device is not None else None,
                    cuda_device,
                )
            )
            img, txt = _encode(model, x, ids, attn, use_amp, amp_dt)
            imgs.append(img.float())
            txts.append(txt.float())

    sizes = [x.shape[0] for (x, _, _) in buf]
    img_cat = torch.cat(imgs, dim=0).detach().requires_grad_(True)
    txt_cat = torch.cat(txts, dim=0).detach().requires_grad_(True)

    if get_world_size() > 1:
        loss = distributed_contrastive_loss(model, img_cat, txt_cat)
    else:
        loss = model.compute_loss({"img_emb": img_cat, "txt_emb": txt_cat})["total"]

    scaler.scale(loss).backward()
    img_grads = list(img_cat.grad.split(sizes, dim=0))
    txt_grads = list(txt_cat.grad.split(sizes, dim=0))

    for (x, ids, attn), ig, tg, rng_state in zip(buf, img_grads, txt_grads, rng_states):
        cpu_state, cuda_state, cuda_device = rng_state
        devices = [cuda_device] if cuda_device is not None else []
        with torch.random.fork_rng(devices=devices):
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state(cuda_state, cuda_device)
            img, txt = _encode(model, x, ids, attn, use_amp, amp_dt)
            torch.autograd.backward([img, txt], [ig.to(img.dtype), tg.to(txt.dtype)])

    if get_world_size() > 1:
        for p in model.trainable_parameters():
            if p.grad is None:
                continue
            dist.all_reduce(p.grad)
            p.grad /= get_world_size()

    scale_before = scaler.get_scale()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad()
    scale_held = scaler.get_scale() >= scale_before
    return loss.item(), scale_held


def train_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    cfg: dict,
    epoch: int,
    mid_epoch_save_fn=None,
    ckpt_interval: int = 0,
    augmentor=None,
    grad_cache: bool = False,
    step_log_fn=None,
    budget: StepBudget | None = None,
) -> float:
    t = cfg["training"]
    accum = t.get("grad_accumulation", 1)
    amp_name = t.get("amp_dtype", "fp16" if t.get("mixed_precision", True) else "none")
    amp_dt = amp_dtype(amp_name)
    use_amp = (amp_dt != torch.float32) and (device.type == "cuda")
    log_interval = cfg["output"].get("log_interval", 50)
    model.train()

    loss_sum, loss_cnt, opt_step = 0.0, 0, 0
    optimizer.zero_grad()
    buf: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    n_batches = len(loader)
    t_last = time.time()

    def _running() -> float:
        return loss_sum / max(loss_cnt, 1)

    def _after_opt_step(seen: int) -> None:
        nonlocal t_last
        if budget is not None:
            budget.advance()
        if step_log_fn is not None:
            step_log_fn(
                {
                    "train/step/loss": _running(),
                    "train/step/lr": scheduler.get_last_lr()[0],
                    "train/step/logit_scale": model.logit_scale.detach().clamp(max=math.log(100.0)).exp().item(),
                },
                epoch=epoch,
                step=budget.step if budget is not None else None,
            )
        if opt_step % log_interval == 0 or seen == n_batches:
            now = time.time()
            dt = now - t_last
            t_last = now
            gstep = f" [global {budget.step}/{budget.total_steps}]" if budget else ""
            print(
                f"  Epoch {epoch:3d}  step {opt_step:4d} ({seen}/{n_batches}){gstep}  "
                f"loss={_running():.4f}  lr={scheduler.get_last_lr()[0]:.2e}  ({dt:.1f}s)",
                flush=True,
            )
        if budget is not None and budget.due_for_eval() and mid_epoch_save_fn is not None:
            mid_epoch_save_fn(epoch, opt_step, _running())
            model.train()
            if budget.exhausted():
                raise _StopTraining(budget.stop_reason)
        elif budget is None and ckpt_interval > 0 and opt_step % ckpt_interval == 0 and mid_epoch_save_fn is not None:
            mid_epoch_save_fn(epoch, opt_step, _running())
            model.train()
        if budget is not None and budget.exhausted():
            if mid_epoch_save_fn is not None:
                mid_epoch_save_fn(epoch, opt_step, _running())
            raise _StopTraining(budget.stop_reason)
        if _STOP:
            if mid_epoch_save_fn is not None:
                mid_epoch_save_fn(epoch, opt_step, _running())
            sys.exit(0)

    for seen, (x, texts) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        if augmentor is not None:
            x = augmentor(x)
        input_ids, attn, _ = _tokenize_batch(model, texts, device)

        if grad_cache:
            # Buffer inputs in fp16 on GPU to keep large contrastive groups within VRAM.
            buf.append((x.half() if use_amp else x, input_ids, attn))
            is_boundary = (len(buf) == accum) or (budget is None and seen == n_batches)
            if is_boundary:
                loss_val, stepped = _gradcache_step(model, buf, optimizer, scaler, use_amp, amp_dt)
                buf.clear()
                loss_sum += loss_val
                loss_cnt += 1
                if stepped:
                    scheduler.step()
                opt_step += 1
                _after_opt_step(seen)
            continue

        with autocast("cuda", dtype=amp_dt, enabled=use_amp):
            out = model(x, input_ids, attn)
            loss = model.compute_loss(out)["total"] / accum
        scaler.scale(loss).backward()
        loss_sum += loss.item() * accum
        loss_cnt += 1

        if seen % accum == 0 or seen == n_batches:
            scale_before = scaler.get_scale()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
            if scaler.get_scale() >= scale_before:
                scheduler.step()
            opt_step += 1
            _after_opt_step(seen)

    return _running()


def train_epoch_distributed(
    train_model,
    core_model,
    loader,
    optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    cfg: dict,
    epoch: int,
    world_size: int,
    amp: str,
    mid_epoch_save_fn=None,
    ckpt_interval: int = 0,
    augmentor=None,
    step_log_fn=None,
) -> float:
    t = cfg["training"]
    accum = t.get("grad_accumulation", 1)
    dt = amp_dtype(amp)
    use_amp = (dt != torch.float32) and (device.type == "cuda")
    log_interval = cfg["output"].get("log_interval", 50)
    train_model.train()

    loss_sum, loss_cnt, opt_step = 0.0, 0, 0
    optimizer.zero_grad()
    n_batches = len(loader)
    t_last = time.time()

    def _running() -> float:
        return loss_sum / max(loss_cnt, 1)

    for seen, (x, texts) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        if augmentor is not None:
            x = augmentor(x)
        input_ids, attn, _ = _tokenize_batch(core_model, texts, device)
        is_boundary = (seen % accum == 0) or (seen == n_batches)

        sync_ctx = nullcontext() if is_boundary else train_model.no_sync()
        with sync_ctx:
            with autocast("cuda", dtype=dt, enabled=use_amp):
                out = train_model(x, input_ids, attn)
                loss = distributed_contrastive_loss(train_model, out["img_emb"], out["txt_emb"])
            scaled_loss = loss / accum
            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

        loss_sum += loss.item()
        loss_cnt += 1

        if is_boundary:
            if scaler.is_enabled():
                scale_before = scaler.get_scale()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(core_model.trainable_parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                stepped = scaler.get_scale() >= scale_before
            else:
                nn.utils.clip_grad_norm_(core_model.trainable_parameters(), 1.0)
                optimizer.step()
                stepped = True
            optimizer.zero_grad()
            if stepped:
                scheduler.step()
            opt_step += 1

            if is_main():
                if step_log_fn is not None:
                    step_log_fn(
                        {
                            "train/step/loss": _running(),
                            "train/step/lr": scheduler.get_last_lr()[0],
                            "train/step/negatives": world_size * t["batch_size"],
                        },
                        epoch=epoch,
                    )
                if opt_step % log_interval == 0 or seen == n_batches:
                    now = time.time()
                    print(
                        f"  Epoch {epoch:3d}  step {opt_step:4d} ({seen}/{n_batches})  "
                        f"loss={_running():.4f}  lr={scheduler.get_last_lr()[0]:.2e}  ({now - t_last:.1f}s)",
                        flush=True,
                    )
                    t_last = now

            if ckpt_interval > 0 and opt_step % ckpt_interval == 0 and mid_epoch_save_fn is not None:
                if is_main():
                    mid_epoch_save_fn(epoch, opt_step, _running())
                dist.barrier()
                train_model.train()

            if _STOP:
                if is_main() and mid_epoch_save_fn is not None:
                    mid_epoch_save_fn(epoch, opt_step, _running())
                dist.barrier()
                sys.exit(0)

    return _running()


@torch.no_grad()
def validate(model, loader, device: torch.device) -> dict[str, float]:
    model.eval()
    img_embs, txt_embs = [], []
    for x, texts in tqdm(loader, desc="Validation", leave=False):
        x = x.to(device, non_blocking=True)
        input_ids, attn, _ = _tokenize_batch(model, texts, device)
        img_embs.append(model.encode_image(x).float().cpu())
        txt_embs.append(model.encode_text(input_ids, attn).float().cpu())
    return compute_retrieval_metrics(torch.cat(img_embs, dim=0), torch.cat(txt_embs, dim=0))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to Stage 1 YAML config")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Override YAML keys (a.b=val)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", default=None, help="Checkpoint path or 'auto' (<out-dir>/{last,mid_epoch}.pt)")
    parser.add_argument("--init-from", default=None, help="Warm-start checkpoint for cosine-restart continuation")
    args = parser.parse_args()

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    cfg = load_config(args.config, args.overrides)

    rank, world_size, local_rank = init_distributed()
    distributed = world_size > 1
    device = torch.device(f"cuda:{local_rank}") if distributed else torch.device(args.device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)

    setup_perf(cudnn=cfg["training"].get("cudnn", True), tf32=cfg["training"].get("tf32", True))
    seed = cfg["training"].get("seed")
    if seed is not None:
        _set_seed(int(seed))

    out_dir = Path(cfg["output"]["dir"])
    if is_main():
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.yaml", "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
    wandb_logger = WandbLogger(out_dir=out_dir, config=cfg, enabled=is_main())
    if distributed:
        dist.barrier()

    train_loader, val_loader = build_loaders(cfg, distributed=distributed)
    if is_main():
        print(
            f"CT-RATE Stage 1 | train={len(train_loader.dataset)} val={len(val_loader.dataset)} "
            f"| world_size={world_size}",
            flush=True,
        )

    model = build_clip_model(cfg["model"], img_size=cfg["dataset"]["img_size"]).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location=device, weights_only=False)
        missing, unexpected = model.load_state_dict(ck.get("model", ck), strict=False)
        if is_main():
            print(f"Warm-started from {args.init_from} (missing={len(missing)}, unexpected={len(unexpected)})")

    if is_main():
        print(
            f"Parameters: {model.trainable_parameter_count() / 1e6:.2f}M trainable, "
            f"{model.frozen_parameter_count() / 1e6:.1f}M frozen",
            flush=True,
        )

    t = cfg["training"]
    optimizer = AdamW(
        model.optimizer_parameter_groups(t["lr"], t.get("backbone_lr")),
        lr=t["lr"],
        weight_decay=t["weight_decay"],
    )
    accum = t.get("grad_accumulation", 1)
    steps_per_epoch = (
        math.ceil(len(train_loader) / accum)
        if distributed
        else math.ceil(len(train_loader.dataset) / (t["batch_size"] * accum))
    )
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)

    budget: StepBudget | None = None
    if t.get("total_steps"):
        if distributed:
            raise ValueError("training.total_steps step-budget mode is single-GPU only")
        budget = StepBudget(
            total_steps=int(t["total_steps"]),
            eval_interval=int(cfg["output"].get("eval_interval_steps", 0)),
            patience=int(t.get("early_stop_patience", 0)),
            samples_per_step=int(t["batch_size"] * accum),
        )

    eval_frac = cfg["output"].get("eval_interval_frac", 0.0)
    ckpt_interval = (
        max(1, round(steps_per_epoch * eval_frac))
        if eval_frac > 0
        else cfg["output"].get("checkpoint_interval", 0)
    )

    aug_cfg = t.get("augment")
    augmentor = None
    if aug_cfg:
        augmentor = VolumeAugmentor(
            p_flip_h=aug_cfg.get("p_flip_h", 0.0),
            p_flip_v=aug_cfg.get("p_flip_v", 0.0),
            max_rotation=aug_cfg.get("max_rotation", 10.0),
            scale_range=tuple(aug_cfg.get("scale_range", (0.9, 1.1))),
            noise_std=aug_cfg.get("noise_std", 0.02),
            p_noise=aug_cfg.get("p_noise", 0.5),
        ).to(device)

    amp = t.get("amp_dtype", "fp16" if t.get("mixed_precision", True) else "none")
    grad_cache = bool(t.get("grad_cache", False)) and not distributed
    scaler = GradScaler("cuda", enabled=(amp == "fp16") and device.type == "cuda")

    start_epoch = 1
    best_metric = 0.0
    resume_path = args.resume
    if resume_path == "auto":
        cands = [c for c in (out_dir / "last.pt", out_dir / "mid_epoch.pt") if c.exists()]
        resume_path = str(max(cands, key=lambda c: c.stat().st_mtime)) if cands else None
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        if budget is not None and "budget" in ckpt:
            budget.load_state_dict(ckpt["budget"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", 0.0)
        if is_main():
            print(f"Resumed from {resume_path} (epoch={ckpt['epoch']}, best R@1={best_metric:.2f})")

    train_model = DDP(model, device_ids=[local_rank], find_unused_parameters=False) if distributed else model
    metrics_jsonl = out_dir / "metrics.jsonl"

    def _checkpoint(epoch_tag: int, val_metrics: dict, mid_step: int | None = None) -> bool:
        nonlocal best_metric
        metric = val_metrics["mean_R@1"]
        improved = metric > best_metric
        ckpt = {
            "epoch": epoch_tag,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "val_metrics": val_metrics,
            "best_metric": max(best_metric, metric),
        }
        if budget is not None:
            ckpt["budget"] = budget.state_dict()
        if mid_step is not None:
            ckpt["mid_epoch_step"] = mid_step
            torch.save(ckpt, out_dir / "mid_epoch.pt")
        else:
            torch.save(ckpt, out_dir / "last.pt")
        if improved:
            best_metric = metric
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  * New best mean R@1: {best_metric:.2f}", flush=True)
        record = {
            "epoch": epoch_tag,
            "global_step": budget.step if budget is not None else None,
            "samples_seen": budget.samples_seen if budget is not None else None,
            **val_metrics,
        }
        with open(metrics_jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return improved

    def _save_mid_epoch(epoch: int, step: int, running_loss: float) -> None:
        val_metrics = validate(model, val_loader, device)
        print(format_retrieval_table(val_metrics, title=f"Epoch {epoch} step {step}"))
        improved = _checkpoint(epoch - 1, val_metrics, mid_step=step)
        if budget is not None:
            budget.note_eval(improved)
        model.train()

    max_epochs = 10**6 if budget is not None else t["epochs"]
    try:
        for epoch in range(start_epoch, max_epochs + 1):
            t0 = time.time()
            if distributed:
                train_loader.sampler.set_epoch(epoch)
                train_loss = train_epoch_distributed(
                    train_model,
                    model,
                    train_loader,
                    optimizer,
                    scheduler,
                    scaler,
                    device,
                    cfg,
                    epoch,
                    world_size,
                    amp,
                    mid_epoch_save_fn=_save_mid_epoch,
                    ckpt_interval=ckpt_interval,
                    augmentor=augmentor,
                    step_log_fn=wandb_logger.log_step,
                )
            else:
                train_loss = train_epoch(
                    model,
                    train_loader,
                    optimizer,
                    scheduler,
                    scaler,
                    device,
                    cfg,
                    epoch,
                    mid_epoch_save_fn=_save_mid_epoch,
                    ckpt_interval=ckpt_interval,
                    augmentor=augmentor,
                    grad_cache=grad_cache,
                    step_log_fn=wandb_logger.log_step,
                    budget=budget,
                )

            if budget is None and is_main():
                val_metrics = validate(model, val_loader, device)
                elapsed = time.time() - t0
                print(
                    f"\nEpoch {epoch:3d}  loss={train_loss:.4f}  "
                    f"mean_R@1={val_metrics['mean_R@1']:.2f}  "
                    f"mean_auc={val_metrics['mean_auc']:.4f}  ({elapsed:.0f}s)"
                )
                print(format_retrieval_table(val_metrics, title=f"Epoch {epoch} Retrieval"))
                wandb_logger.log_epoch(
                    {"epoch": epoch, "train/loss": train_loss, "train/lr": scheduler.get_last_lr()[0], "val": val_metrics},
                    epoch=epoch,
                )
                _checkpoint(epoch, val_metrics)
            if distributed:
                dist.barrier()
    except _StopTraining as stop:
        if is_main():
            print(f"\nStopped: {stop}", flush=True)

    if is_main():
        print(f"\nTraining complete. Best mean R@1: {best_metric:.2f} -> {out_dir}/")
    cleanup_distributed()


if __name__ == "__main__":
    main()
