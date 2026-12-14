#!/usr/bin/env python3
"""I3D-inflation control: trains ``InflatedViT3DGlobalCLIP`` directly on
CT-RATE CT<->report pairs (Table 2a: inflated 2D weights in 3D).
"why not just inflate the 2D weights" control the cascade needs to answer).

Self-contained (does not reuse train_clip.py's train_epoch/validate, since
this dataset's batch shape -- fixed-size volumes, no per-volume native-H/W
variability -- doesn't match that loader's batching assumptions). Mirrors the
project convention for checkpointing/resume/SIGUSR1-graceful-shutdown used
throughout this repo (e.g. scripts/finetune_ctrate_primus_clip.py).

Usage:
    python scripts/finetune_ctrate_inflated3d_clip.py --config configs/i3d_inflated_direct_clip.yaml
    python scripts/finetune_ctrate_inflated3d_clip.py --config ... --resume auto
"""
from __future__ import annotations

import argparse
import math
import signal
import time
from pathlib import Path

import torch
import yaml
from torch.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from any2primus.data.mlarray_ct_rate_inflated3d import InflatedCTRateVolumeDataset
from any2primus.model.inflated_clip import InflatedViT3DGlobalCLIP
from any2primus.utils import compute_retrieval_metrics, format_retrieval_table, load_config
from any2primus.utils.wandb import WandbLogger


_STOP = False


def _request_stop(signum, _frame):
    global _STOP
    _STOP = True
    print(f"\n[signal {signum}] graceful stop requested -- checkpoint & exit.", flush=True)


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(cfg: dict) -> InflatedViT3DGlobalCLIP:
    m = cfg["model"]
    return InflatedViT3DGlobalCLIP(
        backbone_name=m.get("backbone_name", "dinov2_vit_l"),
        img_size=m.get("img_size", 224),
        depth_size=m.get("depth_size", 112),
        depth_patch=m.get("depth_patch", 14),
        image_pretrained=m.get("image_pretrained", True),
        proj_dim=m.get("proj_dim", 512),
        objective=m.get("objective", "siglip"),
        text_model_name=m.get("text_model_name", "cxr_bert"),
        text_lora_rank=m.get("text_lora_rank", 8),
        text_lora_alpha=m.get("text_lora_alpha", 16.0),
        text_pretrained=m.get("text_pretrained", True),
        text_max_length=m.get("text_max_length", 256),
        text_pool=m.get("text_pool", "auto"),
        grad_checkpointing=m.get("grad_checkpointing", True),
    )


def _collate(batch):
    xs, texts = zip(*batch)
    return torch.stack(xs, 0), list(texts)


def build_loaders(cfg: dict) -> tuple[DataLoader, DataLoader]:
    d = cfg["dataset"]
    common = dict(
        target_spacing=tuple(d.get("target_spacing", (1.5, 1.5, 1.5))),
        crop_shape=tuple(d.get("crop_shape", (112, 224, 224))),
        text_field=d.get("text_field", "findings_impression"),
        cache_dir=d.get("file_list_cache_dir"),
    )
    train_ds = InflatedCTRateVolumeDataset(
        d["root_dir"], split="train", max_samples=d.get("max_train_samples"), **common)
    val_ds = InflatedCTRateVolumeDataset(
        d["root_dir"], split="val", max_samples=d.get("max_val_samples"), dedup_text=True, **common)
    train_loader = DataLoader(
        train_ds, batch_size=d.get("batch_size", 2), shuffle=True,
        num_workers=d.get("num_workers", 8), collate_fn=_collate, drop_last=True,
        persistent_workers=d.get("num_workers", 8) > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=d.get("val_batch_size", 2), shuffle=False,
        num_workers=d.get("num_workers", 8), collate_fn=_collate,
    )
    return train_loader, val_loader


@torch.no_grad()
def validate(model, val_loader, device, amp_dtype) -> dict:
    model.eval()
    img_embs, txt_embs = [], []
    for x, texts in val_loader:
        x = x.to(device, non_blocking=True)
        enc = model.text_tower.tokenize(texts)
        ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        with autocast("cuda", dtype=amp_dtype):
            img_embs.append(model.encode_image(x).float().cpu())
            txt_embs.append(model.encode_text(ids, am).float().cpu())
    model.train()
    return compute_retrieval_metrics(torch.cat(img_embs, 0), torch.cat(txt_embs, 0))


def build_scheduler(optimizer, cfg: dict, steps_per_epoch: int):
    t = cfg["training"]
    epochs, warmup = t["epochs"], t.get("warmup_epochs", 1)
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, warmup * steps_per_epoch)
    warmup_sched = LinearLR(optimizer, start_factor=1e-6, end_factor=1.0, total_iters=warmup_steps)
    cosine_sched = CosineAnnealingLR(optimizer, T_max=max(total_steps - warmup_steps, 1), eta_min=1e-6)
    return SequentialLR(optimizer, [warmup_sched, cosine_sched], milestones=[warmup_steps])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)

    cfg = load_config(args.config, args.overrides)
    device = torch.device(args.device)

    seed = cfg["training"].get("seed")
    if seed is not None:
        _set_seed(int(seed))

    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    wandb_logger = WandbLogger(out_dir=out_dir, config=cfg)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.dump(cfg, f)

    train_loader, val_loader = build_loaders(cfg)
    print(f"Dataset: train={len(train_loader.dataset)} val={len(val_loader.dataset)}", flush=True)

    model = build_model(cfg).to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_tr/1e6:.1f}M trainable / {n_tot/1e6:.1f}M total "
          f"(full-parameter training, nothing frozen -- from-scratch/inflated architecture)", flush=True)

    t = cfg["training"]
    encoder_params = list(model.image_encoder.parameters())
    other_params = [p for n, p in model.named_parameters() if not n.startswith("image_encoder.")]
    optimizer = AdamW(
        [
            {"params": encoder_params, "lr": t.get("encoder_lr", 3e-4)},
            {"params": other_params, "lr": t.get("head_lr", 3e-4)},
        ],
        weight_decay=t.get("weight_decay", 1e-4),
    )
    accum = t.get("grad_accumulation", 1)
    steps_per_epoch = math.ceil(len(train_loader.dataset) / (t["batch_size"] * accum))
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)
    amp_dtype = torch.bfloat16 if t.get("amp_dtype", "bf16") == "bf16" else torch.float16

    resume_path = args.resume
    if resume_path == "auto":
        cands = [c for c in (out_dir / "last.pt", out_dir / "mid_epoch.pt") if c.exists()]
        resume_path = str(max(cands, key=lambda c: c.stat().st_mtime)) if cands else None
        print(f"--resume auto -> {resume_path}" if resume_path else "--resume auto: starting fresh", flush=True)

    start_epoch, start_step, best_metric = 1, 0, 0.0
    if resume_path:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + (0 if "mid_epoch_step" in ckpt else 1)
        start_step = ckpt.get("mid_epoch_step", 0)
        best_metric = ckpt.get("best_metric", 0.0)
        print(f"Resumed from epoch {ckpt['epoch']} step {start_step}, best mean_R@1={best_metric:.2f}",
              flush=True)

    def _checkpoint(epoch_tag: int, val_metrics: dict, mid_step: int | None = None):
        nonlocal best_metric
        metric = val_metrics["mean_R@1"]
        ckpt = {
            "epoch": epoch_tag, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "val_metrics": val_metrics,
            "best_metric": max(best_metric, metric),
        }
        if mid_step is not None:
            ckpt["mid_epoch_step"] = mid_step
            torch.save(ckpt, out_dir / "mid_epoch.pt")
        else:
            torch.save(ckpt, out_dir / "last.pt")
        if metric > best_metric:
            best_metric = metric
            torch.save(ckpt, out_dir / "best.pt")
            print(f"  * New best mean_R@1: {best_metric:.2f}", flush=True)

    eval_frac = cfg["output"].get("eval_interval_frac", 0.25)
    ckpt_interval = max(1, round(steps_per_epoch * eval_frac))

    for epoch in range(start_epoch, t["epochs"] + 1):
        model.train()
        running, n_steps = 0.0, 0
        optimizer.zero_grad()
        t0 = time.time()
        for step, (x, texts) in enumerate(train_loader):
            if epoch == start_epoch and step < start_step:
                continue
            x = x.to(device, non_blocking=True)
            enc = model.text_tower.tokenize(texts)
            ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
            with autocast("cuda", dtype=amp_dtype):
                out = model(x, ids, am)
                loss = model.compute_loss(out)["loss"] / accum
            loss.backward()
            if (step + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
            running += loss.item() * accum
            n_steps += 1
            if step % cfg["output"].get("log_interval", 50) == 0:
                elapsed = time.time() - t0
                print(f"  Epoch {epoch} step {step}/{steps_per_epoch}  "
                      f"loss={running/max(n_steps,1):.4f}  lr={scheduler.get_last_lr()[0]:.2e}  "
                      f"({elapsed:.0f}s)", flush=True)
                wandb_logger.log_step({"train/step/loss": running / max(n_steps, 1),
                                      "train/step/lr": scheduler.get_last_lr()[0]}, epoch=epoch)
            if step > 0 and step % ckpt_interval == 0:
                val_metrics = validate(model, val_loader, device, amp_dtype)
                print(format_retrieval_table(val_metrics, title=f"Epoch {epoch} step {step} (mid-epoch)"))
                _checkpoint(epoch - 1, val_metrics, mid_step=step)
            if _STOP:
                val_metrics = validate(model, val_loader, device, amp_dtype)
                _checkpoint(epoch - 1, val_metrics, mid_step=step)
                print("[signal] checkpointed mid-epoch; exiting 0", flush=True)
                return
        start_step = 0  # only the resumed epoch skips a prefix

        val_metrics = validate(model, val_loader, device, amp_dtype)
        print(f"\nEpoch {epoch:3d}  loss={running/max(n_steps,1):.4f}  "
              f"mean_R@1={val_metrics['mean_R@1']:.2f}  mean_auc={val_metrics['mean_auc']:.4f}")
        print(format_retrieval_table(val_metrics, title=f"Epoch {epoch} Retrieval"))
        wandb_logger.log_epoch({"epoch": epoch, "train/loss": running / max(n_steps, 1),
                                "train/lr": scheduler.get_last_lr()[0], "val": val_metrics}, epoch=epoch)
        _checkpoint(epoch, val_metrics)
        if _STOP:
            print("[signal] checkpointed at epoch end; exiting 0", flush=True)
            return

    print(f"Training complete. Best mean_R@1={best_metric:.2f}", flush=True)


if __name__ == "__main__":
    main()
