#!/usr/bin/env python3
"""Frozen dense probes and full CT-RATE segmentation fine-tuning for Primus."""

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
import yaml
from dynamic_network_architectures.architectures.primus import Primus
from torch.amp import autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from any2primus.distill import build_student
from any2primus.hub import DEFAULT_REPO_ID, PRETRAINED_MODELS, download_pretrained
from any2primus.model import PrimusGlobalCLIP
from any2primus.model.lora import LoRALinear
from any2primus.utils import DiceMeter, format_dice_table
from any2primus.utils.wandb import WandbLogger


class MaskCLIPAttention(nn.Module):
    """COLIPRI attention pooling head (only needed when evaluating --kind colibri)."""

    def __init__(self, embed_dim: int = 768, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.num_heads
        q = self.q_proj(x.mean(dim=1, keepdim=True)).view(b, 1, h, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, h, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, h, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1)
        return self.out_proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(b, 1, d)).squeeze(1)


class ColibriPrimusEncoder(nn.Module):
    """Vision encoder loader for a COLIPRI Primus checkpoint (Table 7 baseline)."""

    def __init__(self, checkpoint: str | Path):
        super().__init__()
        self.backbone = Primus(
            input_channels=1,
            embed_dim=864,
            patch_embed_size=(8, 8, 8),
            num_classes=2,
            eva_depth=16,
            eva_numheads=12,
            input_shape=(160, 160, 160),
            num_register_tokens=0,
            use_rot_pos_emb=True,
            use_abs_pos_embed=False,
            drop_path_rate=0.2,
            init_values=0.1,
            scale_attn_inner=True,
        )
        self.vision_language_projection = nn.Linear(864, 768)
        self.vision_pooling = MaskCLIPAttention(768, num_heads=12)
        ckpt = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
        state = ckpt["network_weights"]
        for mod, prefix in (
            (self.backbone.down_projection, "vision_model.down_projection."),
            (self.backbone.eva, "vision_model.encoder."),
            (self.vision_language_projection, "vision_language_projection."),
            (self.vision_pooling, "vision_pooling."),
        ):
            mod.load_state_dict({k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}, strict=True)

NUM_CLASSES = 118
TARGET_SHAPE = (64, 64, 64)
_STOP = False


def parse_shape(value: str) -> tuple[int, int, int]:
    shape = tuple(int(part) for part in value.split(","))
    if len(shape) != 3 or any(size <= 0 for size in shape):
        raise argparse.ArgumentTypeError("input shape must be D,H,W with positive integers")
    return shape


def request_stop(signum, _frame) -> None:
    global _STOP
    _STOP = True
    print(f"Signal {signum}: checkpoint requested after current step", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SegDataset(Dataset):
    def __init__(self, image_cache: str, mask_cache: str, split: str, kind: str, augment: bool):
        self.image_cache = Path(image_cache)
        self.kind = kind
        self.augment = augment
        meta = np.load(Path(mask_cache) / f"meta_{split}.npz", allow_pickle=True)
        self.rows = meta["source_rows"].astype(np.int64)
        self.masks = np.load(Path(mask_cache) / f"masks_{split}.npy", mmap_mode="r")
        self.split = split
        if len(self.rows) != len(self.masks):
            raise ValueError(f"{split}: {len(self.rows)} image rows != {len(self.masks)} masks")
        self.images = (
            None
            if kind == "distilled"
            else np.load(self.image_cache / f"{split}.npy", mmap_mode="r")
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = int(self.rows[index])
        if self.images is None:
            image = np.load(self.image_cache / self.split / f"vol_{row:06d}.npy").astype(np.float32)
        else:
            image = np.asarray(self.images[row], dtype=np.float32)
        mask = np.asarray(self.masks[index], dtype=np.int64).copy()
        image = torch.from_numpy(image.copy())
        if image.ndim == 3:
            image = image.unsqueeze(0)
        mask = torch.from_numpy(mask)
        if self.augment:
            # Image and semantic target are transformed together.
            for axis in range(3):
                if torch.rand(()) < 0.5:
                    image = torch.flip(image, (axis + 1,))
                    mask = torch.flip(mask, (axis,))
        return image, mask


class DenseEncoder(nn.Module):
    def __init__(
        self,
        kind: str,
        checkpoint: str,
        input_shape: tuple[int, int, int],
        model_config: str | None = None,
        input_channels: int = 1,
    ):
        super().__init__()
        self.model_config = model_config
        self.kind = kind
        if kind == "distilled":
            self.encoder = build_student(
                "primus_v3s", input_channels=input_channels, input_shape=input_shape
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
            state = payload.get("model", payload)
            # Multi-head dense-distillation checkpoints keep the shared encoder
            # under ``student.``; individual checkpoints store it at the root.
            if any(key.startswith("student.") for key in state):
                state = {key[len("student."):]: value for key, value in state.items()
                         if key.startswith("student.")}
            missing, unexpected = self.encoder.load_state_dict(state, strict=False)
            if set(missing) - {"head.weight", "head.bias"} or unexpected:
                raise RuntimeError(
                    f"Incompatible student checkpoint: missing={missing}, unexpected={unexpected}"
                )
            self.channels = self.encoder.embed_dim
            self.grid_shape = tuple(self.encoder.token_grid_shape)
        elif kind == "global_clip":
            if model_config is None:
                raise ValueError("global_clip requires model_config")
            cfg = yaml.safe_load(Path(model_config).read_text())
            m = cfg["model"]
            global_model = PrimusGlobalCLIP(
                input_shape=input_shape, proj_dim=m.get("proj_dim", 512),
                objective=m.get("objective", "siglip"), text_model_name=m.get("text_model_name", "cxr_bert"),
                text_lora_rank=m.get("text_lora_rank", 8), text_lora_alpha=m.get("text_lora_alpha", 16.0),
                text_pretrained=False, text_max_length=m.get("text_max_length", 256), text_pool=m.get("text_pool", "auto"),
                grad_checkpointing=False, vision_lora_rank=m.get("vision_lora_rank", 0),
                vision_lora_alpha=m.get("vision_lora_alpha", 16.0), vision_lora_dropout=m.get("vision_lora_dropout", 0.0),
                vision_lora_targets=m.get("vision_lora_targets", "attention"),
            )
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            global_model.load_state_dict(payload["model"], strict=True)
            self.encoder = global_model.image_encoder
            self.channels = self.encoder.embed_dim
            self.grid_shape = tuple(self.encoder.token_grid_shape)
        else:
            self.encoder = ColibriPrimusEncoder(checkpoint)
            self.channels = 768
            self.grid_shape = (20, 20, 20)
            self.encoder.backbone.up_projection = nn.Identity()
            self.encoder.vision_pooling = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind in ("distilled", "global_clip"):
            tokens = self.encoder.encode_tokens(x)
        else:
            grid = self.encoder.backbone.down_projection(x)
            b, c, d, h, w = grid.shape
            tokens = grid.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c)
            tokens, _ = self.encoder.backbone.eva(tokens)
            if self.kind == "colibri":
                tokens = self.encoder.vision_language_projection(tokens)
        b, _, c = tokens.shape
        return tokens.transpose(1, 2).reshape(b, c, *self.grid_shape)


def conv_block(cin: int, cout: int) -> nn.Sequential:
    groups = min(16, cout)
    return nn.Sequential(
        nn.Conv3d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(groups, cout),
        nn.GELU(),
    )


class FullDecoder(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block1 = conv_block(channels, 256)
        self.block2 = conv_block(256, 128)
        self.block3 = conv_block(128, 64)
        self.out = nn.Conv3d(64, NUM_CLASSES, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = F.interpolate(x, size=(32, 32, 32), mode="trilinear", align_corners=False)
        x = self.block2(x)
        x = F.interpolate(x, size=TARGET_SHAPE, mode="trilinear", align_corners=False)
        return self.out(self.block3(x))


class PrimusSeg(nn.Module):
    def __init__(
        self,
        kind: str,
        checkpoint: str,
        mode: str,
        input_shape: tuple[int, int, int],
        model_config: str | None = None,
        warm_start_probe: str | None = None,
        input_channels: int = 1,
    ):
        super().__init__()
        self.mode = mode
        self.encoder = DenseEncoder(
            kind, checkpoint, input_shape, model_config, input_channels=input_channels
        )
        if mode == "probe":
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            self.decoder = nn.Conv3d(self.encoder.channels, NUM_CLASSES, 1)
        elif mode == "full_probe":
            # Keep the exact 1x1 segmentation head learned by the linear probe,
            # but unfreeze the encoder and head for end-to-end fine-tuning.
            # This isolates the effect of probe initialization from changing
            # the decoder architecture (the regular ``full`` mode uses a
            # larger three-block decoder).
            if not warm_start_probe:
                raise ValueError("full_probe requires --warm-start-probe")
            self.decoder = nn.Conv3d(self.encoder.channels, NUM_CLASSES, 1)
            payload = torch.load(warm_start_probe, map_location="cpu", weights_only=False, mmap=True)
            state = payload.get("model", payload)
            if "decoder.weight" not in state or "decoder.bias" not in state:
                raise RuntimeError(f"Warm-start checkpoint has no linear segmentation decoder: {warm_start_probe}")
            if tuple(state["decoder.weight"].shape) != tuple(self.decoder.weight.shape):
                raise RuntimeError(
                    f"Warm-start decoder shape {tuple(state['decoder.weight'].shape)} does not match "
                    f"student decoder shape {tuple(self.decoder.weight.shape)}"
                )
            self.decoder.load_state_dict({"weight": state["decoder.weight"], "bias": state["decoder.bias"]})
            print(f"Loaded segmentation linear-probe head from {warm_start_probe}", flush=True)
        else:
            if mode == "lora":
                self._enable_encoder_lora(rank=8, alpha=16.0)
            self.decoder = FullDecoder(self.encoder.channels)

    def _enable_encoder_lora(self, rank: int, alpha: float) -> None:
        """Freeze the Primus encoder and adapt EVA attention with LoRA."""
        self.encoder.requires_grad_(False)
        suffixes = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj")
        targets = [
            (name, module)
            for name, module in self.encoder.named_modules()
            if isinstance(module, nn.Linear) and name.endswith(suffixes)
        ]
        if not targets:
            raise RuntimeError("No Primus EVA attention projections found for LoRA")
        for name, linear in targets:
            parent_name, attr = name.rsplit(".", 1)
            parent = self.encoder.get_submodule(parent_name)
            setattr(parent, attr, LoRALinear(linear, rank=rank, alpha=alpha))
        print(f"Enabled segmentation LoRA on {len(targets)} attention projections", flush=True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.mode == "probe":
            self.encoder.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "probe":
            with torch.no_grad():
                features = self.encoder(x)
        else:
            features = self.encoder(x)
        logits = self.decoder(features)
        if self.mode in ("probe", "full_probe"):
            logits = F.interpolate(logits, size=TARGET_SHAPE, mode="trilinear", align_corners=False)
        return logits


def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, float, float]:
    """Dice+CE without allocating a 118-channel one-hot target volume."""
    target = target.clamp_(0, NUM_CLASSES - 1).long()
    ce = F.cross_entropy(logits, target)
    probs = logits.float().softmax(1)
    pred_sum = probs.sum((0, 2, 3, 4))
    flat_target = target.reshape(-1)
    true_prob = probs.gather(1, target.unsqueeze(1)).reshape(-1)
    intersection = torch.zeros(NUM_CLASSES, device=logits.device, dtype=torch.float32)
    intersection.scatter_add_(0, flat_target, true_prob)
    gt_sum = torch.bincount(flat_target, minlength=NUM_CLASSES).float()
    dice = (2 * intersection + 1.0) / (pred_sum + gt_sum + 1.0)
    dice_loss = 1.0 - dice[1:].mean()
    return ce + dice_loss, float(ce.detach()), float(dice_loss.detach())


@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    meter = DiceMeter(NUM_CLASSES)
    for image, mask in tqdm(loader, desc="validation", leave=False):
        with autocast("cuda", dtype=torch.bfloat16):
            logits = model(image.to(device, non_blocking=True))
        meter.update(logits, mask.to(device, non_blocking=True))
    return meter.compute()


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: AdamW,
    scheduler,
    epoch: int,
    step: int,
    best: float,
    args: argparse.Namespace,
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "step": step,
            "best_dice": best,
            "args": vars(args),
        },
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("distilled", "colibri"), default="distilled")
    ap.add_argument("--mode", choices=("probe", "lora", "full", "full_probe"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument(
        "--hf-model",
        choices=tuple(PRETRAINED_MODELS),
        default=None,
        help="download a released Any2Primus vision checkpoint from Hugging Face Hub",
    )
    ap.add_argument("--hf-repo", default=DEFAULT_REPO_ID)
    ap.add_argument("--input-channels", type=int, default=None)
    ap.add_argument("--warm-start-probe", default=None,
                    help="optional linear-probe segmentation checkpoint for mode=full_probe")
    ap.add_argument("--image-cache", required=True)
    ap.add_argument("--mask-cache", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--encoder-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--max-train-steps", type=int, default=0)
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--input-shape", type=parse_shape, default=None)
    args = ap.parse_args()

    if args.hf_model:
        assets = download_pretrained(args.hf_model, with_text=False, repo_id=args.hf_repo)
        args.checkpoint = str(assets["checkpoint"])
        args.kind = "distilled"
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

    signal.signal(signal.SIGUSR1, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    seed_everything(args.seed)
    device = torch.device("cuda")
    torch.backends.cudnn.enabled = True
    # Avoid the >40 GiB temporary workspace selected for the distilled probe stem.
    torch.backends.cudnn.benchmark = not (args.kind == "distilled" and args.mode == "probe")
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wandb_logger = WandbLogger(out_dir=out_dir, config=vars(args))
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2) + "\n")

    train_ds = SegDataset(args.image_cache, args.mask_cache, "train", args.kind, augment=True)
    valid_ds = SegDataset(args.image_cache, args.mask_cache, "valid", args.kind, augment=False)
    loader_kw = {
        "num_workers": args.num_workers,
        "pin_memory": True,
        "persistent_workers": args.num_workers > 0,
        "prefetch_factor": 1 if args.num_workers > 0 else None,
    }
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kw
    )
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, **loader_kw)
    model = PrimusSeg(
        args.kind, args.checkpoint, args.mode, args.input_shape,
        warm_start_probe=args.warm_start_probe,
        input_channels=args.input_channels,
    ).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(
        f"{args.kind}/{args.mode}: train={len(train_ds)} valid={len(valid_ds)}; "
        f"parameters={n_train / 1e6:.2f}M trainable/{n_all / 1e6:.2f}M total",
        flush=True,
    )

    head_lr = args.lr or (1e-3 if args.mode == "probe" else 3e-4)
    if args.mode in ("lora", "full", "full_probe"):
        enc = [p for p in model.encoder.parameters() if p.requires_grad]
        dec = [p for p in model.decoder.parameters() if p.requires_grad]
        optimizer = AdamW(
            [{"params": enc, "lr": args.encoder_lr}, {"params": dec, "lr": head_lr}],
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = AdamW(trainable, lr=head_lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    warmup = max(1, args.warmup_epochs * updates_per_epoch)
    total = max(warmup + 1, args.epochs * updates_per_epoch)
    scheduler = SequentialLR(
        optimizer,
        [
            LinearLR(optimizer, start_factor=1e-3, total_iters=warmup),
            CosineAnnealingLR(optimizer, T_max=max(1, total - warmup), eta_min=1e-6),
        ],
        milestones=[warmup],
    )

    start_epoch, global_step, best = 1, 0, 0.0
    resume = out_dir / "last.pt" if args.resume == "auto" else Path(args.resume)
    if args.resume and resume.is_file():
        state = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, global_step, best = state["epoch"] + 1, state["step"], state["best_dice"]
        print(
            f"Resumed {resume}: epoch={start_epoch - 1} step={global_step} best={best:.4f}",
            flush=True,
        )

    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        started = time.time()
        for batch_step, (image, mask) in enumerate(tqdm(train_loader, desc=f"epoch {epoch}"), 1):
            image = image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            with autocast("cuda", dtype=torch.bfloat16):
                logits = model(image)
                loss, ce, dice_loss = dice_ce_loss(logits, mask)
            (loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
            if batch_step % args.grad_accum == 0 or batch_step == len(train_loader):
                nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                if batch_step % 20 == 0:
                    wandb_logger.log_step({"train/step/loss": loss_sum / batch_step, "train/step/ce": float(ce), "train/step/dice": float(dice_loss), "train/step/lr": scheduler.get_last_lr()[0]}, epoch=epoch)
                global_step += 1
            if batch_step % 20 == 0:
                peak = torch.cuda.max_memory_allocated() / 2**30
                print(
                    f"step={batch_step}/{len(train_loader)} loss={loss_sum / batch_step:.4f} "
                    f"ce={ce:.4f} dice_loss={dice_loss:.4f} peak_gpu={peak:.1f}GiB",
                    flush=True,
                )
            if args.max_train_steps and batch_step >= args.max_train_steps:
                print(
                    f"Benchmark complete: {batch_step} batches in {time.time() - started:.1f}s; "
                    f"peak allocated={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB",
                    flush=True,
                )
                return
            if _STOP:
                save_checkpoint(
                    out_dir / "last.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch - 1,
                    global_step,
                    best,
                    args,
                )
                sys.exit(0)
        if args.skip_validation:
            metrics = {"mean_fg_dice": 0.0}
        else:
            metrics = validate(model, valid_loader, device)
            print(format_dice_table(metrics, title=f"Epoch {epoch}"), flush=True)
        score = float(metrics["mean_fg_dice"])
        improved = score > best
        best = max(best, score)
        save_checkpoint(
            out_dir / "last.pt", model, optimizer, scheduler, epoch, global_step, best, args
        )
        if improved:
            save_checkpoint(
                out_dir / "best.pt", model, optimizer, scheduler, epoch, global_step, best, args
            )
        print(
            f"epoch={epoch} time={time.time() - started:.0f}s score={score:.4f} best={best:.4f}",
            flush=True,
        )
        wandb_logger.log_epoch({"epoch": epoch, "train/loss": loss_sum / len(train_loader), "train/lr": scheduler.get_last_lr()[0], "val": metrics}, epoch=epoch)


if __name__ == "__main__":
    main()
