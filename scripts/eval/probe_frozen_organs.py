#!/usr/bin/env python3
"""
How much ANATOMY is in a frozen 2D prior's patch tokens, before any CT training?

A linear (logistic) probe maps each frozen patch token to the TotalSegmentator-v2
organ class of the corresponding image patch. No fine-tuning, no adapters: the
backbone is used exactly as pretrained (or randomly initialised, for the control).
Train/test are split by VOLUME, so no patch from a test volume is ever seen.

The mask is resampled to each backbone's own native patch grid (16x16 for
DINOv2 @224/p14, 14x14 for DINOv3 @224/p16, 24x24 for PE @336/p14, ...), so every
encoder is probed at the resolution it actually produces.

Usage:
  python scripts/probe_frozen_organs.py --backbone dinov2_vit_l
  python scripts/probe_frozen_organs.py --backbone dinov2_vit_l --random
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from any2primus.data.mlarray_ct_rate_seg import MLArrayCTRateSegDataset
from any2primus.data.transforms import norm_for_backbone
from any2primus.model.backbone import LoRABackbone

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_frozen_prior import NATIVE_RES  # sibling script (repo convention)


def patch_grid(model: LoRABackbone, img_size: int) -> int:
    ps = model.backbone.patch_embed.patch_size
    ps = ps[0] if isinstance(ps, (tuple, list)) else ps
    return img_size // ps


@torch.no_grad()
def extract(model, loader, device, native_grid: int, eval_grid: int):
    """Patch tokens average-pooled to a COMMON eval_grid, so backbones with
    different patch sizes are scored at the same spatial granularity and hence
    on the same class set. Without this the comparison is meaningless: a coarser
    grid drops small organs below the support threshold, so the macro average is
    taken over an easier class set (measured: 61 classes -> 0.16 macro-F1,
    31 -> 0.35, 28 -> 0.44 — perfectly monotone in class count, not in backbone)."""
    X, Y = [], []
    for x, seg in loader:
        B, S = x.shape[:2]
        x = x.reshape(B * S, *x.shape[2:]).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            _, tok = model(x)                       # (B*S, P, D)
        tok = tok.float()
        if native_grid != eval_grid:
            n, _, d = tok.shape
            tok = tok.reshape(n, native_grid, native_grid, d).permute(0, 3, 1, 2)
            tok = F.adaptive_avg_pool2d(tok, (eval_grid, eval_grid))
            tok = tok.permute(0, 2, 3, 1).reshape(n, eval_grid * eval_grid, d)
        X.append(tok.reshape(-1, tok.shape[-1]).cpu())
        Y.append(seg.reshape(-1).long())            # (B*S*eval_grid^2,)
    return torch.cat(X), torch.cat(Y)


def train_linear_probe(Xtr, ytr, Xte, yte, n_cls, device, epochs=40, lr=1e-3, bs=8192):
    """Plain multinomial logistic regression on standardised frozen features."""
    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True) + 1e-6
    Xtr = ((Xtr - mu) / sd).to(device)
    Xte = ((Xte - mu) / sd).to(device)
    ytr, yte = ytr.to(device), yte.to(device)
    head = torch.nn.Linear(Xtr.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # class-balanced loss: organ classes are wildly imbalanced against background
    cnt = torch.bincount(ytr, minlength=n_cls).float()
    w = torch.where(cnt > 0, 1.0 / cnt.clamp(min=1), torch.zeros_like(cnt))
    w = (w / w[w > 0].mean()).to(device)
    for _ep in range(epochs):
        perm = torch.randperm(len(Xtr), device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(head(Xtr[idx]), ytr[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    with torch.no_grad():
        pred = head(Xte).argmax(1)
    return pred.cpu(), yte.cpu()


def metrics(pred, y, n_cls, min_support=50):
    res = {}
    fg = y > 0
    res["acc_all"] = float((pred == y).float().mean())
    res["acc_foreground"] = float((pred[fg] == y[fg]).float().mean()) if fg.any() else 0.0
    f1s, ious, per_class = [], [], {}
    for c in range(1, n_cls):
        tgt = y == c
        if int(tgt.sum()) < min_support:
            continue
        p = pred == c
        tp = float((p & tgt).sum())
        fp = float((p & ~tgt).sum())
        fn = float((~p & tgt).sum())
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-9)
        iou = tp / max(tp + fp + fn, 1e-9)
        f1s.append(f1)
        ious.append(iou)
        # keep per-class numbers so a common-class-set comparison stays possible post hoc
        per_class[str(c)] = {"f1": f1, "iou": iou, "support": int(tgt.sum())}
    res["macro_f1_fg"] = float(np.mean(f1s)) if f1s else 0.0
    res["macro_iou_fg"] = float(np.mean(ious)) if ious else 0.0
    res["n_classes_scored"] = len(f1s)
    res["per_class"] = per_class
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--checkpoint", default=None,
                    help="optional AnyMC3D CLIP checkpoint whose image-tower LoRA is probed")
    ap.add_argument("--config", default=None,
                    help="optional training YAML; supplies backbone/LoRA/image-size settings")
    ap.add_argument("--checkpoint-prefix", default="image_tower.backbones.0.")
    ap.add_argument("--lora-rank", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-block-indices", default=None,
                    help="comma-separated adapted block indices; default is all blocks")
    ap.add_argument("--lora-patch-embed", action="store_true")
    ap.add_argument("--pooling", default="native")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--mlarray-root", default="data/ct_rate_mlarray")
    ap.add_argument("--n-volumes", type=int, default=60)
    ap.add_argument("--n-slices", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=0.7)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--eval-grid", type=int, default=14,
                    help="common spatial grid every backbone is scored on (0 = native). "
                         "14 is the coarsest native grid in the arm set (DINOv3/MAE @224/p16), "
                         "so no backbone is scored above its own resolution.")
    ap.add_argument("--out", default="outputs/frozen_prior_probe/organ_probe.json")
    args = ap.parse_args()

    if args.config:
        config = yaml.safe_load(Path(args.config).read_text())
        model_config = config["model"]
        dataset_config = config.get("dataset", {})
        args.backbone = model_config.get("backbone_name", args.backbone)
        args.lora_rank = int(model_config.get("lora_rank", args.lora_rank))
        args.lora_alpha = float(model_config.get("lora_alpha", args.lora_alpha))
        configured_indices = model_config.get("lora_block_indices")
        if configured_indices is not None:
            args.lora_block_indices = ",".join(str(value) for value in configured_indices)
        args.lora_patch_embed = bool(
            model_config.get("lora_patch_embed", args.lora_patch_embed)
        )
        args.pooling = model_config.get("pooling", args.pooling)
        if not args.img_size:
            args.img_size = int(dataset_config.get("img_size", 0))

    torch.manual_seed(0)
    np.random.seed(0)
    img_size = args.img_size or NATIVE_RES.get(args.backbone, 224)
    tag = args.tag or f"{args.backbone.replace('/', '_')}{'_random' if args.random else ''}"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    block_indices = (
        [int(value) for value in args.lora_block_indices.split(",")]
        if args.lora_block_indices else None
    )
    model = LoRABackbone(
        args.backbone,
        pretrained=not args.random,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_block_indices=block_indices,
        lora_patch_embed=args.lora_patch_embed,
        img_size=img_size,
        pooling=args.pooling,
    ).to(device).eval()
    if args.checkpoint:
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model", payload)
        sub = {
            key[len(args.checkpoint_prefix):]: value
            for key, value in state.items()
            if key.startswith(args.checkpoint_prefix)
        }
        missing, unexpected = model.load_state_dict(sub, strict=False)
        matched_lora = sum(key.endswith("lora_A") for key in sub)
        if matched_lora == 0:
            raise RuntimeError(
                f"no LoRA tensors matched checkpoint prefix {args.checkpoint_prefix!r}"
            )
        print(
            f"loaded {matched_lora} LoRA adapters; missing={len(missing)} "
            f"unexpected={len(unexpected)}",
            flush=True,
        )
    for p in model.parameters():
        p.requires_grad_(False)
    g = patch_grid(model, img_size)
    eg = args.eval_grid or g
    print(f"[{tag}] img_size={img_size} patch_grid={g}x{g} eval_grid={eg}x{eg}", flush=True)

    ds = MLArrayCTRateSegDataset(
        args.mlarray_root, split="test", num_slices=args.n_slices, img_size=img_size,
        seg_size=eg, augment=False, hu_preset="lung", max_samples=args.n_volumes,
        normalization=norm_for_backbone(args.backbone))
    n_tr = int(args.train_frac * len(ds))
    idx = np.random.default_rng(0).permutation(len(ds))
    tr_ds = torch.utils.data.Subset(ds, idx[:n_tr].tolist())
    te_ds = torch.utils.data.Subset(ds, idx[n_tr:].tolist())

    t0 = time.time()
    Xtr, ytr = extract(model, DataLoader(tr_ds, batch_size=1, num_workers=args.num_workers),
                       device, g, eg)
    Xte, yte = extract(model, DataLoader(te_ds, batch_size=1, num_workers=args.num_workers),
                       device, g, eg)
    print(f"  extracted train={tuple(Xtr.shape)} test={tuple(Xte.shape)} "
          f"({time.time() - t0:.0f}s)", flush=True)

    n_cls = int(max(ytr.max(), yte.max())) + 1
    pred, y = train_linear_probe(Xtr, ytr, Xte, yte, n_cls, device)
    res = metrics(pred, y, n_cls)
    res.update(backbone=args.backbone, random=args.random, img_size=img_size,
               patch_grid=g, eval_grid=eg, n_volumes=len(ds), n_slices=args.n_slices)
    print(f"[{tag}] macro_F1(fg)={res['macro_f1_fg']:.4f}  macro_IoU(fg)={res['macro_iou_fg']:.4f}  "
          f"acc_fg={res['acc_foreground']:.4f}  classes={res['n_classes_scored']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    allres = json.loads(out.read_text()) if out.exists() else {}
    allres[tag] = res
    out.write_text(json.dumps(allres, indent=1))


if __name__ == "__main__":
    main()
