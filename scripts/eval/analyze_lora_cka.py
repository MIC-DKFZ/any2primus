#!/usr/bin/env python3
"""
Does CT adaptation change the FUNCTION as little as it changes the weights?

`analyze_lora_shift.py` shows the LoRA update moves the image tower ~12% in
Frobenius norm and concentrates its energy in ~2 directions. That is a statement
about weights. This script measures the complementary thing: linear CKA between
the pristine pretrained backbone and the CT-adapted one, layer by layer, on real
CT slices. CKA ~ 1.0 means the adapted layer computes essentially the same
representation; a drop localises where the adaptation actually bites.

Usage:
  python scripts/analyze_lora_cka.py --checkpoint <clip_ckpt.pt>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from any2primus.data.mlarray_ct_rate import MLArrayCTRateDataset
from any2primus.data.transforms import norm_for_backbone
from any2primus.model.backbone import LoRABackbone


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two (N, D) representation matrices (column-centred)."""
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    xty = np.linalg.norm(Y.T @ X, "fro") ** 2
    xx = np.linalg.norm(X.T @ X, "fro")
    yy = np.linalg.norm(Y.T @ Y, "fro")
    return float(xty / (xx * yy + 1e-12))


@torch.no_grad()
def block_features(model, loader, device, max_slices: int):
    """Per-block representations: mean over tokens, one row per slice."""
    feats: dict[int, list] = {}
    handles = []

    def mk(i):
        def hook(_m, _inp, out):
            o = out[0] if isinstance(out, tuple) else out
            feats.setdefault(i, []).append(o.float().mean(1).cpu())

        return hook

    for i, blk in enumerate(model.backbone.blocks):
        handles.append(blk.register_forward_hook(mk(i)))

    n = 0
    for x, _ in loader:
        B, S = x.shape[:2]
        x = x.reshape(B * S, *x.shape[2:]).to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
            model(x)
        n += B * S
        if n >= max_slices:
            break
    for h in handles:
        h.remove()
    return {i: torch.cat(v).numpy() for i, v in feats.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--backbone", default="dinov2_vit_l")
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--lora-block-indices", default=None,
                    help="comma-separated adapted blocks; default is every block")
    ap.add_argument("--lora-patch-embed", action="store_true")
    ap.add_argument("--prefix", default="image_tower.backbones.0.")
    ap.add_argument("--mlarray-root", default="data/ct_rate_mlarray")
    ap.add_argument("--n-volumes", type=int, default=48)
    ap.add_argument("--n-slices", type=int, default=16)
    ap.add_argument("--max-slices", type=int, default=768)
    ap.add_argument("--out", default="outputs/frozen_prior_probe/lora_cka.json")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # 1. pristine pretrained backbone (no adapters at all)
    pristine = (
        LoRABackbone(args.backbone, pretrained=True, lora_rank=0, pooling="native")
        .to(device)
        .eval()
    )

    # 2. the same backbone with its trained LoRA adapters loaded
    block_indices = (
        [int(value) for value in args.lora_block_indices.split(",")]
        if args.lora_block_indices else None
    )
    adapted = (
        LoRABackbone(
            args.backbone,
            pretrained=True,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_block_indices=block_indices,
            lora_patch_embed=args.lora_patch_embed,
            pooling="native",
        )
        .to(device)
        .eval()
    )
    sd = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    sub = {k[len(args.prefix) :]: v for k, v in sd.items() if k.startswith(args.prefix)}
    missing, unexpected = adapted.load_state_dict(sub, strict=False)
    n_lora = sum(1 for k in sub if "lora_A" in k)
    print(
        f"loaded {len(sub)} tensors from '{args.prefix}' ({n_lora} LoRA pairs); "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    if n_lora == 0:
        raise SystemExit("no LoRA tensors matched --prefix; check the checkpoint layout")

    ds = MLArrayCTRateDataset(
        args.mlarray_root,
        split="test",
        num_slices=args.n_slices,
        img_size=224,
        augment=False,
        hu_preset="lung",
        max_samples=args.n_volumes,
        normalization=norm_for_backbone(args.backbone),
    )
    def make_loader():
        return DataLoader(ds, batch_size=1, shuffle=False, num_workers=6)

    fp = block_features(pristine, make_loader(), device, args.max_slices)
    fa = block_features(adapted, make_loader(), device, args.max_slices)

    rows = []
    for i in sorted(fp):
        n = min(len(fp[i]), len(fa[i]))
        rows.append({"block": i, "cka": linear_cka(fp[i][:n], fa[i][:n])})

    Path(args.out).write_text(json.dumps(rows, indent=1))
    print(f"\n{'block':>6s}{'CKA(pristine, adapted)':>26s}")
    for r in rows:
        bar = "#" * int(round((1 - r["cka"]) * 200))
        print(f"{r['block']:>6d}{r['cka']:>26.4f}  {bar}")
    cka = np.array([r["cka"] for r in rows])
    print(
        f"\nmean CKA {cka.mean():.4f}   min {cka.min():.4f} (block {int(cka.argmin())})   "
        f"early(0-7) {cka[:8].mean():.4f}  mid(8-15) {cka[8:16].mean():.4f}  "
        f"late(16-23) {cka[16:].mean():.4f}"
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
