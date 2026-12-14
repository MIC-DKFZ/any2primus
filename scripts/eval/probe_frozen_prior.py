#!/usr/bin/env python3
"""
Extract frozen-backbone slice embeddings from CT-RATE for the "what does the 2D
prior already know about CT?" analysis (Section 5.2).

NO training, NO adaptation: every backbone is used exactly as pretrained (or
randomly initialised, for the control) and run over uniformly-sampled axial
slices of CT-RATE validation volumes.

For each volume we store, per slice:
  * `pooled`   (S, D)  the backbone's own canonical embedding (native pooling)
  * `meanpatch`(S, D)  mean over patch tokens — a readout every backbone shares,
                       so the comparison cannot be a pooling-head artifact
  * `z`        (S,)    normalised craniocaudal position, i/(S-1), which is exact
                       because MLArrayCTRateDataset samples slices with
                       np.linspace(0, d-1, S) along the axial axis.

Usage:
  python scripts/probe_frozen_prior.py --backbone dinov2_vit_l --n-volumes 200
  python scripts/probe_frozen_prior.py --backbone dinov2_vit_l --random   # control
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from any2primus.data.mlarray_ct_rate import MLArrayCTRateDataset
from any2primus.data.transforms import norm_for_backbone
from any2primus.model.backbone import LoRABackbone

# Native pretraining resolution per backbone; probing at native resolution is
# the recipe the encoder-comparison study found to matter (docs/experiment_encoder_comparison.md).
NATIVE_RES = {
    "dinov2_vit_l": 224,
    "dinov2_vit_b": 224,
    "dinov2_vit_s": 224,
    "dinov3_vit_l": 224,
    "siglip2_vit_l": 256,
    "pe_core_l": 336,
    "vit_base_patch16_224.mae": 224,
    # ImageNet-21k/1k supervised ViT-B/16 — architecture-, patch- and size-matched
    # to the MAE arm, so the pair isolates the pretraining OBJECTIVE
    # (reconstruction vs supervised classification).
    "vit_base_patch16_224.augreg_in21k_ft_in1k": 224,
    "vit_large_patch16_224.augreg_in21k_ft_in1k": 224,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--random", action="store_true",
                    help="randomly initialise instead of loading pretrained weights "
                         "(the control arm: same architecture, no prior)")
    ap.add_argument("--mlarray-root",
                    default="data/ct_rate_mlarray")
    ap.add_argument("--split", default="test", help="'test' = official CT-RATE valid split")
    ap.add_argument("--n-volumes", type=int, default=200)
    ap.add_argument("--n-slices", type=int, default=32)
    ap.add_argument("--img-size", type=int, default=0, help="0 = backbone native")
    ap.add_argument("--hu-preset", default="lung")
    ap.add_argument("--batch-volumes", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--save-patches", action="store_true",
                    help="also store per-patch tokens (large; for the organ probe)")
    ap.add_argument("--out-dir", default="outputs/frozen_prior_probe")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    img_size = args.img_size or NATIVE_RES.get(args.backbone, 224)
    tag = f"{args.backbone.replace('/', '_')}{'_random' if args.random else ''}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tag}.npz"

    print(f"[{tag}] img_size={img_size} pretrained={not args.random}", flush=True)

    ds = MLArrayCTRateDataset(
        args.mlarray_root,
        split=args.split,
        num_slices=args.n_slices,
        img_size=img_size,
        augment=False,
        hu_preset=args.hu_preset,
        max_samples=args.n_volumes,
        normalization=norm_for_backbone(args.backbone),
    )
    loader = DataLoader(ds, batch_size=args.batch_volumes, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = LoRABackbone(
        args.backbone,
        pretrained=not args.random,
        lora_rank=0,            # no adapters at all — strictly frozen features
        img_size=img_size,      # correct pos-embed interpolation for 256/336 natives
        pooling="native",
    ).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    pooled_all, meanpatch_all, patches_all = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for bi, (x, _) in enumerate(loader):
            # x: (B, S, 3, H, W) → flatten volumes into a slice batch
            B, S = x.shape[:2]
            x = x.reshape(B * S, *x.shape[2:]).to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                pooled, patch_tokens = model(x)
            pooled_all.append(pooled.float().reshape(B, S, -1).cpu().numpy().astype(np.float32))
            meanpatch_all.append(
                patch_tokens.float().mean(1).reshape(B, S, -1).cpu().numpy().astype(np.float32))
            if args.save_patches:
                patches_all.append(patch_tokens.float().cpu().numpy().astype(np.float16))
            if bi % 25 == 0:
                done = (bi + 1) * args.batch_volumes
                print(f"  {done}/{len(ds)} volumes  {time.time() - t0:.0f}s", flush=True)

    pooled = np.concatenate(pooled_all, 0)          # (V, S, D)
    meanpatch = np.concatenate(meanpatch_all, 0)    # (V, S, D)
    z = np.linspace(0.0, 1.0, args.n_slices, dtype=np.float32)[None].repeat(pooled.shape[0], 0)

    save = dict(pooled=pooled, meanpatch=meanpatch, z=z,
                files=np.array(ds.files[:pooled.shape[0]]),
                backbone=args.backbone, random=args.random, img_size=img_size,
                hu_preset=args.hu_preset)
    if args.save_patches:
        save["patches"] = np.concatenate(patches_all, 0)
    np.savez_compressed(out_path, **save)
    print(f"[{tag}] wrote {out_path}  pooled={pooled.shape}  "
          f"({time.time() - t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
