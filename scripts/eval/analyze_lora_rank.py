#!/usr/bin/env python3
"""
How large, and how low-dimensional, is the natural-image -> CT adaptation?

Analyses the LoRA updates of a trained AnyMC3D CLIP checkpoint (P2 in
Section 5.2). For every adapted layer we reconstruct

    dW = (alpha / rank) * B @ A

and report, against the frozen base weight W of the same layer:

  * ||dW||_F / ||W||_F      how far the weights move at all
  * effective rank of dW    exp(entropy of the normalised singular spectrum);
                            LoRA caps rank at `rank`, so the question is how
                            many of the available directions are actually used
  * stable rank of dW       ||dW||_F^2 / sigma_max^2  (1.0 = a single direction)

Pure CPU. Usage:
  python scripts/analyze_lora_shift.py --checkpoint <ckpt.pt> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch


def effective_rank(sv: np.ndarray) -> float:
    """exp(Shannon entropy of the normalised singular-value distribution)."""
    s = sv[sv > 0]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def stable_rank(sv: np.ndarray) -> float:
    if sv.size == 0 or sv[0] == 0:
        return 0.0
    return float((sv**2).sum() / sv[0] ** 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--out", default="outputs/frozen_prior_probe")
    args = ap.parse_args()

    scale = args.alpha / args.rank
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck.get("model", ck)

    rows = []
    for k in sorted(sd):
        if not k.endswith("lora_A"):
            continue
        prefix = k[: -len("lora_A")]
        A = sd[prefix + "lora_A"].float()
        B = sd[prefix + "lora_B"].float()

        # Base weight lives either at <prefix>linear.weight (LoRALinear) or
        # <prefix>conv.weight (LoRAConv2d).
        base = None
        for cand in (prefix + "linear.weight", prefix + "conv.weight"):
            if cand in sd:
                base = sd[cand].float()
                break
        if base is None:
            print(f"  !! no base weight for {prefix}, skipping")
            continue

        if A.dim() == 2:  # Linear: A (r, in), B (out, r)
            dW = scale * (B @ A)  # (out, in)
        else:  # Conv2d: A (r,in,kh,kw), B (out,r,1,1)
            dW = scale * torch.einsum("or,rikl->oikl", B[..., 0, 0], A)
        dW2 = dW.reshape(dW.shape[0], -1)
        W2 = base.reshape(base.shape[0], -1)

        sv = torch.linalg.svdvals(dW2).numpy()
        tower = "image" if "image_tower" in prefix else "text"
        m = re.search(r"blocks?\.(\d+)\.", prefix)
        depth = int(m.group(1)) if m else -1  # -1 = patch embed
        if "qkv" in prefix:
            kind = "attn.qkv"
        elif "attn.proj" in prefix or "output.dense" in prefix:
            kind = "attn.proj"
        elif "patch_embed" in prefix:
            kind = "patch_embed"
        else:
            kind = prefix.rstrip(".").split(".")[-1]

        rows.append(
            {
                "name": prefix.rstrip("."),
                "tower": tower,
                "depth": depth,
                "kind": kind,
                "rel_fro": float(torch.linalg.norm(dW2) / torch.linalg.norm(W2)),
                "rel_spec": float(sv[0] / torch.linalg.matrix_norm(W2, 2)),
                "eff_rank": effective_rank(sv),
                "stable_rank": stable_rank(sv),
                "max_rank": int(min(args.rank, min(dW2.shape))),
                "sv": [float(v) for v in sv[: args.rank]],
            }
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lora_shift.json").write_text(json.dumps(rows, indent=1))

    # ---- summary ----------------------------------------------------------
    def agg(sel, key):
        v = [r[key] for r in rows if sel(r)]
        return (float(np.mean(v)), float(np.std(v)), len(v)) if v else (float("nan"),) * 2 + (0,)

    print(f"\n{'group':<28s}{'n':>4s}{'||dW||/||W||':>15s}{'eff.rank':>11s}{'stable.rank':>13s}")
    print("-" * 71)
    groups = [
        ("image tower (all)", lambda r: r["tower"] == "image"),
        ("  patch_embed", lambda r: r["tower"] == "image" and r["kind"] == "patch_embed"),
        ("  attn.qkv", lambda r: r["tower"] == "image" and r["kind"] == "attn.qkv"),
        ("  attn.proj", lambda r: r["tower"] == "image" and r["kind"] == "attn.proj"),
        ("  blocks 0-7 (early)", lambda r: r["tower"] == "image" and 0 <= r["depth"] <= 7),
        ("  blocks 8-15 (mid)", lambda r: r["tower"] == "image" and 8 <= r["depth"] <= 15),
        ("  blocks 16-23 (late)", lambda r: r["tower"] == "image" and 16 <= r["depth"] <= 23),
        ("text tower (all)", lambda r: r["tower"] == "text"),
    ]
    for label, sel in groups:
        f_m, f_s, n = agg(sel, "rel_fro")
        e_m, e_s, _ = agg(sel, "eff_rank")
        s_m, s_s, _ = agg(sel, "stable_rank")
        if n:
            print(
                f"{label:<28s}{n:>4d}{f_m:>10.4f}±{f_s:<4.3f}{e_m:>7.2f}±{e_s:<4.2f}"
                f"{s_m:>9.2f}±{s_s:<4.2f}"
            )
    print(f"\nLoRA rank budget = {args.rank} (dW rank is capped at this by construction)")
    print(f"wrote {out / 'lora_shift.json'}  ({len(rows)} adapted layers)")


if __name__ == "__main__":
    main()
