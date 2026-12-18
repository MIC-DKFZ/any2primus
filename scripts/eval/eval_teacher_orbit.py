#!/usr/bin/env python3
"""Table 2b: Evaluate the Stage 1 2D teacher averaged over N stochastic augmentation views.

Draws N independent views under the teacher's training augmentation distribution,
averages the embeddings across views, L2-renormalizes, and evaluates retrieval
for N in {1, 4, 16}.

Usage:
    python scripts/eval/eval_teacher_orbit.py \
        --teacher-config configs/stage1/dinov2_cont20.yaml \
        --teacher-checkpoint runs/stage1/dinov2_cont2/best.pt \
        --mlarray-root data/ct_rate_mlarray \
        --out outputs/teacher_orbit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch.amp import autocast
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate_report import build_clip_ct_rate_loaders
from any2primus.data.transforms import VolumeAugmentor, norm_for_backbone
from any2primus.utils import compute_retrieval_metrics, format_retrieval_table

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_teacher_resolution import embed_text
from precompute_teacher_targets import build_clip, preprocess_raw_ct_slices


@torch.no_grad()
def embed_clean_and_orbit(
    model, augmentor, eval_loader, device, img_size, max_draws,
    hu_preset="multi", normalization=None,
):
    """Returns (clean_embs, orbit_embs, texts).

    clean_embs: (N, D) no-augmentation baseline (sanity check vs. the documented
                reference).
    orbit_embs: (N, max_draws, D) RAW (pre-L2-norm) embeddings, one per draw --
                averaging prefixes of this axis gives every N in the sweep.
    """
    clean, orbit, texts = [], [], []
    for x, batch_texts in tqdm(eval_loader, desc="teacher (clean + orbit draws)"):
        x_clean = torch.cat(
            [
                preprocess_raw_ct_slices(
                    raw[None].to(device), img_size, hu_preset, normalization
                )
                for raw in x
            ],
            dim=0,
        )
        with autocast("cuda"):
            emb_clean = model.encode_image(x_clean)
        clean.append(emb_clean.float().cpu())
        texts.extend(batch_texts)

        draws = []
        for _ in range(max_draws):
            x_aug = augmentor(x_clean.float())
            with autocast("cuda"):
                emb = model.encode_image(x_aug, normalize=False)
            draws.append(emb.float().cpu())
        orbit.append(torch.stack(draws, dim=1))  # (B, max_draws, D)

    return torch.cat(clean, 0), torch.cat(orbit, 0), texts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-config", required=True)
    ap.add_argument("--teacher-checkpoint", required=True)
    ap.add_argument("--mlarray-root", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-draws", type=int, default=16)
    ap.add_argument("--n-sweep", default="1,4,16",
                    help="comma-separated draw counts to report (each <= --max-draws)")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    with open(args.teacher_config) as f:
        cfg = yaml.safe_load(f)
    ds_cfg = dict(cfg["dataset"])
    ds_cfg["root_dir"] = args.mlarray_root
    if args.max_samples is not None:
        ds_cfg["max_val_samples"] = args.max_samples
    img_size = ds_cfg["img_size"]
    num_slices = ds_cfg["num_slices"]
    aug_cfg = cfg["training"]["augment"]
    n_sweep = sorted(int(s) for s in args.n_sweep.split(","))
    assert max(n_sweep) <= args.max_draws

    device = torch.device("cuda")
    torch.backends.cudnn.enabled = False

    print(f"Teacher's own training-time augmentation params (read from config, "
          f"not hardcoded): {aug_cfg}", flush=True)
    augmentor = VolumeAugmentor(
        p_flip_h=aug_cfg.get("p_flip_h", 0.5), p_flip_v=aug_cfg.get("p_flip_v", 0.5),
        max_rotation=aug_cfg.get("max_rotation", 15.0),
        scale_range=tuple(aug_cfg.get("scale_range", (0.9, 1.1))),
        noise_std=aug_cfg.get("noise_std", 0.02), p_noise=aug_cfg.get("p_noise", 0.5),
    ).to(device)

    model = build_clip(cfg, args.teacher_checkpoint, device)

    loaders = build_clip_ct_rate_loaders(
        mlarray_root=ds_cfg["root_dir"], batch_size=args.batch_size, num_slices=num_slices,
        img_size=img_size, num_workers=args.num_workers, hu_preset=ds_cfg.get("hu_preset", "lung"),
        max_train_samples=0, max_val_samples=ds_cfg.get("max_val_samples"),
        text_field=ds_cfg.get("text_field", "findings_impression"), img_augment=False,
        text_augment=False, distributed=False, scan_texts=ds_cfg.get("scan_texts", True),
        cache_dir=None, gpu_preprocess=True, include_test=True,
    )
    _, val_loader, test_loader = loaders
    eval_loader = test_loader if args.split == "test" else val_loader
    N = len(eval_loader.dataset.files)
    print(f"'{args.split}' pool: {N} volumes", flush=True)

    teacher_norm = ds_cfg.get("normalization") or norm_for_backbone(
        cfg["model"].get("backbone_name", "")
    )
    hu_preset = ds_cfg.get("hu_preset", "multi")
    clean_embs, orbit_embs, texts = embed_clean_and_orbit(
        model, augmentor, eval_loader, device, img_size, args.max_draws,
        hu_preset=hu_preset, normalization=teacher_norm,
    )
    assert len(texts) == N
    txt_embs = embed_text(model, texts, device)

    clean_metrics = compute_retrieval_metrics(F.normalize(clean_embs, dim=-1), txt_embs)
    print(format_retrieval_table(clean_metrics, title="CLEAN (no augmentation, sanity check)"),
          flush=True)

    results = {"split": args.split, "n_volumes": N, "max_draws": args.max_draws,
              "augment_params": aug_cfg, "clean": clean_metrics, "orbit": {}}
    for n in n_sweep:
        mean_emb = orbit_embs[:, :n].mean(dim=1)
        mean_emb = F.normalize(mean_emb, dim=-1)
        m = compute_retrieval_metrics(mean_emb, txt_embs)
        results["orbit"][str(n)] = m
        print(format_retrieval_table(m, title=f"ORBIT-AVERAGED, N={n} draws"), flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_path}", flush=True)
    print(f"\nSUMMARY: clean mean_R@1={clean_metrics['mean_R@1']:.3f}  " +
          "  ".join(f"N={n}: {results['orbit'][str(n)]['mean_R@1']:.3f}" for n in n_sweep))


if __name__ == "__main__":
    main()
