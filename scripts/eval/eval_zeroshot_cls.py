#!/usr/bin/env python3
"""Zero-shot CT-RATE evaluation from the shared 2 mm volume cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from any2primus.data.mlarray_ct_rate import CT_RATE_LABELS
from any2primus.hub import DEFAULT_REPO_ID, PRETRAINED_MODELS, download_pretrained
from any2primus.model import PrimusGlobalCLIP
from any2primus.utils import compute_auroc


def ctrate_prompts(mode: str = "terse") -> dict[str, tuple[str | list[str], str | list[str]]]:
    prompts: dict[str, tuple[str | list[str], str | list[str]]] = {}
    for name in CT_RATE_LABELS:
        lower = name[0].lower() + name[1:]
        if mode == "terse":
            prompts[name] = (f"{name}.", f"No {lower}.")
        elif mode == "radiology":
            prompts[name] = (f"CT demonstrates {lower}.", f"CT demonstrates no {lower}.")
        elif mode == "condition_not_condition":
            prompts[name] = (f"{name}.", f"Not {lower}.")
        elif mode == "ensemble":
            prompts[name] = (
                [f"{name}.", f"CT demonstrates {lower}.", f"There is {lower}."],
                [f"No {lower}.", f"CT demonstrates no {lower}.", f"There is no {lower}."],
            )
        else:
            raise ValueError(mode)
    return prompts


@torch.no_grad()
def embed_prompts(
    model, prompts: dict[str, tuple[str | list[str], str | list[str]]], device
) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    names = list(prompts.keys())
    pos_groups = [v if isinstance(v, list) else [v] for v, _ in prompts.values()]
    neg_groups = [v if isinstance(v, list) else [v] for _, v in prompts.values()]
    pos_texts = [t for g in pos_groups for t in g]
    neg_texts = [t for g in neg_groups for t in g]
    enc = model.text_tower.tokenize(pos_texts + neg_texts)
    ids, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
    with autocast("cuda", enabled=(device.type == "cuda")):
        emb = model.encode_text(ids, am).float()
    pos_raw, neg_raw = emb[: len(pos_texts)], emb[len(pos_texts) :]
    pos_emb = torch.stack(
        [pos_raw[sum(map(len, pos_groups[:i])) : sum(map(len, pos_groups[: i + 1]))].mean(0) for i in range(len(names))]
    )
    neg_emb = torch.stack(
        [neg_raw[sum(map(len, neg_groups[:i])) : sum(map(len, neg_groups[: i + 1]))].mean(0) for i in range(len(names))]
    )
    return (
        torch.nn.functional.normalize(pos_emb, dim=-1),
        torch.nn.functional.normalize(neg_emb, dim=-1),
        names,
    )


def enhanced_metrics(labels, scores, names, bootstrap_replicates: int, seed: int = 20260812):
    from sklearn.metrics import average_precision_score, roc_auc_score

    metrics = compute_auroc(labels, scores, names)
    per_auprc = {}
    for index, name in enumerate(names):
        y = labels[:, index]
        per_auprc[name] = float(average_precision_score(y, scores[:, index])) if len(np.unique(y)) > 1 else None
    metrics["per_class_auprc"] = per_auprc
    metrics["mean_auprc"] = float(np.mean([v for v in per_auprc.values() if v is not None]))
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(scores, -30, 30)))
    metrics["brier_score_uncalibrated"] = float(np.mean((probabilities - labels) ** 2))
    if bootstrap_replicates:
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(bootstrap_replicates):
            rows = rng.integers(0, len(labels), len(labels))
            aucs = [
                roc_auc_score(labels[rows, idx], scores[rows, idx])
                for idx in range(len(names))
                if len(np.unique(labels[rows, idx])) > 1
            ]
            samples.append(float(np.mean(aucs)))
        metrics["mean_auroc_bootstrap"] = {
            "replicates": bootstrap_replicates,
            "ci95_low": float(np.percentile(samples, 2.5)),
            "ci95_high": float(np.percentile(samples, 97.5)),
        }
    return metrics



class CachedValidation(Dataset):
    def __init__(self, cache_dir: str | Path, labels_cache: str | Path,
                 max_samples: int | None = None, split: str = "valid"):
        root = Path(cache_dir)
        meta = np.load(root / f"meta_{split}.npz", allow_pickle=True)
        self.labels = np.load(Path(labels_cache) / f"labels_{split}.npy", mmap_mode="r").astype(np.float32)
        if self.labels.shape[0] != len(meta["files"]):
            raise ValueError("valid labels/cache row count mismatch")
        self.files = meta["files"].tolist() if "files" in meta else []
        self.rows = np.asarray(
            [i for i in range(len(self.labels)) if (root / split / f"vol_{i:06d}.npy").is_file()],
            dtype=np.int64,
        )
        if max_samples is not None:
            self.rows = self.rows[:max_samples]
        self.root = root
        self.split = split
        if not len(self.rows):
            raise RuntimeError(f"No valid cached volumes found in {root}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        volume = np.load(self.root / self.split / f"vol_{row:06d}.npy").astype(np.float32)
        tensor = torch.from_numpy(volume.copy())
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        return tensor, torch.from_numpy(self.labels[row].copy())


def model_kwargs(config_path: str | Path) -> dict:
    cfg = yaml.safe_load(Path(config_path).read_text())
    m = cfg["model"]
    return {
        "proj_dim": m.get("proj_dim", 512),
        "objective": m.get("objective", "siglip"),
        "text_model_name": m.get("text_model_name", "cxr_bert"),
        "text_lora_rank": m.get("text_lora_rank", 8),
        "text_lora_alpha": m.get("text_lora_alpha", 16.0),
        "text_pretrained": False,
        "text_max_length": m.get("text_max_length", 256),
        "text_pool": m.get("text_pool", "auto"),
        "grad_checkpointing": False,
        "vision_lora_rank": 0,
    }


def make_model(checkpoint: str | Path, text_checkpoint: str | Path, text_config: str | Path,
               head_index: int, device: torch.device,
               input_channels: int = 1, input_shape: tuple[int, int, int] = (160, 160, 160)) -> nn.Module:
    kwargs = model_kwargs(text_config)
    kwargs["input_channels"] = input_channels
    if head_index < 0:
        model, metadata = PrimusGlobalCLIP.from_distilled_checkpoint(
            checkpoint, input_shape=input_shape, **kwargs
        )
    else:
        model = PrimusGlobalCLIP(input_shape=input_shape, **kwargs)
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        state = payload["model"]
        shared = {key[len("student."):]: value for key, value in state.items()
                  if key.startswith("student.")}
        if not shared:
            raise RuntimeError("Requested a multi-head zero-shot head, but checkpoint has no student.* state")
        missing, unexpected = model.image_encoder.load_state_dict(shared, strict=False)
        allowed_missing = {"head.weight", "head.bias"}
        if set(missing) - allowed_missing or unexpected:
            raise RuntimeError(f"Incompatible shared student state: missing={missing}, unexpected={unexpected}")
        head_prefix = f"heads.{head_index}."
        projection = {key[len(head_prefix):]: value for key, value in state.items()
                      if key.startswith(head_prefix)}
        if not projection:
            raise RuntimeError(f"Checkpoint has no {head_prefix} projection")
        model.projection.load_state_dict(projection, strict=True)
        metadata = {"head_index": head_index}
    if not model.try_warm_start_text_tower(text_checkpoint, text_config):
        raise RuntimeError(f"Could not warm-start text tower from {text_checkpoint}")
    model = model.to(device)
    model.eval()
    print(f"Loaded student checkpoint {checkpoint} (head={head_index}, metadata={metadata})", flush=True)
    return model


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--text-checkpoint", default=None)
    ap.add_argument("--text-config", default=None)
    ap.add_argument(
        "--hf-model",
        choices=tuple(PRETRAINED_MODELS),
        default=None,
        help="download a released Any2Primus checkpoint from Hugging Face Hub",
    )
    ap.add_argument("--hf-repo", default=DEFAULT_REPO_ID)
    ap.add_argument("--hf-head", default=None, help="head selector for --hf-model joint3 (dinov2/dinov3/pe336 or 0..2)")
    ap.add_argument("--volume-cache", required=True)
    ap.add_argument("--labels-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-index", type=int, default=-1,
                    help="-1 for an individual checkpoint; 0..3 for a multi-head checkpoint")
    ap.add_argument("--prompt-template", choices=("terse", "radiology", "condition_not_condition", "ensemble"),
                    default="condition_not_condition")
    ap.add_argument("--bootstrap-replicates", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--split", choices=("valid", "test"), default="valid")
    ap.add_argument("--label-names-json", type=Path, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    input_channels = 1
    input_shape = (160, 160, 160)
    if args.hf_model:
        head_sel = args.hf_head if args.hf_head is not None else (args.head_index if args.head_index >= 0 else None)
        assets = download_pretrained(args.hf_model, head=head_sel, with_text=True, repo_id=args.hf_repo)
        args.checkpoint = assets["checkpoint"]
        args.text_checkpoint = assets["text_checkpoint"]
        args.text_config = assets["text_config"]
        args.head_index = assets["head_index"]
        input_channels = assets["input_channels"]
        input_shape = assets["input_shape"]
    elif not (args.checkpoint and args.text_checkpoint and args.text_config):
        ap.error("--checkpoint, --text-checkpoint, and --text-config are required unless --hf-model is given")

    device = torch.device(args.device)
    label_names = (json.loads(args.label_names_json.read_text())
                   if args.label_names_json else None)
    dataset = CachedValidation(args.volume_cache, args.labels_cache, args.max_samples, args.split)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)
    model = make_model(
        args.checkpoint,
        args.text_checkpoint,
        args.text_config,
        args.head_index,
        device,
        input_channels=input_channels,
        input_shape=input_shape,
    )
    prompts = ctrate_prompts(args.prompt_template)
    if label_names is not None:
        for name in label_names:
            if name in prompts:
                continue
            lower = name[0].lower() + name[1:]
            if args.prompt_template == "terse":
                prompts[name] = (f"{name}.", f"No {lower}.")
            elif args.prompt_template == "radiology":
                prompts[name] = (f"CT demonstrates {lower}.", f"CT demonstrates no {lower}.")
            elif args.prompt_template == "condition_not_condition":
                prompts[name] = (f"{name}.", f"Not {lower}.")
            else:
                prompts[name] = (
                    [f"{name}.", f"CT demonstrates {lower}.", f"There is {lower}."],
                    [f"No {lower}.", f"CT demonstrates no {lower}.", f"There is no {lower}."],
                )
        prompts = {name: prompts[name] for name in label_names}
    pos_emb, neg_emb, names = embed_prompts(model, prompts, device)
    scores, labels = [], []
    for image, label in tqdm(loader, desc="CT-RATE zero-shot (cached student)"):
        with autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            image_emb = model.encode_image(image.to(device, non_blocking=True)).float()
        scores.append((image_emb @ pos_emb.T - image_emb @ neg_emb.T).cpu().numpy())
        labels.append(label.numpy())
    scores_np, labels_np = np.concatenate(scores), np.concatenate(labels)
    metrics = enhanced_metrics(labels_np, scores_np, names, args.bootstrap_replicates)
    output = {
        "checkpoint": str(args.checkpoint), "head_index": args.head_index,
        "volume_cache": str(args.volume_cache), "n": int(len(labels_np)),
        "prompt_template": args.prompt_template, "metrics": metrics,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"n": len(labels_np), "mean_auroc": metrics["mean_auroc"],
                      "mean_auprc": metrics["mean_auprc"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
