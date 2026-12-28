# Any2Primus — Use the 2D Prior, Deploy the 3D Model

Official code to reproduce all experiments in:

> **Use the 2D Prior, Deploy the 3D Model: Cross-Dimensional Distillation for CT–Report Pretraining**
> David Zimmerer
> *WACV 2027*

---

## Overview

Any2Primus learns 3D chest-CT vision–language representations using only ordinary CT–report pairs—no disease labels, segmentation masks, LLM-derived text, or metadata.

```text
  CT–Report Pairs (CT-RATE, ~47k volumes + original findings reports)
         │
         ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 1: Slice-Wise 2D Teacher (discarded after distillation)       │
  │  • 96 axial slices × 3 HU windows (lung / mediastinal / bone)       │
  │  • Pretrained 2D ViT-L (DINOv2 / DINOv3 / PE-336 / SigLIP2) + LoRA  │
  │  • Permutation-invariant query attention pooling (305.0M params)    │
  │  • CXR-BERT + rank-8 LoRA, aligned with pairwise SigLIP loss        │
  └──────────────────────────────┬──────────────────────────────────────┘
                                 │ Global 512-d (+ optional dense 10³×1024) targets
                                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ Stage 2: Native 3D Student (deployed)                               │
  │  • PrimusV3-S (73.5M params, 4.1× smaller, 3.0 vs 15.6 TFLOPs)      │
  │  • Ordered 2-mm isotropic 160³ CT volume (single 3D forward pass)   │
  │  • Global cos + MSE loss (+ optional dense token loss, λ_d = 0.25)  │
  │  • Joint3: one shared 3D trunk + 3 heads (DINOv2, DINOv3, PE-336)   │
  └─────────────────────────────────────────────────────────────────────┘
```

### Headline Results (CT-RATE Test Set, 1,493 Candidates — Table 1)

| Model | Params | TFLOPs | Mem (GB) | i2t R@1 | t2i R@1 | Mean R@1 [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| CT-CLIP (reproduced) | 174.4M | 1.0 | 2.9 | 1.38 | 1.76 | 1.57 [1.04, 2.11] |
| Jolia (reproduced) | 21.8M | 1.0 | 0.9 | 5.36 | 2.68 | 4.02 [3.24, 4.84] |
| RadFinder (reproduced) | 405.1M | 10.1 | 2.8 | 12.73 | 12.94 | 12.83 [11.28, 14.33] |
| COLIPRI (reproduced) | 147.1M | 14.6 | 1.5 | 14.34 | 13.80 | 14.07 [12.54, 15.80] |
| Slice teacher / DINOv2 | 305.0M | 15.6 | 2.1 | 23.31 | 21.58 | 22.45 [20.52, 24.40] |
| **Any2Primus Joint3 / DINOv3** | **73.5M** | **3.0** | **1.6** | 22.04 | 22.25 | 22.14 [20.26, 24.05] |
| **Any2Primus Joint3 / PE** | **73.5M** | **3.0** | **1.6** | 22.84 | **25.34** | 24.09 [22.14, 26.04] |
| **Any2Primus Joint3 / DINOv2** | **73.5M** | **3.0** | **1.6** | **24.51** | 24.93 | **24.72 [22.74, 26.74]** |

---

## Pretrained Checkpoints (Hugging Face)

Public inference checkpoints and paired `CXR-BERT` text towers are hosted on Hugging Face at **[`dzimmerdkfz/any2primus`](https://huggingface.co/dzimmerdkfz/any2primus)**:

| Variant | Input Tensor | Preprocessing | Training Data | CT-RATE 1,493 Retrieval (I2T / T2I / Mean R@1) | CT-RATE Zero-Shot AUROC (`n=1,516`) | CT-RATE Official 3,039 Cls AUROC (Lin / LoRA / Full) | CT-RATE 117-Class Seg Dice (Lin / LoRA / Full) |
|---|---|---|---|---:|---:|---:|---:|
| **`joint3`** (norm-fixed `p2_09`, 3 heads) | `(B, 1, 160, 160, 160)` | 2-mm isotropic resample, clip `[-1000, 200]` HU → `[-1, 1]` | CT-RATE | `24.45 / 25.20 / 24.82` (PE-336) · `24.31 / 23.99 / 24.15` (DINOv2) · `22.04 / 22.79 / 22.41` (DINOv3) | `0.7410` (DINOv2) · `0.7574` (DINOv3) · **`0.7649`** (PE-336) | **`0.8586`** / **`0.8589`** / `0.8667` | **`0.2914`** / `0.6488` / `0.7308` |
| **`base_192`** (4-dataset DINOv2-L, 192³, 3-window) | `(B, 3, 192, 192, 192)` | 192 axial slices, `192×192`, 3 HU windows, ImageNet norm | CT-RATE + Merlin + CancerVerse + nnU-Net | **`30.61 / 29.62 / 30.12`** `[28.05, 32.25]` | `0.7141` (`192³`) | `0.8391` / `0.8521` / **`0.8683`** | `0.2471` / **`0.6797`** / `0.7488` |
| **`v3_full_joint`** (6-ep Pair-OT full FT from `base_192`) | `(B, 3, 192, 192, 192)` | 192 axial slices, `192×192`, 3 HU windows, ImageNet norm | CT-RATE + Merlin + CancerVerse + nnU-Net (+ local Pair-OT) | `28.94 / 28.55 / 28.74` `[26.60, 30.92]` | `0.7033` (`192³`) | `0.8374` / `0.8526` / `0.8676` | `0.2359` / `0.6795` / **`0.7512`** |
| **`base_160`** (4-dataset DINOv2-L, 160³, 3-window) | `(B, 3, 160, 160, 160)` | 160 axial slices, `160×160`, 3 HU windows, ImageNet norm | CT-RATE + Merlin + CancerVerse + nnU-Net | `27.80 / 28.89 / 28.34` `[26.29, 30.45]` | *not yet evaluated* | *not yet evaluated* | *not yet evaluated* |

All numbers in the table above are measured directly on the released Hugging Face weights. Note that `base_192`, `base_160`, and `v3_full_joint` are distilled from a **single DINOv2-L 2D teacher** trained across 4 CT datasets (CT-RATE, Merlin, CancerVerse, nnU-Net)—distinct from multi-teacher `joint3` (3 2D teachers on CT-RATE only). On full-pool abdominal (**Merlin**, `n=4,000`) and multi-region oncology (**CancerVerse**, `n=1,131`) retrieval, **`v3_full_joint`** leads with **`37.75%`** Mean R@1 (`37.38%` I2T / `38.13%` T2I, `63.30%` R@5) on Merlin and **`32.98%`** Mean R@1 (`33.60%` I2T / `32.36%` T2I, `61.23%` R@5) on CancerVerse (`28.38%` 4-dataset full macro), followed closely by **`base_192`** (`35.15%` Merlin / `32.71%` CancerVerse / `27.91%` macro) and **`base_160`** (`34.05%` `[32.75, 35.34]` Merlin, `58.38%` R@5; `31.70%` `[29.35, 34.08]` CancerVerse, `59.42%` R@5), all far above the 96-slice 4-dataset DINOv2-L 2D teacher (`19.95%` Merlin / `22.94%` CancerVerse). Chest-only **`joint3`** evaluated zero-shot cross-anatomy scores `0.08–0.13%` R@1 (`0.65–0.67` AUC) on abdominal Merlin and `1.86–2.08%` R@1 (`0.72–0.74` AUC) on multi-region CancerVerse, underscoring the value of multi-anatomy 4-dataset distillation. On external **INSPECT** CTPA retrieval (`1,000` studies / `980` unique impressions / `799` patients, strictly zero-shot), 4-dataset DINOv2-L distillation roughly doubles chest-only retrieval: **`v3_full_joint`** reaches **`10.65%`** `[8.97, 12.42]` Mean R@1 (`11.20%` I2T / `10.10%` T2I, `24.54%` R@5, `34.04%` R@10, AUC `0.8952`), **`base_192`** reaches **`10.45%`** `[8.80, 12.12]` (`10.50%` I2T / `10.41%` T2I, `24.45%` R@5, `34.35%` R@10, AUC `0.9000`), **`base_160`** reaches **`9.40%`** `[7.88, 10.94]` (`8.80%` I2T / `10.00%` T2I, `23.30%` R@5, `31.87%` R@10, AUC `0.8921`), and norm-fixed **`joint3`** reaches **`6.42%`** `[5.19, 7.71]` (DINOv2), `5.41%` `[4.26, 6.62]` (PE-336), and `5.36%` `[4.24, 6.52]` (DINOv3)—with `v3_full_joint` and `base_192` both surpassing Jolia (`10.02%`) and 3.1× COLIPRI (`3.38%`), while trailing RadFinder (`51.09%`). For **`joint3`** on CT-RATE, the norm-fixed `p2_09` checkpoint lifts the PE-336 head to **`24.82%`** Mean R@1 (`49.41%` R@5, `59.23%` R@10, AUC `0.9758`; `+0.73 pp` R@1 / `+2.84 pp` R@5 over Table 1's pre-normfix `p2_07` checkpoint) and makes PE-336 the strongest head for both retrieval and zero-shot classification. **`base_160`** reaches `28.34%` Mean R@1 on official CT-RATE 1,493 (`51.02%` R@5, `60.27%` R@10; `-1.78 pp` `[-3.13, -0.44]` vs. `base_192`, and `+1.27 pp` above the 192³ COLIPRI author checkpoint).

### Quick Start in Python

```python
import numpy as np
import torch
from any2primus import load_pretrained, preprocess_ct_volume

# Load a vision-language model (downloads automatically from dzimmerdkfz/any2primus)
# Variants: "base_192", "base_160", "v3_full_joint", or "joint3" (head="dinov2" | "dinov3" | "pe336")
model = load_pretrained("base_192", device="cuda")

# Preprocess a raw Hounsfield-unit (D, H, W) CT volume (pass spacing_zyx for "joint3")
vol_hu = np.zeros((256, 512, 512), dtype=np.float32)  # replace with your CT in HU
x = preprocess_ct_volume(vol_hu, variant="base_192").unsqueeze(0).to("cuda")

with torch.inference_mode():
    img_emb = model.encode_image(x)  # (1, 512), L2-normalized
    tok = model.text_tower.tokenize(["Mild cardiomegaly without pleural effusion."])
    txt_emb = model.encode_text(tok["input_ids"].to("cuda"), tok["attention_mask"].to("cuda"))
    similarity = (img_emb @ txt_emb.T).item()

# Vision-only encoder for downstream classification/segmentation (skips downloading the text tower)
encoder = load_pretrained("joint3", with_text=False, device="cuda")
```

### Running Evaluation & Transfer Scripts Directly from Hugging Face

The evaluation and transfer CLIs accept `--hf-model {base_192,base_160,v3_full_joint,joint3}` (and `--hf-head {dinov2,dinov3,pe336}` for `joint3`) in place of local checkpoint paths:

```bash
# CT-RATE 1,493 retrieval with released base_192 or joint3
python scripts/eval/eval_retrieval.py \
    --manifest data/manifests/colipri_no_chest_smallest_columns_dedup_findings_en.json \
    --hf-model base_192 \
    --mlarray-root data/ct_rate_mlarray \
    --out results/table1/hf_base_192.json

python scripts/eval/eval_retrieval.py \
    --manifest data/manifests/colipri_no_chest_smallest_columns_dedup_findings_en.json \
    --hf-model joint3 --hf-head dinov2 \
    --mlarray-root data/ct_rate_mlarray \
    --out results/table1/hf_joint3_dinov2.json

# Zero-shot classification, supervised transfer, or segmentation transfer
python scripts/eval/eval_zeroshot_cls.py \
    --hf-model joint3 --hf-head pe336 \
    --volume-cache data/ctrate_official_val_2mm160 \
    --labels-cache data/ctrate_official_val_2mm160 \
    --out results/table5/hf_joint3_pe336_zs.json
```

---

## Installation

Python 3.11+ and a CUDA-capable GPU are required for training and evaluation.

```bash
git clone <repo-url> any2primus_paper
cd any2primus_paper

# Option A: using uv (recommended)
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

# Option B: using pip
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional logging via Weights & Biases is disabled by default (`WANDB_MODE=disabled`). To enable it, install `pip install -e ".[wandb]"` and set `WANDB_MODE=online`.

Verify the installation with the CPU test suite (no dataset download required):

```bash
pytest
```

---

## Repository Structure

```text
any2primus_paper/
├── any2primus/               # Core library: datasets, 2D teachers, PrimusV3-S student, losses, metrics
│   ├── data/                 # CT-RATE loaders, patient-grouped splits, HU windowing, 2-mm resampling
│   ├── model/                # 2D ViT+LoRA backbones, query attention pooling, CXR-BERT, SigLIP, I3D control
│   ├── distill/              # PrimusV3-S 3D student (73.5M parameters)
│   ├── hub.py                # Hugging Face Hub loader (dzimmerdkfz/any2primus) & volume preprocessing
│   └── utils/                # DDP contrastive loss, dense token pooling, retrieval/AUROC/Dice metrics
├── configs/
│   ├── stage1/               # Stage 1 teacher configs (DINOv2, DINOv3, PE-336, SigLIP2: 70ep + 20ep cont.)
│   └── ablations/            # Direct 3D controls, inflated 3D, Fig. 1a data scaling, LoRA vs full FT
├── scripts/
│   ├── data/                 # Hugging Face CT-RATE download, MLArray prep, manifests, 2-mm cache, INSPECT, RAD-ChestCT
│   ├── train/                # Stage 1 teacher, target extraction, Stage 2 single & Joint3 distillation, 3D controls
│   ├── eval/                 # Retrieval, bootstrap CIs, efficiency, mechanism probes, classification, segmentation
│   └── baselines/            # Optional public checkpoint evaluation for CT-CLIP, COLIPRI, Jolia, RadFinder
└── tests/                    # Fast CPU unit & GradCache equivalence tests
```

---

## 1. Data Download & Preparation

### 1.1 Download CT-RATE from Hugging Face

[CT-RATE](https://huggingface.co/datasets/ibrahimhamamci/CT-RATE) is publicly hosted on Hugging Face (accept the dataset terms and set `HF_TOKEN` if prompted). The download script fetches only the required v2 fixed volumes (`train_fixed/`, `valid_fixed/`), radiology reports, metadata, and 18-finding labels (~500 GB):

```bash
# Core CT-RATE download (required for Tables 1, 2, 3, 5, and Figure 1)
python scripts/data/download_ct_rate.py --out data/ct_rate_raw

# Add --include-seg to also download TotalSegmentator v2 masks (required for Table 7 and Sec. 5.2 organ probe)
python scripts/data/download_ct_rate.py --out data/ct_rate_raw --include-seg
```

### 1.2 Convert CT-RATE to Canonical 1-mm MLArrays

Reorients volumes to canonical RAS, resamples to 1-mm isotropic spacing, and embeds the English reports and 18-finding labels into blosc2-compressed `.mla` files (resumable):

```bash
python scripts/data/prepare_ct_rate_mlarray.py \
    --raw-root data/ct_rate_raw/dataset \
    --out data/ct_rate_mlarray \
    --workers 16
```

### 1.3 Build Immutable Retrieval Protocol Manifests

Builds both strictly separated CT-RATE evaluation pools:
- **Test pool (1,493 volumes, 1,492 unique normalized reports, 1,244 patients):** `data/manifests/colipri_no_chest_smallest_columns_dedup_findings_en.json`
- **Internal selection validation pool (1,516 volumes):** `data/manifests/anymc3d_internal_val_dedup_findings_impression.json`

```bash
python scripts/data/build_ctrate_manifests.py \
    --mlarray-root data/ct_rate_mlarray \
    --official-reports-csv data/ct_rate_raw/dataset/radiology_text_reports/validation_reports.csv \
    --official-metadata-csv data/ct_rate_raw/dataset/metadata/validation_metadata.csv \
    --no-chest-valid data/ct_rate_raw/dataset/metadata/no_chest_valid.txt \
    --file-list-cache-dir data/filelist_cache \
    --out-dir data/manifests
```

---

## 2. Core Method: Stage 1 Teachers & Stage 2 Distillation

### 2.1 Stage 1 — Adapt Slice-Wise 2D Teachers

Each Stage 1 teacher is trained for 70 epochs followed by two 20-epoch cosine-restart continuations (110 epochs total) on CT-RATE report pairs. With 16 GPUs (matching the paper's 352 negatives/step for DINOv2/DINOv3, 128 for PE-336, 256 for SigLIP2), launch with standard `torchrun`:

```bash
# Example: DINOv2 ViT-L teacher (replace dinov2 with dinov3, pe336, or siglip2 for Table 3 & Joint3)
for TAG in dinov2 dinov3 pe336 siglip2; do
  torchrun --nproc_per_node=4 scripts/train/train_teacher.py \
      --config "configs/stage1/${TAG}_70ep.yaml" \
      --set "output.dir=runs/stage1/${TAG}_70ep" --resume auto

  torchrun --nproc_per_node=4 scripts/train/train_teacher.py \
      --config "configs/stage1/${TAG}_cont20.yaml" \
      --init-from "runs/stage1/${TAG}_70ep/best.pt" \
      --set "output.dir=runs/stage1/${TAG}_cont1" --resume auto

  torchrun --nproc_per_node=4 scripts/train/train_teacher.py \
      --config "configs/stage1/${TAG}_cont20.yaml" \
      --init-from "runs/stage1/${TAG}_cont1/best.pt" \
      --set "output.dir=runs/stage1/${TAG}_cont2" --resume auto
done
```

> **Running on fewer GPUs / a single GPU:** Set `--set training.grad_cache=true --set training.batch_size=4 --set training.grad_accumulation=64` to keep large contrastive batches within single-GPU VRAM.

### 2.2 Precompute Teacher Targets & Shared 2-mm 160³ Student Volumes

Extract each teacher's 512-d global embeddings and $10^3 \times 1024$ dense patch-token grids, then build the shared 2-mm isotropic $160^3$ student volume cache once. `precompute_teacher_targets.py` automatically selects each backbone's native normalization (`imagenet` for DINOv2/DINOv3; `siglip` `[-1, 1]` for PE-336 and SigLIP2) and verifies non-collapsed valid-split self-retrieval before marking a cache `.complete`:

```bash
# 1) Precompute teacher global + dense targets (train and valid)
for TAG in dinov2 dinov3 pe336 siglip2; do
  for SPLIT in train valid; do
    python scripts/train/precompute_teacher_targets.py \
        --config "configs/stage1/${TAG}_cont20.yaml" \
        --ckpt "runs/stage1/${TAG}_cont2/best.pt" \
        --dataset-root data/ct_rate_mlarray \
        --cache-dir "data/targets/${TAG}" \
        --split "${SPLIT}" \
        --num-slices 160 --out-hw 160 --dense-grid-size 10 \
        --skip-student-volumes --gpu-preprocess \
        --batch-size 4 --num-workers 4 \
        --file-list-cache-dir data/filelist_cache
  done
done

# 2) Resample raw CT-RATE volumes once to shared 2-mm 160^3 student cache (HU [-1000, 200] -> [-1, 1])
for SPLIT in train valid; do
  python scripts/data/resample_student_volumes.py \
      --mlarray-root data/ct_rate_mlarray \
      --src-cache-dir data/targets/dinov2 \
      --out-cache-dir data/cache_2mm160 \
      --split "${SPLIT}" \
      --target-spacing 2.0,2.0,2.0 --crop-size 160,160,160 \
      --num-workers 8
done
```

### 2.3 Stage 2 — Distill into Native 3D PrimusV3-S

**Joint3 (shared 3D PrimusV3-S trunk + 3 independent heads for DINOv2, DINOv3, PE-336 — Tables 1, 3, 4, 5, 6):**

```bash
python scripts/train/distill_joint3.py \
    --volume-cache-dir data/cache_2mm160 \
    --target-cache-dirs data/targets/dinov2,data/targets/dinov3,data/targets/pe336 \
    --teacher-tags dinov2,dinov3,pe336 \
    --out-dir runs/stage2/joint3 \
    --epochs 20 --batch-size 4 --lr 3e-4 --weight-decay 1e-4 \
    --warmup-epochs 2 --eval-every 2 --num-workers 8 \
    --dense-grid-size 10 --dense-dim 1024 \
    --dense-loss-weight 0.25 --dense-reg-weight 0.1 \
    --ema-decay 0.999 --seed 3407 --resume auto
```

*(For four-head **All4** distillation including SigLIP2, pass `--target-cache-dirs data/targets/dinov2,data/targets/dinov3,data/targets/pe336,data/targets/siglip2 --teacher-tags dinov2,dinov3,pe336,siglip2` to the same script.)*

**Single-teacher students (Table 3 & Table 7):**

```bash
# Single-teacher global + dense (Table 3: DINOv2, DINOv3, PE-336, SigLIP2; Table 7: Any2Primus dense 2-mm)
for TAG in dinov2 dinov3 pe336 siglip2; do
  python scripts/train/distill_single.py \
      --cache-dir "data/targets/${TAG}" \
      --volume-cache-dir data/cache_2mm160 \
      --out-dir "runs/stage2/single_${TAG}_dense" \
      --dense-distill --dense-grid-size 10 --dense-dim 1024 \
      --dense-loss-weight 0.25 --dense-reg-weight 0.1 \
      --epochs 20 --batch-size 4 --lr 3e-4 --weight-decay 1e-4 \
      --warmup-epochs 2 --eval-every 2 --aug-level 1 \
      --ema-decay 0.999 --seed 3407 --resume auto
done

# Global-only DINOv2 student (Table 7: Any2Primus global 2-mm; Table 2c z-order student)
python scripts/train/distill_single.py \
    --cache-dir data/targets/dinov2 \
    --volume-cache-dir data/cache_2mm160 \
    --out-dir runs/stage2/single_dinov2_global \
    --epochs 20 --batch-size 4 --lr 3e-4 --weight-decay 1e-4 \
    --warmup-epochs 2 --eval-every 2 --aug-level 1 \
    --ema-decay 0.999 --seed 3407 --resume auto
```

---

## 3. Reproducing Every Paper Table & Figure

### Table 1 — CT-RATE Retrieval (1,493 Candidates), Bootstrap CIs & Deployment Efficiency

```bash
MANIFEST=data/manifests/colipri_no_chest_smallest_columns_dedup_findings_en.json

# Stage 1 DINOv2 slice teacher
python scripts/eval/eval_retrieval.py \
    --manifest "$MANIFEST" --model teacher \
    --checkpoint runs/stage1/dinov2_cont2/best.pt \
    --config configs/stage1/dinov2_cont20.yaml \
    --mlarray-root data/ct_rate_mlarray \
    --out results/table1/teacher_dinov2.json \
    --embeddings-out results/table1/teacher_dinov2.npz

# Any2Primus Joint3 (heads 0=DINOv2, 1=DINOv3, 2=PE-336)
for PAIR in "0:dinov2" "1:dinov3" "2:pe336"; do
  HEAD="${PAIR%%:*}"; TAG="${PAIR##*:}"
  python scripts/eval/eval_retrieval.py \
      --manifest "$MANIFEST" --model student \
      --checkpoint runs/stage2/joint3/best.pt --head-index "$HEAD" \
      --text-checkpoint "runs/stage1/${TAG}_cont2/best.pt" \
      --text-config "configs/stage1/${TAG}_cont20.yaml" \
      --mlarray-root data/ct_rate_mlarray \
      --out "results/table1/joint3_${TAG}.json" \
      --embeddings-out "results/table1/joint3_${TAG}.npz"
done

# 10,000 patient-clustered bootstrap 95% CIs (single & paired Student - Teacher)
python scripts/eval/bootstrap_retrieval.py \
    --first results/table1/joint3_dinov2.npz \
    --second results/table1/teacher_dinov2.npz \
    --replicates 10000 --seed 20260812 \
    --out results/table1/bootstrap_student_vs_teacher.json

# Deployment cost: Params, TFLOPs, peak GPU memory (batch size 1)
python scripts/eval/benchmark_efficiency.py \
    --model teacher --checkpoint runs/stage1/dinov2_cont2/best.pt \
    --config configs/stage1/dinov2_cont20.yaml --num-slices 96 \
    --repeats 100 --warmup 10 --out results/table1/eff_teacher.json

python scripts/eval/benchmark_efficiency.py \
    --model student --checkpoint runs/stage2/joint3/best.pt \
    --input-shape 160,160,160 --repeats 100 --warmup 10 \
    --out results/table1/eff_student.json
```

### Table 2 — Mechanism Interventions (Internal 1,516-Volume Validation Pool)

**Table 2a — Direct 3D PrimusV3-S & Inflated 2D-to-3D controls:**

```bash
# Attach report strings to the 2-mm 160^3 volume cache once
python scripts/data/attach_reports_to_cache.py \
    --cache-dir data/cache_2mm160 --mlarray-root data/ct_rate_mlarray

# Direct 3D, 8 samples/step
python scripts/train/train_direct_3d_clip.py --config configs/ablations/direct3d_n8.yaml

# Direct 3D, 512 samples/step (GradCache + all-gather)
torchrun --nproc_per_node=4 scripts/train/train_direct_3d_clip.py \
    --config configs/ablations/direct3d_n512.yaml \
    --set training.grad_accumulation=16

# Direct 3D, 512 samples/step + weight decay 0.05 + 3D & text augmentation (2 seeds)
for SEED in 20260812 3407; do
  torchrun --nproc_per_node=4 scripts/train/train_direct_3d_clip.py \
      --config configs/ablations/direct3d_n512_reg.yaml \
      --set training.grad_accumulation=16 \
      --set "training.seed=${SEED}" \
      --set "output.dir=runs/ablations/direct3d_n512_reg_s${SEED}"
done

# Inflated 2D DINOv2 weights in 3D
python scripts/train/train_inflated_3d_clip.py --config configs/ablations/inflated3d.yaml
```

**Table 2b — Teacher resolution & multi-view orbit average:**

```bash
# Native 1-mm input vs student 2-mm input
python scripts/eval/eval_teacher_resolution.py \
    --config configs/stage1/dinov2_cont20.yaml \
    --checkpoint runs/stage1/dinov2_cont2/best.pt \
    --mlarray-root data/ct_rate_mlarray \
    --out results/table2/teacher_resolution.json

# Single sampled view vs 4-view and 16-view augmentation orbit average
python scripts/eval/eval_teacher_orbit.py \
    --teacher-config configs/stage1/dinov2_cont20.yaml \
    --teacher-checkpoint runs/stage1/dinov2_cont2/best.pt \
    --mlarray-root data/ct_rate_mlarray \
    --n-values 1,4,16 --out results/table2/teacher_orbit.json
```

**Table 2c & Figure 1c — Student volumetric craniocaudal z-order interventions:**

```bash
python scripts/eval/eval_student_zorder.py \
    --teacher-config configs/stage1/dinov2_cont20.yaml \
    --teacher-checkpoint runs/stage1/dinov2_cont2/best.pt \
    --student-checkpoint runs/stage2/single_dinov2_global/best.pt \
    --mlarray-root data/ct_rate_mlarray \
    --modes none,reverse,blocks,shuffle \
    --out results/table2/student_zorder.json
```

### Figure 1a & Section 5.2 — 2D Prior Scaling, Frozen Probes, LoRA vs Full FT, CKA & Stable Rank

**Figure 1a — Compute-matched data scaling (DINOv2 vs random initialization, 1,840 steps):**

```bash
for N in 500 1500 4700 15000 null; do
  for PRE in true false; do
    python scripts/train/train_teacher.py \
        --config configs/ablations/data_scaling.yaml \
        --set "dataset.max_train_samples=${N}" \
        --set "model.pretrained=${PRE}" \
        --set "output.dir=runs/ablations/scaling_n${N}_pre${PRE}"
  done
done
```

**Section 5.2 — Frozen prior probes (effective dimension, slice z-position $R^2$, organ-grid macro-F1):**

```bash
# Effective dimension & craniocaudal position R^2 (DINOv2 ViT-L vs random ViT-L)
python scripts/eval/probe_frozen_prior.py --backbone dinov2_vit_l --mlarray-root data/ct_rate_mlarray --out-dir results/prior_probes
python scripts/eval/probe_frozen_prior.py --backbone dinov2_vit_l --random --mlarray-root data/ct_rate_mlarray --out-dir results/prior_probes
python scripts/eval/analyze_frozen_prior.py --in-dir results/prior_probes --out results/prior_probes/summary.json

# Organ-grid macro-F1 probe (requires --include-seg TotalSegmentator masks)
python scripts/eval/probe_frozen_organs.py --backbone dinov2_vit_l --mlarray-root data/ct_rate_mlarray --out results/prior_probes/organ_probe.json
python scripts/eval/probe_frozen_organs.py --backbone dinov2_vit_l --random --mlarray-root data/ct_rate_mlarray --out results/prior_probes/organ_probe.json
```

**Section 5.2 — Visual LoRA vs frozen vs full fine-tuning, Linear CKA & LoRA stable rank:**

```bash
# 10k-study controlled vision-tuning comparison
python scripts/train/train_teacher.py --config configs/ablations/dinov2_lora_r8.yaml
python scripts/train/train_teacher.py --config configs/ablations/dinov2_frozen.yaml
python scripts/train/train_teacher.py --config configs/ablations/dinov2_full_ft.yaml

# Layer-wise Linear CKA (pristine vs adapted DINOv2) & LoRA stable rank
python scripts/eval/analyze_lora_cka.py \
    --checkpoint runs/stage1/dinov2_cont2/best.pt \
    --mlarray-root data/ct_rate_mlarray \
    --out results/prior_probes/lora_cka.json

python scripts/eval/analyze_lora_rank.py \
    --checkpoint runs/stage1/dinov2_cont2/best.pt \
    --out results/prior_probes
```

### Table 3 — Which Aligned Targets Transfer?

Internal validation retrieval (`mean_R@1`) and dense spatial token cosine (`dense_cosine`) are logged directly during Stage 2 training (`scripts/train/distill_single.py` and `scripts/train/distill_joint3.py`). To re-evaluate on the immutable 1,516-volume internal validation manifest (`data/manifests/anymc3d_internal_val_dedup_findings_impression.json`), run `scripts/eval/eval_retrieval.py` with that manifest.

### Table 4 — External INSPECT CTPA Retrieval (First 1,000 Studies)

Obtain the INSPECT dataset from [Stanford AIMI](https://stanfordaimi.azurewebsites.net/datasets/35982908-29c0-4a34-a970-70940343a4d3) (`full/` containing `CTPA/*.nii.gz`, `study_mapping_20250611.tsv`, `impressions_20250611.tsv`), then prepare and evaluate:

```bash
python scripts/data/prepare_inspect_1000.py \
    --source /path/to/inspect/full \
    --output-root data/inspect_1000 --workers 8

# Slice teacher / DINOv2
python scripts/eval/eval_retrieval.py \
    --manifest data/inspect_1000/manifest.json --model teacher \
    --checkpoint runs/stage1/dinov2_cont2/best.pt \
    --config configs/stage1/dinov2_cont20.yaml \
    --mlarray-root data/inspect_1000 \
    --out results/table4/teacher_dinov2.json

# Any2Primus Joint3 / PE (head 2)
python scripts/eval/eval_retrieval.py \
    --manifest data/inspect_1000/manifest.json --model student \
    --checkpoint runs/stage2/joint3/best.pt --head-index 2 \
    --text-checkpoint runs/stage1/pe336_cont2/best.pt \
    --text-config configs/stage1/pe336_cont20.yaml \
    --mlarray-root data/inspect_1000 \
    --out results/table4/joint3_pe.json
```

### Table 5 — CT-RATE 18-Finding Classification

```bash
# 1) Attach 18-finding labels to the 2-mm cache and build the official 3,039-volume validation cache
python scripts/data/attach_labels_to_cache.py \
    --cache-dir data/cache_2mm160 \
    --mlarray-root data/ct_rate_mlarray \
    --out data/cache_2mm160_labeled

python scripts/data/prepare_ctrate_official_val.py \
    --nifti-root data/ct_rate_raw/dataset \
    --labels-csv data/ct_rate_raw/dataset/multi_abnormality_labels/valid_predicted_labels.csv \
    --out-dir data/ctrate_official_val_2mm160 --workers 8

# 2) Zero-shot 18-finding classification
python scripts/eval/eval_zeroshot_cls.py \
    --checkpoint runs/stage2/joint3/best.pt --head-index 0 \
    --text-checkpoint runs/stage1/dinov2_cont2/best.pt \
    --text-config configs/stage1/dinov2_cont20.yaml \
    --volume-cache data/ctrate_official_val_2mm160 \
    --labels-cache data/ctrate_official_val_2mm160 \
    --split valid --prompt-template condition_not_condition \
    --out results/table5/zeroshot.json

# 3) Frozen linear probe (47,142 / 3,039 split)
python scripts/eval/train_cls_probe.py \
    --checkpoint runs/stage2/joint3/best.pt \
    --cache-dir data/cache_2mm160_labeled \
    --out-dir results/table5/linear_probe \
    --input-shape 160,160,160 --epochs 5 --lr 3e-4 --warmup-epochs 2

# 4) Full fine-tuning
python scripts/train/distill_single.py \
    --supervised --init-from runs/stage2/joint3/best.pt \
    --cache-dir data/cache_2mm160_labeled \
    --out-dir results/table5/full_ft \
    --input-shape 160,160,160 --epochs 30 --batch-size 4 --lr 3e-4 \
    --warmup-epochs 2 --eval-every 1 --ema-decay 0.999 --tta --seed 20260713
```

### Table 6 — RAD-ChestCT 14-Finding Classification (Official 2,286 / 984 / 360 Split)

Obtain the public RAD-ChestCT `.npz` scans from [Zenodo / Duke RAD-ChestCT](https://zenodo.org/records/6406114), then prepare the official 14-finding split and evaluate:

```bash
python scripts/data/prepare_radchestct.py \
    --labels-csv data/radchestct/rad_chestct_labels.csv --download-labels \
    --scans-root /path/to/radchestct_npz \
    --out-dir data/radchestct_prepared --workers 8

# Zero-shot (Joint3 PE head = head 2)
python scripts/eval/eval_zeroshot_cls.py \
    --checkpoint runs/stage2/joint3/best.pt --head-index 2 \
    --text-checkpoint runs/stage1/pe336_cont2/best.pt \
    --text-config configs/stage1/pe336_cont20.yaml \
    --volume-cache data/radchestct_prepared/primus_2mm_160 \
    --labels-cache data/radchestct_prepared/primus_2mm_160 \
    --split test --label-names-json data/radchestct_prepared/label_names.json \
    --prompt-template condition_not_condition --bootstrap-replicates 1000 \
    --out results/table6/joint3_zs_pe.json

# Linear probe, LoRA, and Full fine-tuning (5 epochs)
for MODE in linear lora full; do
  python scripts/eval/train_cls_transfer.py \
      --checkpoint runs/stage2/joint3/best.pt \
      --cache-dir data/radchestct_prepared/primus_2mm_160 \
      --labels-cache data/radchestct_prepared/primus_2mm_160 \
      --label-names-json data/radchestct_prepared/label_names.json \
      --out-dir "results/table6/joint3_${MODE}" \
      --mode "${MODE}" --epochs 5 --batch-size 1 --grad-accum 8 \
      --max-train-samples 2286 --max-valid-samples 984 --max-test-samples 360 \
      --input-shape 160,160,160 --encoder-lr 3e-5 --lr 3e-4 --warmup-epochs 1
done
```

### Table 7 — CT-RATE 117-Class Segmentation Transfer

Requires CT-RATE TotalSegmentator masks downloaded with `--include-seg` in Section 1.1:

```bash
# 1) Build 2-mm 64^3 117-class segmentation mask cache (9,908 train / 500 val)
python scripts/data/prepare_ctrate_seg_masks.py \
    --kind shape160_resample2mm \
    --image-cache data/cache_2mm160 \
    --raw-root data/ct_rate_mlarray \
    --out-dir data/seg_masks_2mm \
    --max-train 9908 --max-valid 500 --target-size 64 --workers 8

# 2) Frozen 1x1x1 pixel probe & full 30-epoch encoder+decoder tuning (global vs dense 2-mm student)
for VARIANT in single_dinov2_global single_dinov2_dense; do
  for MODE in probe full; do
    python scripts/eval/train_seg_transfer.py \
        --kind distilled --mode "${MODE}" \
        --checkpoint "runs/stage2/${VARIANT}/best.pt" \
        --image-cache data/cache_2mm160 \
        --mask-cache data/seg_masks_2mm \
        --out-dir "results/table7/${VARIANT}_${MODE}" \
        --epochs 30 --batch-size 1 --grad-accum 8 --input-shape 160,160,160 \
        --encoder-lr 3e-5 --lr 3e-4 --warmup-epochs 2 --resume auto
  done
done
```

---

## 4. External Baselines (Optional)

The `scripts/baselines/` directory contains standalone scripts to reproduce the released-checkpoint rows of CT-CLIP, COLIPRI (`microsoft/colipri`), Jolia (`raidium/Jolia`), and RadFinder (`lmb-freiburg/radfinder`) under our exact CT-RATE, INSPECT, and RAD-ChestCT protocols. Because each external model pins distinct library versions, install each baseline in its own virtual environment following its upstream repository instructions:

- **CT-CLIP:** `git clone https://github.com/ibrahimethemhamamci/CT-CLIP` (`pip install -e transformer_maskgit -e CT_CLIP`)
- **COLIPRI:** `pip install colipri==0.1.3` (note: Table 1 also notes evaluation of the checkpoint implementation provided by the COLIPRI authors)
- **RadFinder:** `git clone https://github.com/lmb-freiburg/radfinder` (`pip install -e .`)
- **Jolia:** uses standard `transformers` with `raidium/Jolia`

Download the pinned public baseline snapshots once:

```bash
python scripts/baselines/download_baselines.py --out data/external_baselines
```

Then extract native-preprocessing features and evaluate retrieval or RAD-ChestCT classification:

```bash
# Example: Jolia retrieval on the 1,493-volume CT-RATE test pool
python scripts/baselines/extract_features.py \
    --model jolia --manifest "$MANIFEST" --mlarray-root data/ct_rate_mlarray \
    --hf-model data/external_baselines/jolia_snapshot \
    --out results/baselines/features/jolia

python scripts/baselines/eval_retrieval.py \
    --model jolia --manifest "$MANIFEST" \
    --feature-dir results/baselines/features/jolia \
    --hf-model data/external_baselines/jolia_snapshot \
    --output results/baselines/ctrate_jolia.json
```

---

## Citation

If you find this code or paper useful, please cite:

```bibtex
@inproceedings{zimmerer2027any2primus,
  title     = {Use the 2D Prior, Deploy the 3D Model: Cross-Dimensional Distillation for CT--Report Pretraining},
  author    = {Zimmerer, David},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```

## License

This repository is released under the [Apache 2.0 License](LICENSE). Third-party pretrained backbones, datasets (CT-RATE, INSPECT, RAD-ChestCT), and external baseline checkpoints remain governed by their respective licenses.
