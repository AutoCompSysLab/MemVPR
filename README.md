<div align="center">

# MemVPR: A Plug-In Token Memory for Sequence-Aware Visual Place Recognition

**RiTA 2026** *(Official PyTorch Implementation — DINOv2 + SALAD)*

<!-- Update author list and links before publication -->
[Seonmo Kim](https://github.com/Seonmo-Kim-GIST)<sup>1</sup> *(update co-authors before release)*<br>
<sup>1</sup>Gwangju Institute of Science and Technology (GIST)

[![Conference](https://img.shields.io/badge/RiTA-2026-1f6feb?style=flat-square)](#citation)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab?style=flat-square&logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](#installation)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue?style=flat-square)](LICENSE)

[Overview](#overview) &bull;
[Key Results](#results) &bull;
[Qualitative Results](#qualitative-results) &bull;
[Installation](#installation) &bull;
[Datasets](#datasets) &bull;
[Usage](#usage) &bull;
[Plug-In API](#plug-in-api) &bull;
[Citation](#citation)

<br>

<img src="assets/overview.png" alt="Overview of MemVPR" width="960"/>

<p><em>
<strong>Figure 1. Overview of MemVPR.</strong> A frozen single-image VPR pipeline (backbone + descriptor head, blue snowflake) is augmented with a training-free fixed-size <strong>Token Memory</strong> and a lightweight trainable fusion block, <strong>MemFormer</strong> (orange flame). Dual-level identity-initialized stabilization preserves the strong single-image operating point while injecting temporal context with bounded overhead.
</em></p>

</div>

---

## News

- **[2026-12]** Released the official PyTorch implementation of **MemVPR** (DINOv2 + SALAD plug-in) for **RiTA 2026**.

---

## Overview

Single-image Visual Place Recognition (VPR) systems built on self-supervised Transformer backbones achieve strong spatial representations, yet fail to leverage temporal continuity in sequential robotic streams (e.g., occlusions, degraded viewpoints, extreme seasonal shifts). Conversely, full-sequence spatio-temporal encoders incur high computational cost that scales with sequence length and risk perturbing the pretrained representation.

**MemVPR** takes a lightweight plug-in approach: it keeps both the single-image backbone $f(\cdot)$ and the descriptor aggregation head $g(\cdot)$ **completely frozen**, and introduces three core components:

1. **Fixed-Size Selective Token Memory** ([`models/memvpr/tokenmem.py`](models/memvpr/tokenmem.py))
   At each step $t$, candidate patch tokens from the previous memory $\mathcal{M}_{t-1}$ and previous enhanced frame $\tilde{Y}_{t-1}$ are scored with a **training-free** rule combining CLS-conditioned relevance, redundancy suppression (novelty) against the current frame, and exponential temporal decay:

   $$s_t(z) = \Big(\alpha\, r_t(z) + (1 - \alpha)\, n_t(z)\Big)\, \exp(\beta \tau)$$

   where $r_t(z) = \cos(\widehat{x_t^{\mathrm{cls}}}, \hat{x})$, $n_t(z) = 1 - \max_{y \in Y_t} \cos(\hat{y}, \hat{x})$, and only the top-$M$ tokens are retained (default $M = 128$, $\alpha = 0.8$, $\beta = \ln 0.9$). Because $M$ is fixed, per-step temporal overhead is bounded regardless of history length.

2. **MemFormer Hybrid Fusion** ([`models/memvpr/memformer.py`](models/memvpr/memformer.py))
   Current tokens $X_t = [x_t^{\mathrm{cls}}; Y_t]$ query the concatenation of memory and current tokens $[M_t; X_t]$ via multi-head attention augmented with **parameter-free spatio-temporal Fourier positional encoding** (encoding normalized patch coordinates $(u, v) \in [0, 1]^2$ and temporal lag $\tau / \tau_0$, $\tau_0 = 16$).

3. **Dual-Level Identity-Initialized Stabilization** ([`models/memvpr/memformer.py`](models/memvpr/memformer.py), [`vpr_model.py`](vpr_model.py))
   - **Feature level:** Zero-initialized attention/FFN output projections paired with channel-wise sigmoid gates (bias initialized to $-2.0$), so MemFormer starts as an exact identity map.
   - **Descriptor level:** Learnable residual interpolation between the frozen baseline descriptor $d_0$ and the sequence-enhanced descriptor $d_1$:

   $$\lambda = \sigma(\ell), \qquad d = \mathrm{norm}\big((1 - \lambda)\, d_0 + \lambda\, d_1\big)$$

<details>
<summary><strong>Why Plug-In Token Memory? (Motivation Comparison)</strong></summary>
<br>
<div align="center">
  <img src="assets/motivation.png" alt="Motivation of MemVPR" width="520"/>
  <p><em>Comparison of (a) single-image VPR, (b) full-sequence VPR encoders, and (c) MemVPR with compact selective Token Memory.</em></p>
</div>
</details>

---

## Results

### Main Sequential VPR Benchmark (Table I)

Recall@K (%) on **MSLS Sequence**, **Oxford RobotCar**, and **Nordland** (Summer &rarr; Winter), together with peak GPU memory and mean inference latency measured on MSLS Sequence.

| Method | MSLS R@1 | MSLS R@5 | MSLS R@10 | Oxford R@1 | Oxford R@5 | Oxford R@10 | Nordland R@1 | Nordland R@5 | Nordland R@10 | Mem (MB) | Time (ms) | &Delta; Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Dedicated Sequence-Based VPR Models ($T=5$, native resolution)* | | | | | | | | | | | | |
| SeqVLAD | 89.0 | 92.5 | 94.3 | 87.5 | 95.3 | 97.9 | 42.4 | 58.1 | 65.1 | 840.3 | 97.2 | &ndash; |
| Spatio-Temporal SeqVPR | 77.2 | 82.3 | 84.9 | 88.9 | 95.6 | 97.6 | **74.9** | **83.5** | **86.1** | 1722.1 | 425.7 | &ndash; |
| *Frozen Single-Image VPR Backbones ($T=3$, $224 \times 224$)* | | | | | | | | | | | | |
| DINOv2 SALAD | 89.9 | 93.9 | 95.5 | 92.2 | 97.5 | 98.7 | 59.8 | 75.4 | 80.9 | <u>593.0</u> | **87.6** | &ndash; |
| **+ MemVPR (Ours)** | 90.8 *(+0.9)* | <u>94.6</u> | 95.7 | <u>92.4</u> *(+0.2)* | 97.5 | 98.7 | 67.4 *(+7.6)* | 80.4 | 84.9 | 611.6 | 99.2 | +13.2% |
| ImAge<sup>&dagger;</sup> | <u>91.1</u> | 94.4 | <u>95.8</u> | 92.2 | **97.9** | **98.9** | 66.8 | 81.5 | 84.9 | **475.5** | <u>88.7</u> | &ndash; |
| **+ MemVPR (Ours)**<sup>&dagger;</sup> | **92.5** *(+1.4)* | **95.3** | **96.1** | **92.7** *(+0.5)* | <u>97.7</u> | <u>98.8</u> | <u>69.1</u> *(+2.3)* | <u>82.0</u> | <u>85.9</u> | 620.5 | 118.1 | +33.1% |

> **Notes:**
> - **Bold** and <u>underline</u> denote best and second-best results per column. SeqVLAD and Spatio-Temporal SeqVPR are evaluated at their original operating points ($T=5$, native resolution); resource figures reflect an operating-point comparison.
> - <sup>&dagger;</sup>This repository releases the **DINOv2 + SALAD** codebase. `TokenMemory` and `MemFormer` are self-contained modules that can be inserted into any ViT-based backbone (see [Plug-In API](#plug-in-api)).

<details>
<summary><strong>Ablation Studies (Tables II–IV on Nordland)</strong></summary>

#### Table II — Fine-Tuned SALAD Aggregator (3 Independent Runs)

| Method | Run 1 (R@1/5/10) | Run 2 (R@1/5/10) | Run 3 (R@1/5/10) | **Average (R@1 / R@5 / R@10)** |
| :--- | :---: | :---: | :---: | :---: |
| DINOv2 SALAD | 71.45 / 83.33 / 86.80 | 71.10 / 83.31 / 86.73 | 71.66 / 83.31 / 86.70 | 71.40 / 83.32 / 86.74 |
| **DINOv2 SALAD + MemVPR** | 72.07 / 83.91 / 86.72 | 71.78 / 83.77 / 87.10 | 71.65 / 83.18 / 86.42 | **71.83 / 83.62 / 86.75** |

#### Table III — Token Memory Capacity $M$

| Memory Size $M$ | R@1 | R@5 | R@10 |
| :---: | :---: | :---: | :---: |
| 0 | 66.12 | 79.73 | 84.12 |
| **128** | **67.40** | **80.44** | **84.90** |
| 256 | 67.22 | 80.17 | 84.48 |
| 512 | 65.79 | 79.27 | 83.91 |

#### Table IV — Descriptor-Level Interpolation ($T=3, M=256$)

| Method | R@1 | R@5 | R@10 |
| :--- | :---: | :---: | :---: |
| DINOv2 SALAD | 59.84 | 75.36 | 80.93 |
| + MemVPR w/o desc mixing ($d = \mathrm{norm}(d_1)$) | 60.50 | 76.33 | 81.68 |
| **+ MemVPR (full)** | **67.22** | **80.17** | **84.48** |
| *Gain (Full &minus; w/o mixing)* | *+6.72* | *+3.84* | *+2.80* |

</details>

---

## Qualitative Results

<div align="center">
  <img src="assets/qualitative.jpg" alt="Qualitative retrieval comparison" width="920"/>
  <p><em><strong>Qualitative top-1 retrieval comparison</strong> on MSLS, Oxford RobotCar, and Nordland. Green borders indicate correct matches; red borders indicate failures.</em></p>
</div>

<details>
<summary><strong>Mechanism-Level Token Memory Visualization (Relevance &amp; Novelty Maps)</strong></summary>
<br>
<div align="center">
  <img src="assets/visualization.jpg" alt="Token memory relevance and novelty visualization" width="820"/>
  <p><em>Visualization of CLS-conditioned relevance, novelty against the current frame, and retained Token Memory patches supporting out-of-view landmark retrieval.</em></p>
</div>
</details>

---

## Installation

Tested on Linux with Python 3.10, PyTorch 2.1.0, CUDA 12.1, and PyTorch Lightning 2.1.2 (single NVIDIA RTX 3090 24 GB).

### 1. Clone and Create Environment

```bash
git clone https://github.com/Seonmo-Kim-GIST/MemVPR.git
cd MemVPR

conda env create -f environment.yml
conda activate memvpr
```

Or install into an existing PyTorch (CUDA) environment via `pip`:

```bash
pip install -r requirements.txt
```

> **Note on FAISS:** `environment.yml` and `requirements.txt` install `faiss-cpu` by default for portability (CPU `IndexFlatIP` is used by default in our scripts). If you prefer GPU indexing, replace it with a `faiss-gpu` build matching your CUDA version (e.g., `faiss-gpu==1.7.2`).

### 2. Download Pretrained Single-Image Backbone (DINOv2 + SALAD)

MemVPR starts from the official frozen `DINOv2 ViT-B/14 + SALAD` checkpoint (`serizba/salad` v1.0.0):

```bash
mkdir -p weights
wget -O weights/dino_salad.ckpt \
  https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt
```

---

## Datasets

We evaluate on three sequential VPR benchmarks:

| Dataset | Split / Sequence Protocol | Source |
| :--- | :--- | :--- |
| **MSLS** | `vg-transformers` / sequence format (`train/`, `val/`), $T=3$ | [Mapillary SLS](https://github.com/FrederikWarburg/mapillary_sls) |
| **Nordland** | Chronological 60 / 20 / 20 split (`summer/` ref, `winter/` query), $\pm 2$ frame tolerance | [Nordland](https://surfdrive.surf.nl/files/index.php/s/sbZRXzYe3l0v67W) |
| **Oxford RobotCar** | Sequential 2 m-sampled formatted splits (`train/`, `val/`, `test/`) | [Oxford RobotCar](https://robotcar-dataset.robots.ox.ac.uk/) |

Point scripts to your local data via CLI flags (`--dataset_root`) or environment variables:

```bash
export MSLS_ROOT=/path/to/MSLS_vgt
export NORDLAND_ROOT=/path/to/Nordland_raw
export OXFORD_ROOT=/path/to/Oxford_RobotCar
```

If neither is provided, scripts default to `./data/{MSLS_vgt,Nordland_raw,Oxford_RobotCar}`.

---

## Usage

### Default Training Hyperparameters

| Parameter | Default | Description |
| :--- | :---: | :--- |
| Backbone / Head | `dinov2_vitb14` + `SALAD` | Frozen (8,448-D descriptor) |
| Input size | `224 x 224` | Bilinear resize + ImageNet norm |
| Sequence length $T$ | `3` | Causal consecutive RGB frames (`--seq_len`) |
| Memory size $M$ | `128` | Fixed Token Memory capacity (`--mem_size`) |
| Scoring $\alpha$, $\beta$ | `0.8`, $\ln 0.9$ | Relevance–novelty balance (`--imp_rate`) &amp; temporal decay |
| MemFormer | $d=768$, 8 heads, dropout `0.1` | Zero-init residual projections, gate bias `-2.0` |
| Initial logit $\ell$ | `-3.0` | Descriptor mix $\lambda = \sigma(\ell) \approx 0.047$ |
| Optimizer / Loss | `AdamW` + `MultiSimilarityLoss` | `lr=1e-4`, `wd=1e-4`, `batch_size=8`, `nNeg=10`, AMP `fp16` |

### 1. Training

Train MemVPR (`MemFormer` + interpolation scalar $\ell$) on top of frozen DINOv2 + SALAD:

```bash
# Oxford RobotCar
python main.py \
  --dataset Ox \
  --dataset_root /path/to/Oxford_RobotCar \
  --ckpt_path weights/dino_salad.ckpt \
  --seq_len 3 --mem_size 128 --imp_rate 0.8 \
  --batch_size 8 --lr 1e-4 --max_epochs 200

# MSLS
python main.py \
  --dataset MSLS \
  --dataset_root /path/to/MSLS_vgt \
  --ckpt_path weights/dino_salad.ckpt \
  --seq_len 3 --mem_size 128 --imp_rate 0.8 \
  --batch_size 8 --lr 1e-4 --max_epochs 200

# Nordland (Summer -> Winter)
python main.py \
  --dataset Nord \
  --dataset_root /path/to/Nordland_raw \
  --ckpt_path weights/dino_salad.ckpt \
  --seq_len 3 --mem_size 128 --imp_rate 0.8 \
  --batch_size 8 --lr 1e-4 --max_epochs 200
```

Logs and top-3 checkpoints (monitored by validation `R@1`) are saved under `./logs_seq/` (configurable via `--save_dir`).

### 2. Evaluation

Evaluate a single MemVPR checkpoint:

```bash
python eval.py \
  --ckpt_path logs_seq/lightning_logs/version_0/checkpoints/best.ckpt \
  --val_datasets MSLS_seq \
  --dataset_root /path/to/MSLS_vgt \
  --image_size 224 224 \
  --seq_len 3 --mem_size 128 --mem_imp_rate 0.8 \
  --batch_size 64
```

### 3. Baseline vs. MemVPR Comparison &amp; Qualitative Cases

Compare a frozen baseline checkpoint against a MemVPR checkpoint and dump qualitative grids (`failure_cases_compare/<dataset>/`):

```bash
python eval_compare.py \
  --ckpt_base weights/dino_salad.ckpt \
  --ckpt_mem logs_seq/lightning_logs/version_0/checkpoints/best.ckpt \
  --val_datasets MSLS_seq Oxford Nordland \
  --image_size 224 224 \
  --seq_len 3 --mem_size 128 --mem_imp_rate 0.8 \
  --batch_size 64 --do_cases --topk_case 10 --n_cases 5
```

### 4. Dump Top-K Retrieval Indices

Save top-$K$ predictions and metadata (`*.npy`, `*.pkl`, `*_meta.json`) under `topk_dumps/`:

```bash
python topk.py \
  --ckpt logs_seq/lightning_logs/version_0/checkpoints/best.ckpt \
  --dataset msls \
  --dataset_root /path/to/MSLS_vgt \
  --seq_len 3 --resize 224 224 --k 10 \
  --out_dir topk_dumps --tag memvpr_msls
```

### 5. Runtime &amp; Peak Memory Benchmark

```bash
python bench.py
```

---

## Plug-In API

`TokenMemory` and `MemFormer` have zero dataset/Lightning coupling and can be dropped into any frozen Vision Transformer VPR pipeline:

```python
import torch
from models.memvpr.tokenmem import TokenMemory
from models.memvpr.memformer import MemFormer

B, T, H, W, D = 4, 3, 16, 16, 768
device = "cuda"

memory = TokenMemory(size=128, dim=D, imp_rate=0.8, device=device)
memformer = MemFormer(d=D, n_heads=8, drop_rate=0.1).to(device)
memory.reset(B=B, device=device)

prev_enh = None
for t in range(T):
    # Replace with frozen backbone outputs for frame t:
    cls_tok = torch.randn(B, 1, D, device=device)        # [B, 1, D]
    patch_tok = torch.randn(B, H * W, D, device=device)  # [B, N, D]

    cand_prev = patch_tok if prev_enh is None else prev_enh
    memory.update_mem(prev_val=cand_prev, cur_val=patch_tok, cur_feat=cls_tok, H=H, src_t=t)

    cur_tokens = torch.cat([cls_tok, patch_tok], dim=1)  # [B, 1 + N, D]
    enh_cls, enh_patches = memformer(cur_tokens, memory, H=H)
    prev_enh = enh_patches.detach()
```

---

## Repository Structure

```text
MemVPR/
├── assets/                     # Paper figures used in README
├── dataloaders/                # Sequential MSLS, Nordland, and Oxford RobotCar dataloaders
│   ├── MapillaryDataloader.py
│   ├── NordlandDataloader.py
│   ├── OxfordDataloader.py
│   ├── dataset.py
│   └── val/
├── models/
│   ├── memvpr/
│   │   ├── tokenmem.py         # Training-free fixed-size TokenMemory
│   │   └── memformer.py        # MemFormer hybrid attention + Fourier PE + gated residuals
│   ├── backbones/              # DINOv2 / ResNet backbones
│   ├── aggregators/            # SALAD and baseline aggregators
│   └── helper.py
├── utils/                      # Losses, validation recalls, logging utilities
├── vpr_model.py                # PyTorch Lightning VPRModel with MemVPR integration
├── main.py                     # Training entry point
├── eval.py                     # Single-checkpoint evaluation script
├── eval_compare.py             # Baseline vs. MemVPR comparison + qualitative case dump
├── topk.py                     # Top-K retrieval result dumper
├── failure.py                  # Qualitative failure-case grid rendering utilities
├── bench.py                    # CUDA latency and peak GPU memory benchmark
├── hubconf.py                  # Upstream SALAD Torch Hub entry point
├── environment.yml             # Conda environment specification
├── requirements.txt            # Pip dependencies
└── LICENSE                     # GPL-3.0 license
```

---

## Citation

If you find **MemVPR** useful in your research, please consider starring this repository and citing our paper:

```bibtex
@inproceedings{kim2026memvpr,
  title     = {MemVPR: A Plug-In Token Memory for Sequence-Aware Visual Place Recognition},
  author    = {Kim, Seonmo and TODO},
  booktitle = {International Conference on Robot Intelligence Technology and Applications (RiTA)},
  year      = {2026}
}
```

---

## Acknowledgements

This repository builds upon and adapts components from:
- [DINOv2 SALAD](https://github.com/serizba/salad) (base training/evaluation framework and aggregator)
- [MixVPR](https://github.com/amaralibey/MixVPR) &amp; [GSV-Cities](https://github.com/amaralibey/gsv-cities)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [ImAge](https://github.com/Lu-Feng/ImAge)

## License

This project is released under the **GNU General Public License v3.0** ([LICENSE](LICENSE)), inherited from the upstream [DINOv2 SALAD](https://github.com/serizba/salad) codebase.
