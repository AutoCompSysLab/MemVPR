<div align="center">

# MemVPR: A Plug-In Token Memory for Sequence-Aware Visual Place Recognition

Official PyTorch implementation (**RiTA 2026**)

[![Conference](https://img.shields.io/badge/RiTA-2026-1f6feb?style=flat-square)](#citation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](#setup)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue?style=flat-square)](LICENSE)

<br>

<img src="assets/overview.png" alt="Overview of MemVPR" width="880"/>

</div>

## Overview

**MemVPR** is a lightweight plug-in module that adds sequence-awareness to frozen single-image Visual Place Recognition (VPR) models without full-sequence spatio-temporal encoding. Keeping the pretrained backbone and descriptor head frozen, it consists of:

- **Token Memory** ([`models/memvpr/tokenmem.py`](models/memvpr/tokenmem.py)): A fixed-size memory buffer updated with a training-free scoring rule combining CLS-conditioned relevance, novelty against the current frame, and exponential temporal decay.
- **MemFormer** ([`models/memvpr/memformer.py`](models/memvpr/memformer.py)): A hybrid attention block with parameter-free spatio-temporal Fourier positional encoding that fuses retained memory tokens with the current frame.
- **Identity-Initialized Stabilization** ([`vpr_model.py`](vpr_model.py)): Zero-initialized gated residuals at the token level and learnable residual interpolation at the descriptor level to preserve the frozen baseline operating point.

## Results

Recall@1 / R@5 / R@10 (%) on sequential VPR benchmarks ($T=3$, $224 \times 224$ for single-image backbones and MemVPR):

| Method | MSLS Sequence | Oxford RobotCar | Nordland |
| :--- | :---: | :---: | :---: |
| DINOv2 SALAD | 89.9 / 93.9 / 95.5 | 92.2 / 97.5 / 98.7 | 59.8 / 75.4 / 80.9 |
| **DINOv2 SALAD + MemVPR** | **90.8** / **94.6** / **95.7** | **92.4** / 97.5 / 98.7 | **67.4** / **80.4** / **84.9** |
| ImAge | 91.1 / 94.4 / 95.8 | 92.2 / **97.9** / **98.9** | 66.8 / 81.5 / 84.9 |
| **ImAge + MemVPR** | **92.5** / **95.3** / **96.1** | **92.7** / 97.7 / 98.8 | **69.1** / **82.0** / **85.9** |

> *This repository contains the DINOv2 + SALAD implementation. See the paper for full comparisons against dedicated sequence models (`SeqVLAD`, `Spatio-Temporal SeqVPR`), latency/memory overhead, and ablations.*

## Setup

```bash
git clone https://github.com/Seonmo-Kim-GIST/MemVPR.git
cd MemVPR

conda env create -f environment.yml
conda activate memvpr
# or: pip install -r requirements.txt
```

> `faiss-cpu` is installed by default; install a CUDA-matched `faiss-gpu` build if needed.

Download the pretrained frozen **DINOv2 + SALAD** checkpoint:

```bash
mkdir -p weights
wget -O weights/dino_salad.ckpt \
  https://github.com/serizba/salad/releases/download/v1.0.0/dino_salad.ckpt
```

## Datasets

Download the desired sequential benchmarks:
- [MSLS](https://github.com/FrederikWarburg/mapillary_sls) (`train/`, `val/` sequence format)
- [Nordland](https://surfdrive.surf.nl/files/index.php/s/sbZRXzYe3l0v67W) (`summer/`, `winter/`)
- [Oxford RobotCar](https://robotcar-dataset.robots.ox.ac.uk/) (2 m-sampled formatted `train/`, `val/`, `test/`)

Set dataset paths via `--dataset_root` or environment variables (defaults to `./data/...`):

```bash
export MSLS_ROOT=/path/to/MSLS_vgt
export NORDLAND_ROOT=/path/to/Nordland_raw
export OXFORD_ROOT=/path/to/Oxford_RobotCar
```

## Usage

**Train** (`--dataset`: `MSLS`, `Nord`, or `Ox`):

```bash
python main.py --dataset MSLS --dataset_root /path/to/MSLS_vgt --ckpt_path weights/dino_salad.ckpt
```

Key options: `--seq_len` (`3`), `--mem_size` (`128`), `--imp_rate` (`0.8`), `--batch_size` (`8`), `--lr` (`1e-4`), `--max_epochs` (`200`). Checkpoints are saved under `./logs_seq/`.

**Evaluate** (`--val_datasets`: `MSLS_seq`, `Nordland`, `Oxford`):

```bash
python eval.py --ckpt_path path/to/best.ckpt --val_datasets MSLS_seq --image_size 224 224
```

**Other scripts:**

```bash
# Baseline vs. MemVPR comparison + qualitative grids
python eval_compare.py --ckpt_base weights/dino_salad.ckpt --ckpt_mem path/to/best.ckpt --val_datasets MSLS_seq

# Dump top-K retrieval indices
python topk.py --ckpt path/to/best.ckpt --dataset msls --out_dir topk_dumps

# Runtime and peak GPU memory benchmark
python bench.py
```

## Citation

```bibtex
@inproceedings{kim2026memvpr,
  title     = {MemVPR: A Plug-In Token Memory for Sequence-Aware Visual Place Recognition},
  author    = {Kim, Seonmo and TODO},
  booktitle = {International Conference on Robot Intelligence Technology and Applications (RiTA)},
  year      = {2026}
}
```

## Acknowledgements & License

Built upon [DINOv2 SALAD](https://github.com/serizba/salad), [MixVPR](https://github.com/amaralibey/MixVPR), [GSV-Cities](https://github.com/amaralibey/gsv-cities), and [DINOv2](https://github.com/facebookresearch/dinov2).  
Released under the [GPL-3.0 License](LICENSE) following the upstream SALAD repository.
