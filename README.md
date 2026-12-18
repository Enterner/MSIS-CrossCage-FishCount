# Cross-Cage Fish Counting Using Mechanically Scanning Imaging Sonar (MSIS)

Official code and data-split repository for the manuscript:

> **Cross-cage fish counting using mechanically scanning imaging sonar: Temporal boundary reconstruction and spatial error decomposition**

## Overview

This repository provides a clean, standalone implementation of the two-stage framework and evaluation protocol described in the paper:

1. **Stage I — Structure-Guided Temporal Boundary Reconstruction** (`msis_cross_cage/boundary/`):
   - Dual-class `YOLO11n-seg` (`Ultralytics`) netting-echo and direct-region response extraction (`800×800` → `256×256` area-resampled grid)
   - Pixelwise temporal median filtering under symmetric (`W = {-2, -1, 0, 1, 2}`) and causal (`W = {-4, -3, -2, -1, 0}`) five-frame windows (Eq. 1)
   - Polar first-wall dynamic programming (`netting-only DP`, Eqs. 2–4) and direct-region interior candidate shielding with a 3-px radial buffer (`first-wall DP`, Eq. 5)
   - Ray-casting baseline and direct segmentation baselines (`U-Net`, `DeepLabV3+`, `SegFormer-B0` via `segmentation-models-pytorch==0.5.0`)
2. **Stage II — Boundary-Constrained Fish Counting** (`msis_cross_cage/counting/`):
   - Four counting backbones: `MCNN`, `CSRNet`, `DM-Count`, and `FS-MCNN`
   - Boundary-fusion conditions: `raw` (no gating / inference-only gating), `hard_input`, `feature_mgis` (mask-guided interference suppression), and `output_gate` (training-time / joint output gating, Eq. 6)
   - Foreground-weighted pixelwise MSE loss and DM-Count composite loss (MSE + L1 + Sinkhorn OT + TV, Table S1b)
3. **Spatial Error Decomposition & Statistical Analysis** (`msis_cross_cage/evaluation/`):
   - Cage-boundary-based interior MAE, interior bias, exterior false count, spatially decomposed count error, and error cancellation (Eqs. 7–12)
   - Paired circular block bootstrap 95% confidence intervals (5-frame blocks, 3,000 replicates, Section 3.5.4)
4. **Reproducible Cross-Cage Split Files** (`splits/`):
   - `c1_cross_cage_split.json` (source cage C1: 40 train / 10 val)
   - `c2_cross_cage_split.json` (source-rotation C2: 24 train / 6 val)
   - `c3_cross_cage_split.json` (source-rotation C3: 24 train / 6 val)

## Repository Structure

```text
.
├── msis_cross_cage/
│   ├── boundary/
│   │   ├── temporal_dp.py              # Temporal median filtering, polar first-wall DP, raycast, IoU & first-wall metrics
│   │   └── segmentation_baselines.py   # Dual-class YOLO11n-seg wrapper and smp direct segmentation baselines
│   ├── counting/
│   │   ├── models.py                   # MCNN, CSRNet, DM-Count, FS-MCNN, MGIS, and boundary-fusion wrappers
│   │   ├── losses.py                   # Foreground-weighted MSE and DM-Count (L1 + Sinkhorn OT + TV)
│   │   └── dataset.py                  # Unit-mass Gaussian density maps (sigma = 0.75 grid px) & augmentations
│   └── evaluation/
│       └── spatial_metrics.py          # Soft gating (Eq. 6), spatial error decomposition (Eqs. 7–12), block bootstrap
├── scripts/
│   ├── reconstruct_boundaries.py       # CLI for Stage I boundary reconstruction and IoU evaluation
│   ├── train_counter.py                # CLI for Stage II counting model training (Table S1b protocol)
│   └── evaluate_spatial_counting.py    # CLI for Stage II spatial error decomposition and bootstrap CIs
├── splits/
│   ├── c1_cross_cage_split.json
│   ├── c2_cross_cage_split.json
│   └── c3_cross_cage_split.json
├── requirements.txt
└── LICENSE
```

## Installation

Tested with **Python 3.10**, **PyTorch 2.11 (CUDA 12.8)**, **Ultralytics**, and **segmentation-models-pytorch 0.5.0** on an NVIDIA RTX 5070 GPU.

```bash
conda create -n msis-fish python=3.10 -y
conda activate msis-fish
pip install -r requirements.txt
```

## Quick Start

### 1. Stage I: Temporal Boundary Reconstruction

```bash
python scripts/reconstruct_boundaries.py \
    --yolo-weights path/to/yolo11n_seg_best.pt \
    --image-dir path/to/cage_sequence_images \
    --gt-dir path/to/manual_boundary_annotations \
    --output-dir outputs/boundaries_c3 \
    --window-size 5 \
    --temporal-mode symmetric \
    --method first_wall_dp
```

Use `--method netting_only_dp` to disable interior candidate shielding, `--method raycast` for the ray-casting baseline, or `--temporal-mode causal` for zero-look-ahead online inference.

### 2. Stage II: Train Counting Models

```bash
python scripts/train_counter.py \
    --backbone fs_mcnn \
    --fusion-mode raw \
    --split-json splits/c1_cross_cage_split.json \
    --image-dir path/to/c1/images \
    --point-ann-dir path/to/c1/annotations_fish \
    --output-dir outputs/fs_mcnn_raw_seed42 \
    --seed 42
```

Supported `--backbone` values: `mcnn`, `csrnet`, `dm_count`, `fs_mcnn`.
Supported `--fusion-mode` values: `raw`, `hard_input`, `feature_mgis`, `output_gate` (pass `--mask-dir` for non-`raw` modes).

### 3. Stage II: Spatial Error Decomposition & Inference-Only Soft Gating

```bash
python scripts/evaluate_spatial_counting.py \
    --backbone fs_mcnn \
    --checkpoint outputs/fs_mcnn_raw_seed42/best.pt \
    --image-dir path/to/c3/images \
    --boundary-ann-dir path/to/c3/annotations_boundary \
    --point-ann-dir path/to/c3/annotations_fish \
    --mask-dir outputs/boundaries_c3 \
    --output-json outputs/eval_c3_fs_mcnn.json
```

## Data Availability

Raw MSIS image sequences and full manual annotations are subject to aquaculture facility data-sharing agreements and will be provided in accordance with the *Data and code availability* statement in the published article. The exact train/validation frame splits for source cages C1, C2, and C3 are included in `splits/`.

## License

This project is released under the MIT License (see `LICENSE`).
