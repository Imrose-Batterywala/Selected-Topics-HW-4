# NYCU Computer Vision 2026 HW4

Student ID: 314540010  
Name: Imrose Batterywala

## Introduction

This project focuses on image restoration, where the goal is to recover clean RGB images from degraded inputs containing rain and snow artifacts. I used a PyTorch restoration model named `PromptRestorationNet`, which is a hierarchical encoder-decoder network with channel attention, gated feed-forward blocks, skip connections, and an adaptive prompt module. The model is trained on paired degraded and clean images, evaluated using a validation split, and the final checkpoint is used to generate restored predictions for the test images in `pred.npz` format.

This repository takes inspiration from modern all-in-one image restoration methods such as PromptIR and Restormer.

## Environment Setup

```bash
pip install -r requirements.txt
```

Or using the provided conda environment:

```bash
conda run -n selected-topics pip install -r requirements.txt
```

## Usage

### Training

```bash
conda run -n selected-topics python train.py \
  --data-root hw4_realse_dataset \
  --checkpoint-dir checkpoints \
  --model-size base
```

### Inference

```bash
conda run -n selected-topics python test.py \
  --checkpoint checkpoints/best.pth \
  --test-dir hw4_realse_dataset/test/degraded \
  --output pred.npz
```

The output file `pred.npz` stores restored images in a dictionary-like NumPy format. Each key is the original test filename, such as `0.png`, and each value is a `uint8` RGB array with shape `(3, H, W)`.

## Performance Snapshot

| Model | Metric | Score |
|---|---:|---:|
| PromptRestorationNet | Final PSNR | 28.77 |

## Leaderboard Snapshot

![Leaderboard](support/leader.png)
