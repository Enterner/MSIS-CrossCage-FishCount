"""Dataset and ground-truth density map utilities for MSIS fish counting.

Implements Section 3.5.2 (Gaussian kernel std = 0.75 grid px = 6 px at 800x800,
truncated at image boundaries and normalized to unit mass) and Supplementary S1
(hard input masking with 15x15 elliptical dilation on netting response > 0.35).
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

DENSITY_SCALE = 100.0
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_labelme_points(json_path: str | Path) -> np.ndarray:
    """Load manually annotated fish points (N, 2) from a Labelme JSON file."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    pts = [
        (float(s["points"][0][0]), float(s["points"][0][1]))
        for s in data.get("shapes", [])
        if s.get("shape_type") == "point" and s.get("points")
    ]
    return np.asarray(pts, dtype=np.float32).reshape(-1, 2)


def load_labelme_region_mask(json_path: str | Path, label: str = "net-mask") -> np.ndarray:
    """Load manually annotated closed cage polygon mask (H, W, bool) from Labelme JSON."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    h, w = int(data["imageHeight"]), int(data["imageWidth"])
    mask = np.zeros((h, w), dtype=np.uint8)
    for shape in data.get("shapes", []):
        if shape.get("label") == label and len(shape.get("points", [])) >= 3:
            poly = np.array(shape["points"], dtype=np.int32)
            cv2.fillPoly(mask, [poly], 1)
    return mask > 0


def generate_density_map(
    height: int,
    width: int,
    points: Sequence[Tuple[float, float]] | np.ndarray,
    sigma_grid_px: float = 0.75,
    downsample: int = 8,
) -> np.ndarray:
    """Generate 1/8-resolution density map with unit-mass truncated Gaussian kernels."""
    h_out, w_out = height // downsample, width // downsample
    dmap = np.zeros((h_out, w_out), dtype=np.float32)
    rad = int(math.ceil(3.0 * sigma_grid_px))

    for x, y in points:
        sx = float(x) / downsample
        sy = float(y) / downsample
        x0 = max(0, int(math.floor(sx)) - rad)
        x1 = min(w_out - 1, int(math.ceil(sx)) + rad)
        y0 = max(0, int(math.floor(sy)) - rad)
        y1 = min(h_out - 1, int(math.ceil(sy)) + rad)
        if x0 > x1 or y0 > y1:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float32)
        ys = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
        kernel = np.exp(-((xs - sx) ** 2 + (ys - sy) ** 2) / (2.0 * sigma_grid_px ** 2))
        mass = float(kernel.sum())
        if mass > 0.0:
            dmap[y0 : y1 + 1, x0 : x1 + 1] += kernel / mass
    return dmap


def apply_hard_input_mask(
    rgb_image: np.ndarray,
    binary_region: np.ndarray,
    net_response: np.ndarray,
    net_thr: float = 0.35,
    dilate_size: int = 15,
) -> np.ndarray:
    """Zero pixels outside the closed region and on the dilated netting-echo band (Fig. S1a)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_size, dilate_size))
    dilated_net = cv2.dilate((net_response > net_thr).astype(np.uint8), kernel) > 0
    out = rgb_image.copy()
    out[(~binary_region.astype(bool)) | dilated_net] = 0
    return out


class SonarFishDataset(Dataset):
    """Dataset for training and validating Stage II MSIS fish-counting models."""

    def __init__(
        self,
        samples: List[Dict],
        input_mode: str = "raw",
        augment: bool = True,
        repeat: int = 1,
    ) -> None:
        self.samples = samples
        self.input_mode = input_mode  # "raw" | "hard_input"
        self.augment = augment
        self.repeat = repeat if augment else 1

    def __len__(self) -> int:
        return len(self.samples) * self.repeat

    def __getitem__(self, idx: int):
        sample = self.samples[idx % len(self.samples)]
        img = (sample["hard"] if self.input_mode == "hard_input" else sample["raw"]).copy()
        reg_p = sample["reg_p"].copy()
        net_p = sample["net_p"].copy()
        dmap = sample["density"].copy()
        gt_count = float(sample["count"])

        if self.augment:
            # 1. Full 360-degree random rotation (MSIS circular scan symmetry)
            angle = random.uniform(0.0, 360.0)
            h, w = img.shape[:2]
            m_img = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            img = cv2.warpAffine(img, m_img, (w, h), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
            reg_p = cv2.warpAffine(reg_p, m_img, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
            net_p = cv2.warpAffine(net_p, m_img, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)

            hd, wd = dmap.shape
            m_d = cv2.getRotationMatrix2D((wd / 2.0, hd / 2.0), angle, 1.0)
            dmap = np.maximum(cv2.warpAffine(dmap, m_d, (wd, hd), flags=cv2.INTER_LINEAR, borderValue=0.0), 0.0)
            if dmap.sum() > 1e-6:
                dmap *= gt_count / float(dmap.sum())

            # 2. Random horizontal and vertical flips
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                reg_p = np.ascontiguousarray(reg_p[:, ::-1])
                net_p = np.ascontiguousarray(net_p[:, ::-1])
                dmap = np.ascontiguousarray(dmap[:, ::-1])
            if random.random() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                reg_p = np.ascontiguousarray(reg_p[::-1, :])
                net_p = np.ascontiguousarray(net_p[::-1, :])
                dmap = np.ascontiguousarray(dmap[::-1, :])

            # 3. Mild contrast and brightness jitter
            alpha = random.uniform(0.88, 1.12)
            beta = random.uniform(-8.0, 8.0)
            img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        img_norm = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1))
        mask_t = torch.from_numpy(np.stack([reg_p, net_p], axis=0).astype(np.float32))
        dmap_t = torch.from_numpy((dmap[None, :, :] * DENSITY_SCALE).astype(np.float32))
        return img_t, mask_t, dmap_t, torch.tensor(gt_count, dtype=torch.float32), sample["stem"]
