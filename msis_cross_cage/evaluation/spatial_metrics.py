"""Spatial error decomposition, soft-mask gating, and circular block bootstrap.

Implements Equations (6)-(12) and the statistical analysis protocol (Section 3.5.4):
- Bilinearly aligned soft-mask gating D_gate = m * D (Eq. 6)
- Cage-boundary-based interior/exterior error decomposition & error cancellation (Eqs. 7-11)
- Gating spatial-error change identity (Eq. 12)
- Circular block bootstrap 95% confidence intervals (5-frame blocks, 3,000 replicates)
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import cv2
import numpy as np


def downsample_manual_contour(manual_mask_full: np.ndarray, density_hw: Tuple[int, int]) -> np.ndarray:
    """Downsample independent manual contour G_i by area averaging and threshold at 0.5 (Section 3.4.2)."""
    resized = cv2.resize(
        manual_mask_full.astype(np.float32),
        (density_hw[1], density_hw[0]),
        interpolation=cv2.INTER_AREA,
    )
    return resized >= 0.5


def apply_soft_gating(
    raw_density: np.ndarray,
    soft_mask_full: np.ndarray,
    hard_gate: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply Eq. (6): bilinearly resample M in [0, 1] onto the density grid and compute D_gate = m * D."""
    h_d, w_d = raw_density.shape
    m = cv2.resize(
        soft_mask_full.astype(np.float32),
        (w_d, h_d),
        interpolation=cv2.INTER_LINEAR,
    )
    m = np.clip(m, 0.0, 1.0)
    if hard_gate:
        m = (m >= 0.5).astype(np.float32)
    return (raw_density * m).astype(np.float32), m


def compute_spatial_error_decomposition(
    density: np.ndarray,
    manual_interior_grid: np.ndarray,
    gt_count: float,
) -> Dict[str, float]:
    """Compute framewise Eqs. (7)-(11) against an independent manual binary mask G_i."""
    if not np.isfinite(density).all() or float(density.min()) < -1e-7:
        raise ValueError("Predicted density map must be finite and nonnegative")
    d = np.maximum(density.astype(np.float64), 0.0)
    inside = manual_interior_grid.astype(bool)

    c_in = float(d[inside].sum())
    o_ext = float(d[~inside].sum())
    e_in = c_in - float(gt_count)
    e_global = abs(e_in + o_ext)
    e_spatial = abs(e_in) + o_ext
    cancel = 2.0 * min(max(-e_in, 0.0), o_ext)

    return {
        "pred_total": c_in + o_ext,
        "pred_interior": c_in,
        "whole_image_ae": e_global,
        "interior_ae": abs(e_in),
        "interior_bias": e_in,
        "exterior_false_count": o_ext,
        "spatial_error": e_spatial,
        "error_cancellation": cancel,
    }


def compute_fish_point_weight(
    gate_grid: np.ndarray,
    fish_points_xy: np.ndarray,
    orig_hw: Tuple[int, int],
) -> float:
    """Compute mean bilinearly interpolated mask weight at annotated fish points (Table 7 & Table S4)."""
    if len(fish_points_xy) == 0:
        return 1.0
    h_d, w_d = gate_grid.shape
    scale = np.array([w_d / float(orig_hw[1]), h_d / float(orig_hw[0])], dtype=np.float32)
    coords = (fish_points_xy.astype(np.float32) + 0.5) * scale - 0.5
    sampled = cv2.remap(
        gate_grid.astype(np.float32),
        coords[:, 0],
        coords[:, 1],
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return float(sampled.mean())


def evaluate_gating_effect(
    raw_density: np.ndarray,
    soft_mask_full: np.ndarray,
    manual_mask_full: np.ndarray,
    gt_count: float,
    hard_gate: bool = False,
) -> Dict[str, float]:
    """Compare raw vs. gated spatial error decomposition and verify Eq. (12)."""
    inside_grid = downsample_manual_contour(manual_mask_full, raw_density.shape)
    before = compute_spatial_error_decomposition(raw_density, inside_grid, gt_count)
    gated_density, _ = apply_soft_gating(raw_density, soft_mask_full, hard_gate=hard_gate)
    after = compute_spatial_error_decomposition(gated_density, inside_grid, gt_count)

    a_loss = before["pred_interior"] - after["pred_interior"]
    b_supp = before["exterior_false_count"] - after["exterior_false_count"]
    delta_spatial = after["spatial_error"] - before["spatial_error"]

    return {
        "before_whole_ae": before["whole_image_ae"],
        "after_whole_ae": after["whole_image_ae"],
        "before_spatial_error": before["spatial_error"],
        "after_spatial_error": after["spatial_error"],
        "before_exterior_false_count": before["exterior_false_count"],
        "after_exterior_false_count": after["exterior_false_count"],
        "before_cancellation": before["error_cancellation"],
        "after_cancellation": after["error_cancellation"],
        "interior_count_reduction": a_loss,
        "exterior_count_reduction": b_supp,
        "delta_spatial_error": delta_spatial,
    }


def circular_block_bootstrap_ci(
    paired_diffs: Sequence[float],
    block_size: int = 5,
    n_replicates: int = 3000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute circular block bootstrap 95% CI in evaluation-frame order (Section 3.5.4)."""
    x = np.asarray(paired_diffs, dtype=np.float64)
    n = len(x)
    if n == 0:
        raise ValueError("paired_diffs must be non-empty")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    starts = rng.integers(0, n, size=(n_replicates, n_blocks))
    offsets = np.arange(block_size)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n
    indices = indices.reshape(n_replicates, -1)[:, :n]
    boot_means = x[indices].mean(axis=1)

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": float(x.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
    }
