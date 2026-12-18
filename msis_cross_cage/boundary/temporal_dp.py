"""Stage I: Temporal median filtering and polar first-wall dynamic programming.

Implements Equations (1)-(5) of:
"Cross-cage fish counting using mechanically scanning imaging sonar:
 Temporal boundary reconstruction and spatial error decomposition"
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

ANGLES_DEG = np.arange(360, dtype=np.float32)
UNIT_VECTORS = np.stack(
    [np.cos(np.deg2rad(ANGLES_DEG)), np.sin(np.deg2rad(ANGLES_DEG))], axis=1
)
_YY, _XX = np.mgrid[0:256, 0:256].astype(np.float32)
NORM_RADIUS_GRID = np.hypot(_XX - 128.0, _YY - 128.0) / 128.0

# Exact parameters used in the paper (kept identical across all cages)
DEFAULT_DP_PARAMS: Dict[str, float | int | bool] = {
    "prob_thr": 0.30,          # First-wall detection threshold on polar netting response
    "r_ex": 0.13,              # Near-field exclusion radius (normalized to 128 px, ~16 px)
    "r_min": 16,               # Minimum radial search index (pixels on 256x256 grid)
    "step_a": 2,               # Azimuthal sampling interval in degrees (K = 180)
    "alpha": 1.0,              # Gaussian first-wall reward amplitude (Eq. 2)
    "sigma_hit": 1.5,          # Gaussian first-wall reward std in pixels (Eq. 2)
    "lam_l1": 0.08,            # L1 radial transition penalty weight (Eq. 3)
    "lam_l2": 0.015,           # L2 radial transition penalty weight (Eq. 3)
    "max_step": 8,             # Maximum radial step |r_k - r_{k-1}| <= 8 px (Eq. 4)
    "smooth_sigma_deg": 2.5,   # Circular Gaussian smoothing std in degrees
    "smooth_half_width": 8,    # Circular Gaussian kernel half-width in degrees
    "dir_margin": 3.0,         # Radial buffer (px) for interior candidate shielding (Eq. 5)
    "direct_thr": 0.50,        # Threshold defining outer radius d_k of direct region prior
}


def temporal_window_offsets(window_size: int = 5, mode: str = "symmetric") -> List[int]:
    """Return relative frame index offsets for Eq. (1)."""
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if mode == "single" or window_size == 1:
        return [0]
    if mode == "symmetric":
        half = window_size // 2
        return list(range(-half, half + 1))
    if mode == "causal":
        return list(range(-(window_size - 1), 1))
    raise ValueError(f"Unsupported temporal mode: {mode!r}")


def temporal_median_filter(
    sequence_maps: Sequence[np.ndarray],
    center_idx: int,
    window_size: int = 5,
    mode: str = "symmetric",
) -> np.ndarray:
    """Apply pixelwise temporal median filtering with endpoint clamping (Eq. 1)."""
    n_frames = len(sequence_maps)
    offsets = temporal_window_offsets(window_size, mode)
    selected = [
        sequence_maps[min(max(center_idx + off, 0), n_frames - 1)]
        for off in offsets
    ]
    if len(selected) == 1:
        return selected[0].astype(np.float32, copy=True)
    return np.median(np.stack(selected, axis=0), axis=0).astype(np.float32)


def warp_polar_256(mask_256: np.ndarray) -> np.ndarray:
    """Map a 256x256 Cartesian response map onto a 360x128 polar grid."""
    return cv2.warpPolar(
        mask_256.astype(np.float32),
        (128, 360),
        (128.0, 128.0),
        128.0,
        cv2.WARP_POLAR_LINEAR + cv2.INTER_LINEAR,
    )


def outer_radius_256(region_256: np.ndarray, thr: float = 0.50) -> np.ndarray:
    """Compute outermost radius d_k where direct region response > thr (Section 3.3.4)."""
    polar_bin = warp_polar_256(region_256) > thr
    return np.where(
        polar_bin.any(axis=1), 127 - polar_bin[:, ::-1].argmax(axis=1), 0
    ).astype(np.float32)


def contour_mask_256(radii_360: np.ndarray, exact_trunc: bool = False) -> np.ndarray:
    """Convert 360-azimuth polar radii into a filled 256x256 binary polygon mask."""
    canvas = np.zeros((256, 256), dtype=np.uint8)
    if exact_trunc:
        pts = (128.0 + radii_360[:, None] * UNIT_VECTORS).astype(np.int32)
    else:
        pts = np.clip(np.round(128.0 + radii_360[:, None] * UNIT_VECTORS), 1, 254).astype(np.int32)
    cv2.fillPoly(canvas, [pts], 1)
    return canvas.astype(np.float32)


def postprocess_binary(prob_map: np.ndarray, thr: float = 0.50) -> np.ndarray:
    """Convert a continuous boundary mask to a clean single-component binary mask."""
    m = (np.pad(prob_map, 1) >= thr).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (labels == largest).astype(np.uint8)
    flood = m.copy()
    cv2.floodFill(
        flood, np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8), (0, 0), 2
    )
    return (flood != 2)[1:-1, 1:-1]


def reconstruct_raycast_baseline(
    net_256: np.ndarray,
    output_hw: Tuple[int, int] = (800, 800),
    prob_thr: float = 0.30,
    r_ex: float = 0.13,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ray-casting baseline described in Section 3.5.1."""
    net_clean = net_256.copy()
    net_clean[NORM_RADIUS_GRID < r_ex] = 0.0
    net_polar = warp_polar_256(net_clean)
    obs = net_polar > prob_thr
    obs[:, : int(128 * r_ex)] = False
    valid = obs.any(axis=1)
    if valid.mean() < 0.25:
        zero = np.zeros(output_hw, dtype=np.float32)
        return zero, zero > 0.5
    r_first = np.where(valid, obs.argmax(axis=1), 0).astype(np.float32)
    filled = np.interp(ANGLES_DEG, ANGLES_DEG[valid], r_first[valid], period=360).astype(np.float32)
    med = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(filled, 15, mode="wrap"), 31),
        axis=1,
    )
    kernel = np.exp(-0.5 * (np.arange(-10, 11, dtype=np.float32) / 3.5) ** 2)
    kernel /= kernel.sum()
    radii = np.convolve(np.pad(med, 10, mode="wrap"), kernel, "valid")
    mask_256 = contour_mask_256(radii, exact_trunc=True)
    soft_mask = cv2.resize(mask_256, (output_hw[1], output_hw[0]), interpolation=cv2.INTER_LINEAR)
    return soft_mask.astype(np.float32), postprocess_binary(soft_mask)


def solve_first_wall_polar_dp(
    net_256: np.ndarray,
    direct_256: Optional[np.ndarray] = None,
    use_interior_shielding: bool = True,
    params: Optional[Dict[str, float | int | bool]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Solve polar first-wall dynamic programming (Eqs. 2-5).

    Args:
        net_256: Temporally filtered netting-echo response map (256x256).
        direct_256: Optional temporally filtered direct region response map (256x256).
        use_interior_shielding: If True and direct_256 is provided, apply Eq. (5)
            interior candidate shielding with a 3-pixel radial buffer (first-wall DP);
            if False, run netting-only DP.
        params: Optional override dictionary for DEFAULT_DP_PARAMS.

    Returns:
        mask_256: Filled closed contour mask on the 256x256 working grid (float32).
        radii_360: Smoothed polar radius profile at 1-degree intervals (360,).
    """
    cfg = dict(DEFAULT_DP_PARAMS)
    if params:
        cfg.update(params)

    net_clean = net_256.astype(np.float32, copy=True)
    net_clean[NORM_RADIUS_GRID < float(cfg["r_ex"])] = 0.0
    polar_net = warp_polar_256(net_clean)
    polar_net[:, : int(128 * float(cfg["r_ex"]))] = 0.0

    r_min = int(cfg["r_min"])
    step_a = int(cfg["step_a"])
    sub_net = polar_net[::step_a, r_min:128]
    num_az, num_rad = sub_net.shape
    r_idx = np.arange(num_rad, dtype=np.float32)

    obs = sub_net > float(cfg["prob_thr"])
    if use_interior_shielding and direct_256 is not None:
        r_dir = outer_radius_256(direct_256, thr=float(cfg["direct_thr"]))
        rd = np.clip(r_dir[::step_a] - r_min, 0.0, num_rad - 1.0)
        has_d = r_dir[::step_a] > 0.0
        # Eq. (5): shield interior candidates r < d_k - 3 px while retaining buffer
        obs = obs & (~has_d[:, None] | (r_idx[None, :] >= (rd[:, None] - float(cfg["dir_margin"]))))

    valid = obs.any(axis=1)
    first_wall = np.where(valid, obs.argmax(axis=1), -1)

    # Eq. (2): Gaussian first-wall reward at hit azimuths, zero cost at miss azimuths
    unary = np.zeros((num_az, num_rad), dtype=np.float32)
    alpha = float(cfg["alpha"])
    sigma_hit = float(cfg["sigma_hit"])
    for k in range(num_az):
        if valid[k]:
            unary[k] = -alpha * np.exp(-0.5 * ((r_idx - first_wall[k]) / sigma_hit) ** 2)

    # Eqs. (3)-(4): Two-revolution unrolled periodic DP with step constraint |h_k| <= 8
    u_two = np.concatenate([unary, unary], axis=0)
    dp_table = np.zeros((2 * num_az, num_rad), dtype=np.float32)
    backptr = np.zeros((2 * num_az, num_rad), dtype=np.int16)
    dp_table[0] = u_two[0]

    max_step = int(cfg["max_step"])
    offsets = np.arange(-max_step, max_step + 1)
    step_costs = (
        float(cfg["lam_l1"]) * np.abs(offsets).astype(np.float32)
        + float(cfg["lam_l2"]) * (offsets.astype(np.float32) ** 2)
    )

    for t in range(1, 2 * num_az):
        prev = dp_table[t - 1]
        best_val = np.full(num_rad, 1e9, dtype=np.float32)
        best_idx = np.zeros(num_rad, dtype=np.int16)
        for off, sc in zip(offsets, step_costs):
            if off == 0:
                cand = prev + sc
                better = cand < best_val
                best_val[better] = cand[better]
                best_idx[better] = np.arange(num_rad)[better]
            elif off > 0:
                cand = prev[:-off] + sc
                better = cand < best_val[off:]
                best_val[off:][better] = cand[better]
                best_idx[off:][better] = np.arange(num_rad - off)[better]
            else:
                shift = -off
                cand = prev[shift:] + sc
                better = cand < best_val[:-shift]
                best_val[:-shift][better] = cand[better]
                best_idx[:-shift][better] = np.arange(shift, num_rad)[better]
        dp_table[t] = u_two[t] + best_val
        backptr[t] = best_idx

    path = np.zeros(2 * num_az, dtype=np.int32)
    path[-1] = int(np.argmin(dp_table[-1]))
    for t in range(2 * num_az - 1, 0, -1):
        path[t - 1] = backptr[t, path[t]]

    # Extract central revolution and circularly shift back to original azimuth order
    r_sub = np.roll(path[num_az // 2 : num_az // 2 + num_az], num_az // 2).astype(np.float32) + r_min
    r_360 = np.interp(ANGLES_DEG, np.arange(0, 360, step_a), r_sub, period=360).astype(np.float32)

    half_w = int(cfg["smooth_half_width"])
    kernel = np.exp(-0.5 * (np.arange(-half_w, half_w + 1, dtype=np.float32) / float(cfg["smooth_sigma_deg"])) ** 2)
    kernel /= kernel.sum()
    r_smooth = np.convolve(np.pad(r_360, half_w, mode="wrap"), kernel, "valid")

    return contour_mask_256(r_smooth, exact_trunc=False), r_smooth


def reconstruct_boundary(
    net_256: np.ndarray,
    direct_256: Optional[np.ndarray],
    output_hw: Tuple[int, int] = (800, 800),
    use_interior_shielding: bool = True,
    params: Optional[Dict[str, float | int | bool]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct full-resolution soft mask M in [0, 1], binary evaluation mask, and polar radii."""
    if net_256.shape != (256, 256):
        raise ValueError(f"Expected 256x256 netting map, got {net_256.shape}")
    if direct_256 is not None and direct_256.shape != (256, 256):
        raise ValueError(f"Expected 256x256 direct region map, got {direct_256.shape}")

    mask_256, radii_360 = solve_first_wall_polar_dp(
        net_256,
        direct_256=direct_256,
        use_interior_shielding=use_interior_shielding,
        params=params,
    )
    soft_mask = cv2.resize(
        mask_256, (output_hw[1], output_hw[0]), interpolation=cv2.INTER_LINEAR
    ).astype(np.float32)
    binary_mask = postprocess_binary(soft_mask)
    return soft_mask, binary_mask, radii_360


def compute_region_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> Dict[str, float]:
    """Compute region IoU, precision, recall, area ratio, and failure flag (Section 3.5.1)."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    inter = float(np.count_nonzero(pred & gt))
    union = float(np.count_nonzero(pred | gt))
    area_pred = float(np.count_nonzero(pred))
    area_gt = float(np.count_nonzero(gt))
    iou = inter / max(1.0, union)
    return {
        "iou": iou,
        "precision": inter / max(1.0, area_pred),
        "recall": inter / max(1.0, area_gt),
        "area_ratio": area_pred / max(1.0, area_gt),
        "failure": float(iou < 0.50),
    }


def compute_first_wall_hit_metrics(
    pred_net_256: np.ndarray,
    gt_net_256: np.ndarray,
    prob_thr: float = 0.30,
    r_ex: float = 0.13,
    tol_px: float = 3.0,
) -> Dict[str, float]:
    """Compute first-wall hit breakdown across valid azimuths (Section 3.6 & Table S2)."""
    r_ex_px = int(128 * r_ex)
    gt_p = warp_polar_256(gt_net_256) > prob_thr
    gt_p[:, :r_ex_px] = False
    pred_p = warp_polar_256(pred_net_256) > prob_thr
    pred_p[:, :r_ex_px] = False

    valid = gt_p.any(axis=1)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return {"valid_azimuths": 0.0, "correct_hit_rate": 0.0, "miss_rate": 0.0, "inward_hit_rate": 0.0, "outward_hit_rate": 0.0}

    gt_r = gt_p[valid].argmax(axis=1).astype(np.float32)
    pred_valid = pred_p[valid].any(axis=1)
    pred_r = pred_p[valid].argmax(axis=1).astype(np.float32)

    diff = pred_r - gt_r
    correct = pred_valid & (np.abs(diff) <= tol_px)
    inward = pred_valid & (diff < -tol_px)
    outward = pred_valid & (diff > tol_px)
    miss = ~pred_valid

    return {
        "valid_azimuths": float(n_valid),
        "correct_hit_rate": float(correct.mean()),
        "miss_rate": float(miss.mean()),
        "inward_hit_rate": float(inward.mean()),
        "outward_hit_rate": float(outward.mean()),
    }
