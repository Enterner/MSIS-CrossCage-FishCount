#!/usr/bin/env python3
"""Stage II CLI: Spatial error decomposition and inference-only soft gating evaluation.

Computes whole-image MAE, interior MAE, interior bias, exterior false count,
spatially decomposed count error, error cancellation (Eqs. 6-12), and paired
circular block bootstrap 95% confidence intervals (Section 3.5.4).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from msis_cross_cage.counting import DENSITY_SCALE, build_counting_model
from msis_cross_cage.counting.dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_labelme_points,
    load_labelme_region_mask,
)
from msis_cross_cage.evaluation import (
    apply_soft_gating,
    circular_block_bootstrap_ci,
    compute_fish_point_weight,
    compute_spatial_error_decomposition,
    downsample_manual_contour,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate spatial counting metrics before and after inference gating")
    parser.add_argument("--backbone", choices=["mcnn", "csrnet", "dm_count", "fs_mcnn"], required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained counting model weights (best.pt)")
    parser.add_argument("--image-dir", type=Path, required=True, help="Target-cage MSIS images")
    parser.add_argument("--boundary-ann-dir", type=Path, required=True, help="Independent manual boundary JSON directory")
    parser.add_argument("--point-ann-dir", type=Path, required=True, help="Manual fish-point JSON directory")
    parser.add_argument("--mask-dir", type=Path, required=True, help="Reconstructed Stage I .npz boundary masks")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON metrics file")
    parser.add_argument("--hard-gate", action="store_true", help="Threshold bilinearly aligned mask at 0.5 instead of soft gating")
    return parser.parse_args()


def preprocess_image(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(norm.transpose(2, 0, 1))[None].to(device)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_counting_model(args.backbone, fusion_mode="raw", pretrained=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()

    stems = sorted(p.stem for p in args.boundary_ann_dir.glob("*.json"))
    if not stems:
        raise FileNotFoundError(f"No boundary JSON files found in {args.boundary_ann_dir}")

    raw_rows, gated_rows = [], []
    delta_spatial, delta_whole, fish_weights = [], [], []

    with torch.inference_mode():
        for stem in stems:
            img_path = next(
                (args.image_dir / f"{stem}{ext}" for ext in (".jpg", ".png", ".jpeg") if (args.image_dir / f"{stem}{ext}").is_file()),
                None,
            )
            if img_path is None:
                raise FileNotFoundError(f"Image not found for frame {stem}")

            bgr = cv2.imread(str(img_path))
            h, w = bgr.shape[:2]
            gt_mask = load_labelme_region_mask(args.boundary_ann_dir / f"{stem}.json")
            pts = load_labelme_points(args.point_ann_dir / f"{stem}.json")
            gt_count = float(len(pts))

            pred_scaled = model(preprocess_image(bgr, device))
            raw_density = pred_scaled[0, 0].float().cpu().numpy() / DENSITY_SCALE

            with np.load(args.mask_dir / f"{stem}.npz") as z:
                soft_mask = z["soft_mask"].astype(np.float32)

            inside_grid = downsample_manual_contour(gt_mask, raw_density.shape)
            m_raw = compute_spatial_error_decomposition(raw_density, inside_grid, gt_count)
            gated_density, gate_grid = apply_soft_gating(raw_density, soft_mask, hard_gate=args.hard_gate)
            m_gate = compute_spatial_error_decomposition(gated_density, inside_grid, gt_count)

            raw_rows.append(m_raw)
            gated_rows.append(m_gate)
            delta_spatial.append(m_gate["spatial_error"] - m_raw["spatial_error"])
            delta_whole.append(m_gate["whole_image_ae"] - m_raw["whole_image_ae"])
            fish_weights.append(compute_fish_point_weight(gate_grid, pts, (h, w)))

    def agg(rows):
        keys = ["whole_image_ae", "interior_ae", "interior_bias", "exterior_false_count", "spatial_error", "error_cancellation"]
        return {k: float(np.mean([r[k] for r in rows])) for k in keys}

    report = {
        "backbone": args.backbone,
        "n_frames": len(stems),
        "hard_gate": bool(args.hard_gate),
        "mean_weight_at_fish_points": float(np.mean(fish_weights)),
        "before_gating": agg(raw_rows),
        "after_gating": agg(gated_rows),
        "paired_delta_spatial_error": circular_block_bootstrap_ci(delta_spatial, block_size=5, n_replicates=3000),
        "paired_delta_whole_image_mae": circular_block_bootstrap_ci(delta_whole, block_size=5, n_replicates=3000),
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[{args.backbone}] Spatial error: {report['before_gating']['spatial_error']:.2f} -> "
        f"{report['after_gating']['spatial_error']:.2f} "
        f"(delta = {report['paired_delta_spatial_error']['mean']:+.2f}, "
        f"95% CI [{report['paired_delta_spatial_error']['ci_low']:.2f}, {report['paired_delta_spatial_error']['ci_high']:.2f}])"
    )


if __name__ == "__main__":
    main()
