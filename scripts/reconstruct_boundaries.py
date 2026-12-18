#!/usr/bin/env python3
"""Stage I CLI: Temporal boundary reconstruction from an MSIS image sequence.

Example:
    python scripts/reconstruct_boundaries.py \
        --yolo-weights path/to/yolo11n_seg_best.pt \
        --image-dir path/to/sonar_sequence \
        --output-dir outputs/boundaries \
        --window-size 5 \
        --temporal-mode symmetric \
        --method first_wall_dp
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from msis_cross_cage.boundary import (
    compute_region_metrics,
    reconstruct_boundary,
    reconstruct_raycast_baseline,
    temporal_median_filter,
)
from msis_cross_cage.boundary.segmentation_baselines import extract_yolo_responses_256
from msis_cross_cage.counting.dataset import load_labelme_region_mask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage I MSIS temporal boundary reconstruction")
    parser.add_argument("--yolo-weights", type=Path, required=True, help="Trained dual-class YOLO11n-seg checkpoint")
    parser.add_argument("--image-dir", type=Path, required=True, help="Directory of ordered MSIS frames (*.jpg/*.png)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save reconstructed masks (.npz)")
    parser.add_argument("--gt-dir", type=Path, default=None, help="Optional Labelme polygon annotation directory for IoU")
    parser.add_argument("--window-size", type=int, default=5, help="Temporal median window length (default: 5)")
    parser.add_argument("--temporal-mode", choices=["single", "symmetric", "causal"], default="symmetric")
    parser.add_argument(
        "--method",
        choices=["first_wall_dp", "netting_only_dp", "raycast"],
        default="first_wall_dp",
        help="first_wall_dp includes 3-px interior candidate shielding (Eq. 5); netting_only_dp disables it",
    )
    parser.add_argument("--conf-thr", type=float, default=0.10, help="YOLO11n-seg confidence threshold (Section 3.3.1)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    image_paths = sorted(
        p for p in args.image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not image_paths:
        raise FileNotFoundError(f"No sonar images found in {args.image_dir}")

    model = YOLO(str(args.yolo_weights))
    net_maps, reg_maps, orig_shapes = [], [], []
    for p in image_paths:
        net_256, reg_256, hw = extract_yolo_responses_256(model, p, conf_thr=args.conf_thr)
        net_maps.append(net_256)
        reg_maps.append(reg_256)
        orig_shapes.append(hw)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_by_frame = {}

    for idx, img_path in enumerate(image_paths):
        net_med = temporal_median_filter(net_maps, idx, args.window_size, args.temporal_mode)
        reg_med = temporal_median_filter(reg_maps, idx, args.window_size, args.temporal_mode)
        hw = orig_shapes[idx]

        if args.method == "raycast":
            soft_mask, bin_mask = reconstruct_raycast_baseline(net_med, output_hw=hw)
            radii = np.zeros(360, dtype=np.float32)
        else:
            soft_mask, bin_mask, radii = reconstruct_boundary(
                net_med,
                direct_256=reg_med,
                output_hw=hw,
                use_interior_shielding=(args.method == "first_wall_dp"),
            )

        np.savez_compressed(
            args.output_dir / f"{img_path.stem}.npz",
            soft_mask=soft_mask,
            binary_mask=bin_mask,
            net_median_256=net_med,
            direct_median_256=reg_med,
            radii_360=radii,
        )

        if args.gt_dir is not None:
            gt_json = args.gt_dir / f"{img_path.stem}.json"
            if gt_json.is_file():
                gt_mask = load_labelme_region_mask(gt_json)
                metrics_by_frame[img_path.stem] = compute_region_metrics(bin_mask, gt_mask)

    if metrics_by_frame:
        ious = [m["iou"] for m in metrics_by_frame.values()]
        failures = int(sum(m["failure"] for m in metrics_by_frame.values()))
        summary = {
            "method": args.method,
            "temporal_mode": args.temporal_mode,
            "window_size": args.window_size,
            "n_evaluated": len(ious),
            "mean_iou": float(np.mean(ious)),
            "min_iou": float(np.min(ious)),
            "failures_iou_lt_0_50": failures,
            "frames": metrics_by_frame,
        }
        (args.output_dir / "boundary_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"[{args.method} | {args.temporal_mode}{args.window_size}] "
            f"mean IoU = {summary['mean_iou'] * 100:.2f}%, "
            f"min IoU = {summary['min_iou'] * 100:.2f}%, "
            f"failures = {failures}/{len(ious)}"
        )


if __name__ == "__main__":
    main()
