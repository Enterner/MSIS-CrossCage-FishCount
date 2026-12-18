#!/usr/bin/env python3
"""Stage II CLI: Train a density-map fish-counting model following Table S1b.

Example:
    python scripts/train_counter.py \
        --backbone fs_mcnn \
        --fusion-mode raw \
        --split-json splits/c1_cross_cage_split.json \
        --image-dir path/to/c1/images \
        --point-ann-dir path/to/c1/annotations_fish \
        --output-dir outputs/fs_mcnn_raw_seed42 \
        --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from msis_cross_cage.counting import (
    DENSITY_SCALE,
    DMCountLoss,
    ForegroundWeightedMSELoss,
    SonarFishDataset,
    apply_hard_input_mask,
    build_counting_model,
    generate_density_map,
)
from msis_cross_cage.counting.dataset import load_labelme_points


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage II MSIS fish-counting model training")
    parser.add_argument("--backbone", choices=["mcnn", "csrnet", "dm_count", "fs_mcnn"], required=True)
    parser.add_argument(
        "--fusion-mode",
        choices=["raw", "hard_input", "feature_mgis", "output_gate"],
        default="raw",
        help="Training-time boundary fusion condition (Fig. S1)",
    )
    parser.add_argument("--split-json", type=Path, required=True, help="Split JSON (e.g., splits/c1_cross_cage_split.json)")
    parser.add_argument("--image-dir", type=Path, required=True, help="Source-cage MSIS image directory")
    parser.add_argument("--point-ann-dir", type=Path, required=True, help="Source-cage Labelme point annotation directory")
    parser.add_argument("--mask-dir", type=Path, default=None, help="Directory of Stage I .npz masks (required if fusion-mode != raw)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save checkpoint and training log")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (42, 102, or 202 in the paper)")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-start", type=int, default=15)
    parser.add_argument("--eval-interval", type=int, default=5)
    return parser.parse_args()


def load_samples(
    filenames: List[str],
    image_dir: Path,
    point_ann_dir: Path,
    mask_dir: Path | None,
) -> List[Dict]:
    records: List[Dict] = []
    for fname in filenames:
        stem = Path(fname).stem
        bgr = cv2.imread(str(image_dir / fname))
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_dir / fname}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        pts = load_labelme_points(point_ann_dir / f"{stem}.json")
        density = generate_density_map(h, w, pts, sigma_grid_px=0.75, downsample=8)

        if mask_dir is not None and (mask_dir / f"{stem}.npz").is_file():
            with np.load(mask_dir / f"{stem}.npz") as z:
                reg_p = z["soft_mask"].astype(np.float32)
                bin_m = z["binary_mask"].astype(bool)
                net_p = cv2.resize(z["net_median_256"].astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            reg_p = np.ones((h, w), dtype=np.float32)
            bin_m = np.ones((h, w), dtype=bool)
            net_p = np.zeros((h, w), dtype=np.float32)

        hard = apply_hard_input_mask(rgb, bin_m, net_p)
        records.append(
            {
                "stem": stem,
                "raw": rgb,
                "hard": hard,
                "reg_p": reg_p,
                "net_p": net_p,
                "density": density,
                "count": float(len(pts)),
            }
        )
    return records


def build_optimizer(model: torch.nn.Module, backbone: str) -> torch.optim.Optimizer:
    """Table S1b optimizer configuration."""
    if backbone in {"csrnet", "dm_count"}:
        fe_params = list(model.frontend.parameters())
        fe_ids = {id(p) for p in fe_params}
        rest_params = [p for p in model.parameters() if id(p) not in fe_ids]
        return torch.optim.AdamW(
            [{"params": fe_params, "lr": 3e-5}, {"params": rest_params, "lr": 3e-4}],
            weight_decay=1e-4,
        )
    return torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)


def main() -> None:
    args = parse_args()
    if args.fusion_mode != "raw" and args.mask_dir is None:
        raise ValueError("--mask-dir is required when --fusion-mode is not 'raw'")

    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads(args.split_json.read_text(encoding="utf-8-sig"))

    train_samples = load_samples(split["train"], args.image_dir, args.point_ann_dir, args.mask_dir)
    val_samples = load_samples(split["val"], args.image_dir, args.point_ann_dir, args.mask_dir)

    input_mode = "hard_input" if args.fusion_mode == "hard_input" else "raw"
    train_loader = DataLoader(
        SonarFishDataset(train_samples, input_mode=input_mode, augment=True, repeat=1),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        SonarFishDataset(val_samples, input_mode=input_mode, augment=False, repeat=1),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = build_counting_model(args.backbone, fusion_mode=args.fusion_mode, pretrained=True).to(device)
    criterion = (
        DMCountLoss(density_scale=DENSITY_SCALE).to(device)
        if args.backbone == "dm_count"
        else ForegroundWeightedMSELoss().to(device)
    )
    optimizer = build_optimizer(model, args.backbone)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_mae = float("inf")
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        for img_t, mask_t, dmap_t, _, _ in train_loader:
            img_t, mask_t, dmap_t = img_t.to(device), mask_t.to(device), dmap_t.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_scaled = model(img_t, mask_t)
            loss = criterion(pred_scaled, dmap_t)
            loss.backward()
            optimizer.step()
        scheduler.step()

        if epoch >= args.eval_start and (epoch % args.eval_interval == 0 or epoch == args.epochs):
            model.eval()
            abs_errs = []
            with torch.inference_mode():
                for img_t, mask_t, _, gt_cnt, _ in val_loader:
                    pred_scaled = model(img_t.to(device), mask_t.to(device))
                    pred_cnt = float(pred_scaled.sum().item()) / DENSITY_SCALE
                    abs_errs.append(abs(pred_cnt - float(gt_cnt.item())))
            val_mae = float(np.mean(abs_errs))
            if val_mae < best_mae:
                best_mae = val_mae
                best_epoch = epoch
                torch.save(model.state_dict(), args.output_dir / "best.pt")

    meta = {
        "backbone": args.backbone,
        "fusion_mode": args.fusion_mode,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_mae": best_mae,
    }
    (args.output_dir / "train_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Finished {args.backbone} ({args.fusion_mode}, seed={args.seed}): best val MAE = {best_mae:.2f} @ epoch {best_epoch}")


if __name__ == "__main__":
    main()
