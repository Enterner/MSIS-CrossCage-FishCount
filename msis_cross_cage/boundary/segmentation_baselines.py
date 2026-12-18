"""Stage I segmentation models: dual-class YOLO11n-seg and direct segmentation baselines.

Matches Section 3.3.1, Section 3.5.1, and Table S1b:
- Dual-class YOLO11n-seg (Ultralytics, 800x800, COCO-pretrained)
- Direct segmentation baselines via segmentation-models-pytorch (v0.5.0, 320x320):
  U-Net (ResNet18), DeepLabV3+ (ResNet18), and SegFormer-B0 (MiT-B0)
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch


def extract_yolo_responses_256(
    yolo_model,
    image_path: str | Path,
    conf_thr: float = 0.10,
    net_class_id: int = 0,
    region_class_id: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Run dual-class YOLO11n-seg and resample merged instance masks to 256x256 (Section 3.3.1).

    Returns:
        net_256: Area-resampled netting-echo response map (256x256, float32).
        reg_256: Area-resampled direct region response map (256x256, float32).
        orig_hw: Original image (H, W).
    """
    results = yolo_model.predict(
        source=str(image_path),
        imgsz=800,
        conf=conf_thr,
        verbose=False,
    )
    res = results[0]
    h, w = res.orig_shape[:2]
    net_full = np.zeros((h, w), dtype=np.float32)
    reg_full = np.zeros((h, w), dtype=np.float32)

    if res.masks is not None and res.boxes is not None and len(res.boxes) > 0:
        masks_np = res.masks.data.cpu().numpy()
        cls_np = res.boxes.cls.cpu().numpy().astype(int)
        for inst_mask, cls_id in zip(masks_np, cls_np):
            resized = cv2.resize(inst_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if cls_id == net_class_id:
                np.maximum(net_full, resized, out=net_full)
            elif cls_id == region_class_id:
                np.maximum(reg_full, resized, out=reg_full)

    net_256 = cv2.resize(net_full, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    reg_256 = cv2.resize(reg_full, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    return net_256, reg_256, (h, w)


def build_direct_segmentation_baseline(
    arch: str,
    encoder_weights: str | None = "imagenet",
) -> torch.nn.Module:
    """Instantiate U-Net, DeepLabV3+, or SegFormer-B0 via segmentation-models-pytorch."""
    import segmentation_models_pytorch as smp

    arch_key = arch.lower()
    if arch_key == "unet":
        return smp.Unet(encoder_name="resnet18", encoder_weights=encoder_weights, in_channels=3, classes=1)
    if arch_key == "deeplabv3plus":
        return smp.DeepLabV3Plus(encoder_name="resnet18", encoder_weights=encoder_weights, in_channels=3, classes=1)
    if arch_key == "segformer_b0":
        return smp.Segformer(encoder_name="mit_b0", encoder_weights=encoder_weights, in_channels=3, classes=1)
    raise ValueError(f"Unknown direct segmentation baseline: {arch!r}")
