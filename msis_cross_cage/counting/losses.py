"""Loss functions for Stage II density-map fish counting (Section 3.5.2 & Table S1b).

- ForegroundWeightedMSELoss: w = 5.0 where gt_scaled > 0.05 else 1.0 (with density scale 100)
- DMCountLoss: ForegroundWeightedMSELoss + 0.1 * L1_count + 2.0 * Sinkhorn_OT + 0.5 * TV
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ForegroundWeightedMSELoss(nn.Module):
    """Foreground-weighted pixelwise MSE loss (Table S1b)."""

    def __init__(self, fg_threshold: float = 0.05, fg_weight: float = 5.0) -> None:
        super().__init__()
        self.fg_threshold = fg_threshold
        self.fg_weight = fg_weight

    def forward(self, pred_scaled: torch.Tensor, gt_scaled: torch.Tensor) -> torch.Tensor:
        weight = torch.where(gt_scaled > self.fg_threshold, self.fg_weight, 1.0)
        return (weight * (pred_scaled - gt_scaled) ** 2).mean()


def build_cost_matrix(grid_size: int = 25, device: torch.device | str = "cpu") -> torch.Tensor:
    """Build squared Euclidean transport cost matrix on [0, 1]^2."""
    coords = torch.linspace(0.0, 1.0, grid_size, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pts = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=1)
    diff = pts[:, None, :] - pts[None, :, :]
    return (diff ** 2).sum(dim=-1)


def sinkhorn_ot_loss(
    pred_density: torch.Tensor,
    gt_density: torch.Tensor,
    cost_matrix: torch.Tensor,
    eps: float = 0.05,
    n_iters: int = 20,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Sinkhorn optimal transport loss (25x25 pooled) and TV loss (100x100)."""
    p = F.avg_pool2d(pred_density, 4) * 16.0
    g = F.avg_pool2d(gt_density, 4) * 16.0
    bsz = p.shape[0]

    p_flat = p.reshape(bsz, -1).float()
    g_flat = g.reshape(bsz, -1).float()
    p_prob = (p_flat + 1e-8) / (p_flat.sum(dim=1, keepdim=True) + 1e-8 * p_flat.shape[1])
    g_prob = (g_flat + 1e-8) / (g_flat.sum(dim=1, keepdim=True) + 1e-8 * g_flat.shape[1])

    kernel = torch.exp(-cost_matrix / eps)
    u = torch.ones_like(p_prob) / p_prob.shape[1]
    for _ in range(n_iters):
        v = g_prob / (u @ kernel + 1e-8)
        u = p_prob / (v @ kernel.t() + 1e-8)

    ot = (u * (v @ (kernel * cost_matrix).t())).sum(dim=1).mean()

    pf_full = pred_density.reshape(bsz, -1).float()
    gf_full = gt_density.reshape(bsz, -1).float()
    pf_n = pf_full / (pf_full.sum(dim=1, keepdim=True) + 1e-6)
    gf_n = gf_full / (gf_full.sum(dim=1, keepdim=True) + 1e-6)
    tv = 0.5 * torch.abs(pf_n - gf_n).sum(dim=1).mean()
    return ot, tv


class DMCountLoss(nn.Module):
    """Combined DM-Count training objective (Table S1b: MSE + 0.1 L1 + 2.0 OT + 0.5 TV)."""

    def __init__(
        self,
        density_scale: float = 100.0,
        l1_weight: float = 0.1,
        ot_weight: float = 2.0,
        tv_weight: float = 0.5,
        ot_grid_size: int = 25,
    ) -> None:
        super().__init__()
        self.mse = ForegroundWeightedMSELoss()
        self.density_scale = density_scale
        self.l1_weight = l1_weight
        self.ot_weight = ot_weight
        self.tv_weight = tv_weight
        self.register_buffer("cost_matrix", build_cost_matrix(ot_grid_size, device="cpu"))

    def forward(self, pred_scaled: torch.Tensor, gt_scaled: torch.Tensor) -> torch.Tensor:
        mse_loss = self.mse(pred_scaled, gt_scaled)
        pred_d = pred_scaled / self.density_scale
        gt_d = gt_scaled / self.density_scale
        count_l1 = torch.abs(pred_d.sum(dim=(1, 2, 3)) - gt_d.sum(dim=(1, 2, 3))).mean()
        ot_loss, tv_loss = sinkhorn_ot_loss(pred_d, gt_d, self.cost_matrix)
        return mse_loss + self.l1_weight * count_l1 + self.ot_weight * ot_loss + self.tv_weight * tv_loss
