"""Stage II fish-counting models and boundary-fusion architectures.

Implements the four evaluated counting backbones (Section 3.5.2 & Table S1b):
- MCNN (Zhang et al., 2016)
- CSRNet (Li et al., 2018) with VGG16-BN front end
- DM-Count (Wang et al., 2020) with VGG19-BN front end
- FS-MCNN (Feng et al., 2023) four-column sonar density network

And the boundary-fusion wrappers (Section 3.5.3, Fig. S1):
- feature_mgis: Feature-level soft gating (mask-guided interference suppression, MGIS)
- output_gate:  Training/inference output-level soft gating D_gate = m * D (Eq. 6)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _build_vgg16_bn_frontend(pretrained: bool = True) -> nn.Sequential:
    weights = models.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None
    vgg = models.vgg16_bn(weights=weights)
    # Up to conv4_3 (3 MaxPool layers -> 1/8 resolution, 512 channels)
    return nn.Sequential(*list(vgg.features.children())[:33])


class MCNN(nn.Module):
    """Multi-Column CNN (Zhang et al., 2016) outputting 1/8-scale nonnegative density."""

    def __init__(self) -> None:
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(3, 16, 9, padding=4), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 7, padding=3), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 16, 7, padding=3), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 8, 7, padding=3), nn.BatchNorm2d(8), nn.ReLU(inplace=True),
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(3, 20, 7, padding=3), nn.BatchNorm2d(20), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(20, 40, 5, padding=2), nn.BatchNorm2d(40), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(40, 20, 5, padding=2), nn.BatchNorm2d(20), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(20, 10, 5, padding=2), nn.BatchNorm2d(10), nn.ReLU(inplace=True),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(3, 24, 5, padding=2), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 12, 3, padding=1), nn.BatchNorm2d(12), nn.ReLU(inplace=True),
        )
        self.fuse = nn.Sequential(nn.Conv2d(30, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.fuse(torch.cat([self.branch1(x), self.branch2(x), self.branch3(x)], dim=1))


class CSRNet(nn.Module):
    """Dilated convolutional counting network (Li et al., 2018) with VGG16-BN front end."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.frontend = _build_vgg16_bn_frontend(pretrained=pretrained)
        self.backend = nn.Sequential(
            nn.Conv2d(512, 512, 3, padding=2, dilation=2), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, 3, padding=2, dilation=2), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=2, dilation=2), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=2, dilation=2), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
        )
        self.head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.ReLU(inplace=True))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.backend(self.frontend(x)))


class DMCountNet(nn.Module):
    """DM-Count architecture (Wang et al., 2020) outputting 1/8-scale nonnegative density."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.VGG19_BN_Weights.IMAGENET1K_V1 if pretrained else None
        vgg = models.vgg19_bn(weights=weights)
        self.frontend = nn.Sequential(*list(vgg.features.children())[:39])
        self.reg_layer = nn.Sequential(
            nn.Conv2d(512, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.reg_layer(self.frontend(x))


class ResConvBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, k: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.skip = (
            nn.Identity()
            if in_c == out_c
            else nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class FSMCNN(nn.Module):
    """Four-column sonar fish-counting network (FS-MCNN, adapted from Feng et al., 2023)."""

    def __init__(self) -> None:
        super().__init__()

        def make_col(k1: int, k2: int, c1: int, c2: int, c3: int) -> nn.Sequential:
            return nn.Sequential(
                ResConvBlock(3, c1, k1),
                nn.MaxPool2d(2),
                ResConvBlock(c1, c2, k2),
                nn.MaxPool2d(2),
                ResConvBlock(c2, c3, 3),
                nn.MaxPool2d(2),
                ResConvBlock(c3, c3 // 2, 3),
            )

        self.col_xl = make_col(9, 7, 16, 32, 32)
        self.col_lg = make_col(7, 5, 20, 40, 32)
        self.col_md = make_col(5, 3, 24, 48, 32)
        self.col_sm = make_col(3, 3, 24, 48, 32)

        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(64, 16, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 64, 1),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        feat = torch.cat([self.col_xl(x), self.col_lg(x), self.col_md(x), self.col_sm(x)], dim=1)
        feat = feat * self.se(feat)
        return self.head(feat)


class MGIS(nn.Module):
    """Feature-level soft gating (mask-guided interference suppression, Supplementary S1).

    Modulates features by (1 + gamma * H) * (0.10 + 0.90 * M), where H is produced
    from bilinearly aligned [M, netting_response] via two 3x3 conv layers + Sigmoid.
    """

    def __init__(self, channels: int = 64) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.tensor(0.5))

    def forward(self, feat: torch.Tensor, mask_2ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        aligned = F.interpolate(mask_2ch, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        m_region = aligned[:, 0:1]
        h_attn = self.gate(aligned)
        return feat * (1.0 + self.gamma * h_attn) * (0.10 + 0.90 * m_region), m_region


class FSMCNNFusion(FSMCNN):
    """FS-MCNN supporting no-gating, hard_input, feature_mgis, and output_gate modes."""

    def __init__(self, fusion_mode: str = "output_gate") -> None:
        super().__init__()
        self.fusion_mode = fusion_mode
        if fusion_mode == "feature_mgis":
            self.mgis = MGIS(channels=64)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        feat = torch.cat([self.col_xl(x), self.col_lg(x), self.col_md(x), self.col_sm(x)], dim=1)
        feat = feat * self.se(feat)
        if self.fusion_mode == "feature_mgis" and mask is not None:
            feat, _ = self.mgis(feat, mask)
        density = self.head(feat)
        if self.fusion_mode == "output_gate" and mask is not None:
            m = F.interpolate(mask[:, :1], size=density.shape[-2:], mode="bilinear", align_corners=False)
            density = density * m
        return density


class CSRNetFusion(CSRNet):
    """CSRNet supporting no-gating, hard_input, feature_mgis, and output_gate modes."""

    def __init__(self, fusion_mode: str = "output_gate", pretrained: bool = True) -> None:
        super().__init__(pretrained=pretrained)
        self.fusion_mode = fusion_mode
        if fusion_mode == "feature_mgis":
            self.mgis = MGIS(channels=512)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        feat = self.frontend(x)
        if self.fusion_mode == "feature_mgis" and mask is not None:
            feat, _ = self.mgis(feat, mask)
        density = self.head(self.backend(feat))
        if self.fusion_mode == "output_gate" and mask is not None:
            m = F.interpolate(mask[:, :1], size=density.shape[-2:], mode="bilinear", align_corners=False)
            density = density * m
        return density


def build_counting_model(
    backbone: str,
    fusion_mode: str = "raw",
    pretrained: bool = True,
) -> nn.Module:
    """Factory for all counting models and fusion conditions in the paper."""
    key = backbone.lower()
    if fusion_mode == "raw":
        if key == "mcnn":
            return MCNN()
        if key == "csrnet":
            return CSRNet(pretrained=pretrained)
        if key == "dm_count":
            return DMCountNet(pretrained=pretrained)
        if key == "fs_mcnn":
            return FSMCNN()
        raise ValueError(f"Unsupported backbone: {backbone!r}")
    if key == "fs_mcnn":
        return FSMCNNFusion(fusion_mode=fusion_mode)
    if key == "csrnet":
        return CSRNetFusion(fusion_mode=fusion_mode, pretrained=pretrained)
    raise ValueError(f"Fusion mode {fusion_mode!r} is only defined for fs_mcnn and csrnet")
