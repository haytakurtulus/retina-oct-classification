"""
Two Distinct From-Scratch CNN Architectures for Stage 4 (VS02 Retina OCT)

1. ScratchResCNN:
   - Classic 4-stage Residual CNN (3 -> 32 -> 64 -> 128 -> 256) with BatchNorm,
     SiLU activation, residual skip connections, GlobalAvgPool, and Dropout.
2. ScratchDepthwiseCNN:
   - Distinct mobile / multi-scale architecture: parallel multi-scale stem (3x3 + 5x5)
     followed by Inverted Residual Depthwise-Separable blocks (MobileNetV2-style)
     and Global Avg+Max Concatenation Pooling.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class ScratchResCNN(nn.Module):
    """From-scratch 4-stage Residual CNN (~1.46M parameters)."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = nn.Sequential(ResidualBlock(32, 32, stride=1), ResidualBlock(32, 32, stride=1))
        self.stage2 = nn.Sequential(ResidualBlock(32, 64, stride=2), ResidualBlock(64, 64, stride=1))
        self.stage3 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128, stride=1))
        self.stage4 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256, stride=1))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        return self.head(self.pool(feat))


class DepthwiseSepBlock(nn.Module):
    """Inverted residual depthwise-separable conv block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, expand_ratio: int = 3) -> None:
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_res = (stride == 1 and in_ch == out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class ScratchDepthwiseCNN(nn.Module):
    """From-scratch Multi-Scale Stem + Depthwise-Separable CNN (~0.62M parameters)."""

    def __init__(self, num_classes: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        # Multi-scale parallel stem (3x3 fine + 5x5 broader texture)
        self.stem_3x3 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.stem_5x5 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseSepBlock(32, 48, stride=2, expand_ratio=3),
            DepthwiseSepBlock(48, 48, stride=1, expand_ratio=3),
            DepthwiseSepBlock(48, 96, stride=2, expand_ratio=3),
            DepthwiseSepBlock(96, 96, stride=1, expand_ratio=3),
            DepthwiseSepBlock(96, 160, stride=2, expand_ratio=3),
            DepthwiseSepBlock(160, 160, stride=1, expand_ratio=3),
            DepthwiseSepBlock(160, 256, stride=2, expand_ratio=3),
            DepthwiseSepBlock(256, 256, stride=1, expand_ratio=3),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(512, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([self.stem_3x3(x), self.stem_5x5(x)], dim=1)
        return self.blocks(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        pooled = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1)
        return self.head(pooled)
