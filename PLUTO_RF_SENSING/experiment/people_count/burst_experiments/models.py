"""Compact neural models for one CSI burst at a time."""
from __future__ import annotations

import torch
from torch import nn


class Residual1D(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, channels), nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class BurstNetwork(nn.Module):
    def __init__(self, family: str, channels: int):
        super().__init__()
        self.family = family
        if family == "MLP":
            self.encoder = nn.Sequential(
                nn.Flatten(), nn.Linear(channels*256, 256), nn.LayerNorm(256), nn.GELU(),
                nn.Dropout(.20), nn.Linear(256, 96), nn.GELU(),
            )
            width = 96
        elif family == "CNN1D":
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, 32, 7, stride=2, padding=3, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
                nn.GroupNorm(8, 64), nn.GELU(),
                nn.Conv1d(64, 96, 5, stride=2, padding=2, bias=False),
                nn.GroupNorm(8, 96), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            )
            width = 96
        elif family == "ResNet1D":
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, 32, 7, stride=2, padding=3, bias=False),
                nn.GroupNorm(8, 32), nn.GELU(),
                Residual1D(32), nn.AvgPool1d(2),
                nn.Conv1d(32, 64, 3, padding=1, stride=2, bias=False),
                nn.GroupNorm(8, 64), nn.GELU(),
                Residual1D(64), nn.AvgPool1d(2),
                Residual1D(64, dilation=2), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            )
            width = 64
        elif family == "DSCNN":
            self.encoder = nn.Sequential(
                nn.Conv1d(channels, 24, 9, stride=2, padding=4, bias=False),
                nn.GroupNorm(6, 24), nn.GELU(),
                nn.Conv1d(24, 24, 7, stride=2, padding=3, groups=24, bias=False),
                nn.Conv1d(24, 64, 1, bias=False), nn.GroupNorm(8, 64), nn.GELU(),
                nn.Conv1d(64, 64, 5, stride=2, padding=2, groups=64, bias=False),
                nn.Conv1d(64, 96, 1, bias=False), nn.GroupNorm(8, 96), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            )
            width = 96
        elif family == "PatchTransformer":
            self.patch = nn.Conv1d(channels, 64, kernel_size=8, stride=8)
            self.position = nn.Parameter(torch.zeros(1, 32, 64))
            layer = nn.TransformerEncoderLayer(
                d_model=64, nhead=4, dim_feedforward=128, dropout=.10,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(64)
            width = 64
        else:
            raise ValueError(f"Unknown burst model family: {family}")
        self.head = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Dropout(.15))
        self.count = nn.Linear(64, 4)
        self.zone = nn.Linear(64, 9)

    def forward(self, x):
        if self.family == "PatchTransformer":
            x = self.patch(x).transpose(1, 2)
            x = self.norm(self.encoder(x + self.position)).mean(dim=1)
        else:
            x = self.encoder(x)
        x = self.head(x)
        return self.count(x), self.zone(x)


class DoubleConv2D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class BurstUNet(nn.Module):
    """2D U-Net classifier over a time-ordered burst x subcarrier CSI image."""
    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.enc1 = DoubleConv2D(1, 16)
        self.enc2 = DoubleConv2D(16, 32)
        self.enc3 = DoubleConv2D(32, 64)
        self.bottleneck = DoubleConv2D(64, 96)
        self.up3 = nn.ConvTranspose2d(96, 64, 2, stride=2)
        self.dec3 = DoubleConv2D(128, 64)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = DoubleConv2D(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = DoubleConv2D(32, 16)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 64), nn.GELU())
        self.count = nn.Linear(64, 4)
        self.zone = nn.Linear(64, 9)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))
        latent = self.bottleneck(self.pool(x3))
        x = self.dec3(torch.cat([self.up3(latent), x3], dim=1))
        x = self.dec2(torch.cat([self.up2(x), x2], dim=1))
        x = self.dec1(torch.cat([self.up1(x), x1], dim=1))
        x = self.head(x)
        return self.count(x), self.zone(x)


def build_model(family: str, channels: int) -> BurstNetwork:
    return BurstNetwork(family, channels)

