"""Small single-burst CSI model for low-latency count and zone inference."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class BurstCSIModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, 7, stride=2, padding=3, bias=False),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv1d(16, 32, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Dropout(0.15))
        self.count = nn.Linear(64, 4)
        self.zones = nn.Linear(64, 9)

    def forward(self, x):
        shared = self.head(self.features(x))
        return self.count(shared), self.zones(shared)


def encode_csi(csi: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    value = np.log(np.maximum(np.abs(np.asarray(csi)), 1e-12))
    return np.clip((value - mean) / np.maximum(std, 1e-5), -10, 10).astype(np.float32)


def topk_zones(zone_logits, count: int) -> np.ndarray:
    mask = np.zeros(9, dtype=np.int8)
    if count:
        probability = np.asarray(zone_logits).reshape(9)
        mask[np.argsort(probability)[-int(count):]] = 1
    return mask

