"""
EEGNet: Compact CNN for EEG (Lawhern et al.).
Architecture: Temporal conv -> Depthwise conv -> Separable conv -> Dense.
Input: (batch, C, T) or (batch, 1, C, T).
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout: float = 0.25,
        pool_mode: str = "max",
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_classes = n_classes
        # Block 1: Temporal convolution
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        # Depthwise conv (spatial)
        self.depthwise = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.act1 = nn.ELU()
        self.pool1 = nn.AvgPool2d((1, 4)) if pool_mode == "avg" else nn.MaxPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        # Block 2: Separable convolution
        self.separable = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.act2 = nn.ELU()
        self.pool2 = nn.AvgPool2d((1, 8)) if pool_mode == "avg" else nn.MaxPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        # Flatten size: (F2, 1, T') -> compute
        with torch.no_grad():
            x = torch.zeros(1, 1, n_channels, n_times)
            x = self.pool1(self.act1(self.bn2(self.depthwise(self.bn1(self.conv1(x))))))
            x = self.pool2(self.act2(self.bn3(self.separable(self.drop1(x)))))
            x = self.drop2(x)
            self._flat = x.numel()
        self.fc = nn.Linear(self._flat, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (B, C, T) -> (B, 1, C, T)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = self.act1(x)
        x = self.pool1(x)
        x = self.drop1(x)
        x = self.separable(x)
        x = self.bn3(x)
        x = self.act2(x)
        x = self.pool2(x)
        x = self.drop2(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x


def get_eegnet(
    n_channels: int,
    n_times: int,
    n_classes: int,
    **kwargs,
) -> EEGNet:
    return EEGNet(n_channels=n_channels, n_times=n_times, n_classes=n_classes, **kwargs)
