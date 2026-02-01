"""1D CNN for EEG: temporal convolutions over (C, T)."""

import torch
import torch.nn as nn
from typing import List


class CNN1D(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        n_filters: List[int] = [32, 64, 128],
        kernel_sizes: List[int] = [7, 5, 3],
        dropout: float = 0.4,
    ):
        super().__init__()
        assert len(n_filters) == len(kernel_sizes)
        layers = []
        in_ch = n_channels
        for i, (nf, ks) in enumerate(zip(n_filters, kernel_sizes)):
            layers += [
                nn.Conv1d(in_ch, nf, ks, padding=ks // 2),
                nn.BatchNorm1d(nf),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(dropout),
            ]
            in_ch = nf
        self.conv = nn.Sequential(*layers)
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_times)
            x = self.conv(x)
            self._flat = x.numel()
        self.fc = nn.Sequential(
            nn.Linear(self._flat, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x
