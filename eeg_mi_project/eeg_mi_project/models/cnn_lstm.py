"""CNN-LSTM hybrid: 1D conv for local features, LSTM for temporal context."""

import torch
import torch.nn as nn
from typing import Optional


class CNN_LSTM(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        n_conv_filters: int = 32,
        kernel_size: int = 7,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_channels, n_conv_filters, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(n_conv_filters),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout),
        )
        # After conv: (B, n_conv_filters, T//2)
        self.lstm = nn.LSTM(
            n_conv_filters,
            lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0,
            bidirectional=False,
        )
        with torch.no_grad():
            x = torch.zeros(1, n_channels, n_times)
            x = self.conv(x)
            T = x.size(2)
            x = x.permute(0, 2, 1)
            x, _ = self.lstm(x)
            self._flat = x.size(1) * x.size(2)
        self.fc = nn.Sequential(
            nn.Linear(self._flat, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = x.flatten(1)
        x = self.fc(x)
        return x
