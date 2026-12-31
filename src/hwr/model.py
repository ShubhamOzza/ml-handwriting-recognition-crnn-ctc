"""The CRNN from the Keras handwriting example, rebuilt in PyTorch.

Two convolution blocks read strokes from a 32 x 128 word image, the width becomes the time axis, two bidirectional
LSTMs read the sequence both ways, and a dense layer gives character probabilities at each of 32 time steps. CTC
loss trains it without knowing where each character sits.
"""
from __future__ import annotations

import torch
from torch import nn


class CRNN(nn.Module):
    def __init__(self, n_classes: int, height: int = 32, width: int = 128, cfg: dict | None = None):
        super().__init__()
        cfg = cfg or {}
        c1, c2 = cfg.get("conv_filters", [32, 64])
        dense, drop = cfg.get("dense_units", 64), cfg.get("dense_dropout", 0.2)
        l1, l2 = cfg.get("lstm_units", [128, 64])
        lstm_drop = cfg.get("lstm_dropout", 0.25)
        self.conv = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        feat = (height // 4) * c2
        self.dense = nn.Sequential(nn.Linear(feat, dense), nn.ReLU(), nn.Dropout(drop))
        self.lstm1 = nn.LSTM(dense, l1, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(lstm_drop)
        self.lstm2 = nn.LSTM(2 * l1, l2, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(lstm_drop)
        self.out = nn.Linear(2 * l2, n_classes)   # class 0 is the CTC blank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, height, width) in [0, 1]. Returns log-probabilities (time, batch, classes)."""
        f = self.conv(x)                                   # (b, c, h/4, w/4)
        b, c, h, w = f.shape
        f = f.permute(0, 3, 1, 2).reshape(b, w, c * h)     # width is time
        f = self.dense(f)
        f, _ = self.lstm1(f)
        f, _ = self.lstm2(self.drop1(f))
        f = self.out(self.drop2(f))
        return f.log_softmax(-1).permute(1, 0, 2)
