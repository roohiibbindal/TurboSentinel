"""PyTorch sequence architectures for multivariate sensor windows (N, W, F).

* ``LSTMAttentionClassifier`` - stacked LSTM with additive attention pooling, so the
  network can weight the cycles in the window where degradation accelerates.
* ``TemporalCNNClassifier`` - dilated 1-D convolutions (TCN-style residual blocks)
  with global average + max pooling; cheaper and more parallel than an RNN.

Both output a single logit for P(failure within the horizon).
"""
from __future__ import annotations

import torch
from torch import nn


class LSTMAttentionClassifier(nn.Module):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.config = {"arch": "lstm", "n_features": n_features, "hidden": hidden, "layers": layers,
                       "dropout": dropout}
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.attn = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(nn.LayerNorm(hidden * 2), nn.Dropout(dropout),
                                  nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)                                  # (N, W, H)
        w = torch.softmax(self.attn(h).squeeze(-1), dim=1)   # (N, W)
        context = torch.einsum("nw,nwh->nh", w, h)
        return torch.cat([context, h[:, -1]], dim=1)         # attention summary + last state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(-1)


class _TCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch), nn.GELU(), nn.Dropout(dropout),
            nn.Conv1d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation),
            nn.BatchNorm1d(ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class TemporalCNNClassifier(nn.Module):
    def __init__(self, n_features: int, channels: int = 64, dilations: tuple[int, ...] = (1, 2, 4, 8),
                 dropout: float = 0.2):
        super().__init__()
        self.config = {"arch": "tcn", "n_features": n_features, "channels": channels,
                       "dilations": list(dilations), "dropout": dropout}
        self.inp = nn.Conv1d(n_features, channels, kernel_size=1)
        self.blocks = nn.Sequential(*[_TCNBlock(channels, d, dropout) for d in dilations])
        self.head = nn.Sequential(nn.Linear(channels * 2, channels), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.blocks(self.inp(x.transpose(1, 2)))        # (N, C, W)
        pooled = torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        return self.head(pooled).squeeze(-1)


def build_network(config: dict) -> nn.Module:
    cfg = dict(config)
    arch = cfg.pop("arch")
    if arch == "lstm":
        return LSTMAttentionClassifier(**cfg)
    if arch == "tcn":
        cfg["dilations"] = tuple(cfg["dilations"])
        return TemporalCNNClassifier(**cfg)
    raise ValueError(f"unknown architecture {arch!r}")
