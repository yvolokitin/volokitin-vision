"""Independent, signed side localization for VV Field's frozen context decoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .field_decoder import Decoder
from .field_decoder_data import CHANNELS, POINTS, WIDTH

BINS = 33
MID = BINS // 2
STEP = 0.015
MODES = ("mean", "median")


class EdgeHead(nn.Module):
    """Predict per-side displacement distributions in units of width or height."""

    def __init__(self):
        super().__init__()
        self.encode = nn.ModuleList(nn.Linear(w, 20) for w in CHANNELS)
        self.classes = nn.Embedding(80, 12)
        nn.init.normal_(self.classes.weight, std=0.1)
        n = len(CHANNELS) * POINTS * 20 + WIDTH + 12
        self.net = nn.Sequential(
            nn.BatchNorm1d(n),
            nn.Linear(n, 128),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 4 * BINS),
        )

    @staticmethod
    def signed(x):
        c, l, t, r, b = x.unbind(-2)
        return torch.cat((c, r - l, b - t, (r + l) * 0.5 - c, (b + t) * 0.5 - c), -1)

    def forward(self, rows, maps):
        if (
            rows.ndim != 2
            or rows.shape[1] != WIDTH + 6
            or maps.shape != (len(rows), POINTS * sum(CHANNELS))
        ):
            raise ValueError("Expected flattened rows and one feature vector per query")
        parts = maps.float().split([POINTS * w for w in CHANNELS], -1)
        features = [rows[:, 6:], self.classes(rows[:, 4].long())]
        for x, w, layer in zip(parts, CHANNELS, self.encode, strict=True):
            features.append(self.signed(layer(x.reshape(len(rows), POINTS, w))))
        return self.net(torch.cat(features, -1)).reshape(-1, 4, BINS)


def interpolate(edges):
    """Place the target between the two adjacent bin centres."""
    x = (edges / STEP + MID).clamp(0, BINS - 1)
    lo = x.floor().long()
    hi = (lo + 1).clamp_max(BINS - 1)
    alpha = x - lo
    return lo, hi, alpha


def offsets(logits, mode):
    """Posterior mean or a continuous median with uniform density within each bin."""
    prob = logits.softmax(-1)
    if mode == "mean":
        index = (prob * torch.arange(BINS, device=logits.device)).sum(-1)
    elif mode == "median":
        cdf = prob.cumsum(-1)
        i = (cdf < 0.5).sum(-1, keepdim=True).clamp_max(BINS - 1)
        extra = ((cdf.gather(-1, i) - 0.5) / prob.gather(-1, i).clamp_min(1e-8)).clamp(
            0, 1
        )
        index = (i + 0.5 - extra).squeeze(-1)
    else:
        raise ValueError("Unknown offset rule")
    return (index - MID) * STEP


def criterion(logits, target):
    y = target[:, 2:]
    lo, hi, alpha = interpolate(y)
    logp = logits.log_softmax(-1)

    def ce(idx):
        return -logp.gather(-1, idx.unsqueeze(-1)).squeeze(-1)

    distribution = ce(lo) * (1 - alpha) + ce(hi) * alpha
    smooth = F.smooth_l1_loss(offsets(logits, "mean"), y, beta=0.02, reduction="none")
    weights = 0.5 + 0.5 * target[:, 1]
    return ((distribution + 12 * smooth).mean(-1) * weights).sum() / weights.sum()


class EdgeDecoder(Decoder):
    """Reuse the frozen scoring stream and independently decode four edge offsets."""

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError("Invalid edge mode")
        super().__init__("context")
        self.rule = mode
        self.edge = EdgeHead()

    def forward(self, rows, maps=None):
        z, _ = super().forward(rows, maps)
        logits = self.edge(rows.flatten(0, 1), maps.flatten(0, 1))
        return z, offsets(logits, self.rule).reshape(*rows.shape[:2], 4)
