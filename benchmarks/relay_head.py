"""Learn a fresh query classifier, uncertainty and box head from a deeper teacher.

No source weights or score tensors enter the forward pass. Training pairs
initialize a semantic projection by regularized least squares.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def evidence(corners, boxes):
    """Treat each edge as an ordered distribution, including ambiguous modes."""
    prob = corners.unflatten(-1, (4, 33)).softmax(-1)
    peaks = prob.topk(6, dim=-1).values
    mass = prob[..., :16].sum(-1)
    entropy = -(prob * prob.clamp_min(1e-8).log()).sum(-1)
    size = boxes[..., 2:].clamp_min(1e-4)
    center = boxes[..., :2]
    margin = (torch.minimum(center, 1 - center) / size - 0.5).clamp(-1, 2)
    return torch.cat(
        [
            peaks.flatten(-2) * 4,
            mass,
            entropy,
            prob[..., 16],
            center,
            size,
            size.log() / 4,
            margin,
        ],
        -1,
    )


class RelayHead(nn.Module):
    """Distilled semantic projection with a learned per-side reliability branch."""

    def __init__(self, width=192, classes=80, inner=192):
        super().__init__()
        self.projection = nn.Linear(width, classes)
        self.trunk = nn.Sequential(
            nn.Linear(width + 44, inner), nn.SiLU(), nn.Linear(inner, inner), nn.SiLU()
        )
        self.adjust = nn.Linear(inner, classes)
        self.local = nn.Sequential(
            nn.Linear(44, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU()
        )
        self.decide = nn.Linear(inner + 32, 5)
        for m in (self.decide, self.adjust):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def decode(self, state, context, boxes):
        h = self.trunk(torch.cat([state, context], -1))
        local = self.local(context)
        z = self.decide(torch.cat([h, local], -1))
        logits = self.projection(state) + self.adjust(h) + z[..., :1]
        delta = 0.09 * z[..., 1:].tanh()
        near, far = delta.chunk(2, -1)
        size = boxes[..., 2:]
        refined = torch.cat(
            [boxes[..., :2] + (near + far) * 0.5 * size, size * (1 + far - near)], -1
        )
        return logits, refined

    def forward(self, state, corners, boxes):
        return self.decode(state, evidence(corners, boxes), boxes)

    @torch.no_grad()
    def fit_projection(self, pairs, penalty=0.1):
        """Streaming ridge fit in float64 on CPU, without penalizing the intercept."""
        d = self.projection.in_features
        c = self.projection.out_features
        if not math.isfinite(penalty) or penalty <= 0:
            raise ValueError("Expected positive ridge penalty")
        gram = torch.zeros(d + 1, d + 1, dtype=torch.float64)
        cross = torch.zeros(d + 1, c, dtype=torch.float64)
        for features, logits in pairs:
            if (
                features.shape[:-1] != logits.shape[:-1]
                or features.shape[-1] != d
                or logits.shape[-1] != c
            ):
                raise ValueError("Expected matching query features and scores")
            x = F.pad(
                features.detach().cpu().double().reshape(-1, d), (0, 1), value=1.0
            )
            y = logits.detach().cpu().double().reshape(-1, c)
            gram.addmm_(x.T, x)
            cross.addmm_(x.T, y)
        if (
            gram[-1, -1] == 0
            or not torch.isfinite(gram).all()
            or not torch.isfinite(cross).all()
        ):
            raise ValueError("Missing or non-finite observations")
        gram.diagonal()[:-1].add_(penalty)
        coef = torch.linalg.solve(gram, cross)
        if not torch.isfinite(coef.to(self.projection.weight.dtype)).all():
            raise ValueError("Non-finite semantic projection")
        self.projection.weight.copy_(coef[:-1].T)
        self.projection.bias.copy_(coef[-1])


def distill(outputs, logits, boxes, target):
    """Distill fixed teacher outputs. Crowd masks apply to supervised labels only."""
    z, b = outputs
    logits, boxes, target = logits.detach(), boxes.detach(), target.detach()
    p = logits.sigmoid()
    confidence = p.amax(-1, keepdim=True)
    mask = target[..., :-5] >= 0
    gt = target[..., :-5].clamp_min(0)
    near = (logits >= logits.amax(-1, keepdim=True) - 3.5) | (gt > 0)
    diff = (z - logits).square()
    score = (diff * (0.015 + near * (0.12 + confidence + 2 * p))).sum(-1).mean()
    cls = F.binary_cross_entropy_with_logits(z, gt, reduction="none")
    labels = (mask * near * cls).sum(-1).mean()
    wh = boxes[..., 2:].clamp_min(0.005)
    scale = torch.cat([wh, wh], -1)
    box_delta = ((b - boxes) / scale).clamp(-0.25, 0.25)
    position = F.smooth_l1_loss(
        box_delta, torch.zeros_like(box_delta), beta=0.012, reduction="none"
    )
    student = torch.cat(
        [b[..., :2] - 0.5 * b[..., 2:], b[..., :2] + 0.5 * b[..., 2:]], -1
    ).clamp(0, 1)
    offset = ((student - target[..., -5:-1]) / scale).clamp(-0.25, 0.25)
    align = F.smooth_l1_loss(
        offset, torch.zeros_like(offset), beta=0.025, reduction="none"
    )
    return (
        score
        + 0.4 * labels
        + 20 * (position * (confidence + 0.015)).mean()
        + 4 * (align * target[..., -1:]).mean()
    )
