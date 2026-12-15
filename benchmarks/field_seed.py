"""Small-object proposal ranking on P2 prior to merging the four VV Field levels."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .field32_bootstrap import require

LIMIT = 1600
WIDTH = 60
BLENDS = (0.35, 0.75, 1.0)


def extract(feature, prediction, sizes):
    """Match the P2 local maximum policy and retain the cell identity for training."""
    cls, geo = prediction
    n, c, h, w = cls.shape
    require(
        (c, h, w) == (80, 160, 160)
        and feature.shape == (n, 48, h, w)
        and geo.shape == (n, 5, h, w)
        and len(sizes) == n
        and n > 0
        and all(
            len(size) == 2 and all(0 < value <= 640 for value in size) for size in sizes
        ),
        "Expected stride-4 Field features",
    )
    probability = cls.sigmoid()
    quality = geo[:, 4:5].sigmoid()
    rank = probability * quality
    axis = torch.arange(h, device=cls.device, dtype=torch.float32) * 4
    dims = geo.new_tensor(sizes)
    valid = (axis[None, None, :, None] < dims[:, 1, None, None, None]) & (
        axis[None, None, None, :] < dims[:, 0, None, None, None]
    )
    best = rank.amax(dim=1, keepdim=True).masked_fill(~valid, -1)
    adjacent = F.max_pool2d(best, 3, 1, 1)
    factor = torch.where(best == adjacent, 1.0, 0.25)
    top = (rank * factor).masked_fill(~valid, -1).flatten(1)
    scores, indices = top.topk(LIMIT)
    loc = indices % (h * w)

    def lookup(x):
        return x.flatten(2).gather(2, loc[:, None].expand(-1, x.shape[1], -1))

    shape = lookup(geo)
    center = (torch.stack([loc % w, loc // w], 1) + 0.5 + shape[:, :2].clamp(-3, 3)) * 4
    size = shape[:, 2:4].clamp(-5, 5).exp() * 12
    label = indices // (h * w)
    raw = probability.flatten(1).gather(1, indices)
    boxes = torch.cat(
        (
            center - size,
            center + size,
            label[:, None],
            raw[:, None],
            shape[:, 4:5].sigmoid(),
            scores[:, None],
        ),
        1,
    ).transpose(1, 2)
    details = torch.cat(
        (
            lookup(feature),
            shape,
            cls.flatten(1).gather(1, indices)[:, None],
            lookup(best),
            lookup(adjacent),
            lookup(F.avg_pool2d(best.clamp_min(0), 3, 1, 1)),
            lookup(factor),
            raw[:, None],
            label[:, None],
        ),
        1,
    ).transpose(1, 2)
    return boxes, details.half()


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.classes = nn.Embedding(80, 8)
        nn.init.normal_(self.classes.weight, std=0.10)
        self.net = nn.Sequential(
            nn.Linear(WIDTH - 1 + 8, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 48),
            nn.SiLU(),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, details):
        emb = self.classes(details[..., -1].long())
        x = torch.cat((details[..., :-1].float(), emb), -1)
        return self.net(x).squeeze(-1)


def apply_rank(boxes, details, residual, alpha):
    if alpha == 0:
        return boxes
    require(alpha in BLENDS, "Unregistered blend")
    require(
        residual.shape == boxes.shape[:-1]
        and details.shape == (*residual.shape, WIDTH),
        "Mismatched P2 proposals",
    )
    original = boxes[..., 5]
    changed = torch.sigmoid(torch.logit(original, eps=1e-7) + alpha * residual)
    # A zero-initialized head must preserve exact scores and still get gradients.
    unchanged = original.detach() + (changed - changed.detach())
    p = torch.where(residual == 0, unchanged, changed)
    rank = p * boxes[..., 6] * details[..., -3].float()
    rank = torch.where(
        residual == 0, boxes[..., 7].detach() + (rank - rank.detach()), rank
    )
    adjusted = torch.cat(
        (boxes[..., :5], p.unsqueeze(-1), boxes[..., 6:7], rank.unsqueeze(-1)), -1
    )
    return torch.where(boxes[..., 7:8] > 0, adjusted, boxes)
