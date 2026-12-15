"""Joint recognition and localization from two consecutive decoder states.

The head replaces the donor's final classification and localization-quality
modules. It never uses the donor's predicted scores as inference features.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .query_source import xyxy

KINDS = ("margins", "motion", "joint")
WIDTH = 66


def relations(boxes, logits):
    """Same-label competition and cross-label ambiguity, excluding the query itself."""
    scores, labels = logits.max(-1)
    strength = scores.sigmoid()
    a, b = xyxy(boxes).chunk(2, -1)
    delta = torch.minimum(b.unsqueeze(-2), b.unsqueeze(-3)) - torch.maximum(
        a.unsqueeze(-2), a.unsqueeze(-3)
    )
    interior = delta.clamp_min(0).prod(-1)
    area = (b - a).clamp_min(0).prod(-1)
    overlap = interior / (area.unsqueeze(-1) + area.unsqueeze(-2) - interior).clamp_min(
        1e-8
    )
    overlap = overlap.masked_fill(
        torch.eye(boxes.shape[-2], device=boxes.device, dtype=torch.bool), 0
    )
    same = labels.unsqueeze(-1) == labels.unsqueeze(-2)
    same_iou = same * overlap
    other_iou = (~same) * overlap
    rival = strength.unsqueeze(-2)
    stronger = scores.unsqueeze(-2) > scores.unsqueeze(-1)
    maximum = (same_iou * rival).amax(-1)
    return torch.stack(
        [
            maximum,
            (other_iou * rival).amax(-1),
            (same_iou * stronger).amax(-1),
            (other_iou * stronger).amax(-1),
            (same_iou.square() * rival).sum(-1).log1p(),
            (other_iou.square() * rival).sum(-1).log1p(),
            maximum / (maximum + strength + 1e-5),
            (
                (interior / area.unsqueeze(-1).clamp_min(1e-8))
                * rival
                * same
                * (overlap > 0)
            ).amax(-1),
        ],
        -1,
    )


def facts(current, previous, corners, initial, boxes, logits):
    # Four side distributions with ordered peaks, entropy and tail balance.
    prob = corners.unflatten(-1, (4, 33)).softmax(-1)
    peaks = prob.topk(4, dim=-1).values
    entropy = -(prob * prob.clamp_min(1e-9).log()).sum(-1)
    balance = prob[..., 17:].sum(-1) - prob[..., :16].sum(-1)
    scale = boxes[..., 2:].clamp_min(1e-4)
    start = initial[..., 2:].clamp_min(1e-4)
    center = boxes[..., :2]
    delta = ((center - initial[..., :2]) / start).clamp(-1, 1)
    log_ratio = (scale / start).log().clamp(-2, 2)
    margin = torch.minimum(center, 1 - center) / scale - 0.5
    top = logits.topk(4, -1).values
    cosine = F.cosine_similarity(current, previous, dim=-1)
    angular = torch.stack(
        [
            cosine,
            (current - previous).square().mean(-1).sqrt(),
            current.square().mean(-1).sqrt(),
            previous.square().mean(-1).sqrt(),
        ],
        -1,
    )
    x = torch.cat(
        [
            peaks.flatten(-2),
            entropy,
            balance,
            delta,
            log_ratio,
            center,
            scale,
            scale.log() / 4,
            margin.clamp(-0.5, 2),
            top / 4,
            top.sigmoid(),
            (top[..., :1] - top[..., 1:]).clamp(0, 12) / 4,
            angular,
            relations(boxes, logits),
            (start.log() / 4),
            (scale[..., :1] / scale[..., 1:]).log().clamp(-4, 4) / 4,
            prob[..., 16],
        ],
        -1,
    )
    if x.shape[-1] != WIDTH:
        raise ValueError(f"Incorrect query feature width {x.shape}")
    return x


class QueryHead(nn.Module):
    """Two-stream head. Evidence competes across queries and travels across layers."""

    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("Invalid query experiment")
        self.kind = kind
        self.semantic = nn.Linear(256, 80)
        self.semantic.requires_grad_(False)
        if kind != "margins":
            self.motion = nn.Sequential(nn.Linear(512, 48), nn.LayerNorm(48), nn.SiLU())
        self.mix = nn.Sequential(
            nn.Linear(WIDTH + (0 if kind == "margins" else 48), 96),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.confidence = nn.Linear(64, 2)
        nn.init.zeros_(self.confidence.weight)
        nn.init.zeros_(self.confidence.bias)
        if kind == "joint":
            self.displace = nn.Linear(64, 4)
            self.reclassify = nn.Linear(64, 80, bias=False)
            nn.init.zeros_(self.displace.weight)
            nn.init.zeros_(self.displace.bias)
            nn.init.zeros_(self.reclassify.weight)

    def inputs(self, current, previous, corners, initial, boxes):
        logits = self.semantic(current)
        return logits, facts(current, previous, corners, initial, boxes, logits)

    def predict(self, current, previous, boxes, logits, x):
        if self.kind != "margins":
            h = self.motion(torch.cat([current, current - previous], -1))
            x = torch.cat([x, h], -1)
        z = self.mix(x)
        bias, slope = self.confidence(z).chunk(2, -1)
        scores = logits * (1 + 0.65 * slope.tanh()) + bias
        if self.kind == "joint":
            scores = scores + self.reclassify(z)
            d = self.displace(z).tanh() * 0.10
            # Side offsets in units of predicted width and height. Never invert edges.
            lo, hi = d.chunk(2, -1)
            w = boxes[..., 2:]
            boxes = torch.cat(
                (boxes[..., :2] + (lo + hi) * w * 0.5, w * (1 + hi - lo)), -1
            )
        return scores, boxes

    def forward(self, current, previous, corners, initial, boxes):
        logits, x = self.inputs(current, previous, corners, initial, boxes)
        return self.predict(current, previous, boxes, logits, x)


def objective(scores, boxes, target, correct, prior, *, full=False):
    """Learn a soft TP probability on plausible query/class pairs plus weighted box fit."""
    high = prior.amax(-1, keepdim=True)
    mask = (target >= 0) & ((prior >= high - 4.0) | (prior > -4.0))
    if full:
        # Never drop a positive simply because the warm start disfavored it.
        mask = mask | (target > 0)
    loss = F.binary_cross_entropy_with_logits(
        scores, target.clamp_min(0), reduction="none"
    )
    norm = (target.amax(-1) > 0).sum().clamp_min(1)
    primary = (loss * mask).sum() / norm
    # In the pilot the penalty only covered the pairs selected for BCE.
    # The full set regularizes the omitted negatives, retaining crowd masks.
    stabilize = (~mask & (target == 0)) if full else mask
    keep = ((scores - prior).square() * stabilize).sum() / stabilize.sum().clamp_min(1)
    l, r = xyxy(boxes).chunk(2, -1)
    a, b = correct[..., :2], correct[..., 2:4]
    w = correct[..., 4]
    inter = (torch.minimum(r, b) - torch.maximum(l, a)).clamp_min(0).prod(-1)
    union = (r - l).prod(-1) + (b - a).prod(-1) - inter
    iou = inter / union.clamp_min(1e-8)
    reg = ((1 - iou) * w).sum() / w.sum().clamp_min(1)
    return primary + 0.002 * keep + 2 * reg
