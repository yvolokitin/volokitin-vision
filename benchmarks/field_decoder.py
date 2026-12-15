"""A VV Field query decoder with sparse multiscale reads and object interaction.

The input scores, labels and locations come from the same VV Field feature pass.
The decoder attends to the original image features at five sites per scale,
then exchanges information between competing and supporting hypotheses.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .field_decoder_data import CHANNELS, POINTS, SIZE, WIDTH

KINDS = ("metadata", "local", "context")
MODES = ("scores", "joint")
DIM = 64
HEADS = 4
PER_HEAD = DIM // HEADS


class LocalRead(nn.Module):
    """Four heads choose among the centre and sides on each pyramid level."""

    def __init__(self):
        super().__init__()
        self.encode = nn.ModuleList(nn.Linear(width, 32) for width in CHANNELS)
        self.position = nn.Parameter(torch.randn(POINTS * len(CHANNELS), 32) * 0.05)
        self.keys_values = nn.Linear(32, 2 * DIM)
        self.query = nn.Linear(DIM, DIM)
        self.out = nn.Sequential(nn.Linear(DIM, DIM), nn.Dropout(0.15))

    def forward(self, queries, maps):
        n, q, _ = queries.shape
        levels = maps.split([POINTS * w for w in CHANNELS], -1)
        tokens = torch.cat(
            [
                proj(x.reshape(n, q, POINTS, w))
                for w, x, proj in zip(CHANNELS, levels, self.encode, strict=True)
            ],
            2,
        )
        kv = self.keys_values(F.silu(tokens + self.position)).reshape(
            n, q, -1, 2, HEADS, PER_HEAD
        )
        keys, values = kv.unbind(3)
        query = self.query(queries).reshape(n, q, 1, HEADS, PER_HEAD)
        score = (keys * query).sum(-1) * (PER_HEAD**-0.5)
        update = (score.softmax(2).unsqueeze(-1) * values).sum(2)
        return self.out(update.reshape(n, q, DIM))


class Interaction(nn.Module):
    """Cross-query attention with continuous spatial and same-class biases."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.bias = nn.Parameter(
            torch.tensor(
                [[2.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 1.0]]
            )
        )
        self.output = nn.Sequential(nn.Linear(DIM, DIM), nn.Dropout(0.1))

    def forward(self, h, geometry, labels, valid):
        n, q, _ = h.shape
        keys, queries, values = (
            self.qkv(h)
            .reshape(n, q, 3, HEADS, PER_HEAD)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        start, end = geometry.chunk(2, -1)
        wh = (end - start).clamp_min(0.01)
        size = wh.prod(-1)
        overlap = (
            (
                torch.minimum(end.unsqueeze(2), end.unsqueeze(1))
                - torch.maximum(start.unsqueeze(2), start.unsqueeze(1))
            )
            .clamp_min(0)
            .prod(-1)
        )
        iou = overlap / (size[:, :, None] + size[:, None, :] - overlap).clamp_min(
            1.0e-6
        )
        same = labels[:, :, None] == labels[:, None, :]
        similarity = torch.minimum(size[:, :, None], size[:, None, :]) / torch.maximum(
            size[:, :, None], size[:, None, :]
        )
        facts = torch.stack((iou, same.float(), similarity), -1)
        bias = F.linear(facts, self.bias).permute(0, 3, 1, 2)
        similarity = queries @ keys.transpose(-1, -2) * (PER_HEAD**-0.5) + bias
        mask = valid[:, None, None, :]
        weights = similarity.masked_fill(~mask, -1.0e4).softmax(-1) * mask
        update = (weights @ values).transpose(1, 2).reshape(n, q, DIM)
        return self.output(update)


class Decoder(nn.Module):
    """Class-aware score and bounded geometry residuals for one batch of images."""

    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("Invalid decoder variant")
        self.kind = kind
        self.classes = nn.Embedding(80, 16)
        nn.init.normal_(self.classes.weight, std=0.10)
        self.encode = nn.Sequential(
            nn.Linear(WIDTH + 16, DIM), nn.SiLU(), nn.Linear(DIM, DIM)
        )
        if kind != "metadata":
            self.read = LocalRead()
            self.normalize = nn.LayerNorm(DIM)
        if kind == "context":
            self.message = Interaction()
            self.normalize_context = nn.LayerNorm(DIM)
        self.prediction = nn.Sequential(
            nn.Linear(DIM + WIDTH, DIM),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(DIM, 32),
            nn.SiLU(),
            nn.Linear(32, 5),
        )
        nn.init.zeros_(self.prediction[-1].weight)
        nn.init.zeros_(self.prediction[-1].bias)

    def forward(self, rows, maps=None):
        if rows.ndim != 3 or rows.shape[-1] != WIDTH + 6:
            raise ValueError("Expected B x queries x 42")
        ids = rows[..., 4].long()
        valid = rows[..., 5] > 0
        stats = rows[..., 6:]
        h = self.encode(torch.cat((stats, self.classes(ids)), -1))
        if self.kind != "metadata":
            if maps is None or maps.shape != (*rows.shape[:2], SIZE):
                raise ValueError("Expected field samples for each query")
            h = self.normalize(h + self.read(h, maps.float()))
        if self.kind == "context":
            h = self.normalize_context(h + self.message(h, rows[..., :4], ids, valid))
        change = self.prediction(torch.cat([h, stats], -1))
        score = torch.logit(rows[..., 5], eps=1.0e-7) + change[..., 0]
        return score.masked_fill(~valid, -1.0e4), 0.15 * change[..., 1:].tanh()


def objective(predictions, target):
    logits, delta = predictions
    mask = target[..., 0] >= 0
    y = target[..., 0].clamp_min(0)
    weight = target[..., 1]
    classification = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    loss = (classification * mask).sum() / mask.sum().clamp_min(1)
    edges = F.smooth_l1_loss(delta, target[..., 2:], reduction="none", beta=0.025)
    align = (edges.mean(-1) * weight).sum() / weight.sum().clamp_min(1)
    return loss + 0.35 * align


def results(rows, predictions, sizes, mode):
    """Decode in source pixels on CPU, preserving valid boxes at image edges."""
    if mode not in MODES or len(rows) != len(sizes):
        raise ValueError("Wrong scoring mode or image count")
    z, delta = (a.detach().cpu() for a in predictions)
    if not torch.isfinite(z).all() or not torch.isfinite(delta).all():
        raise ValueError("Nonfinite decoder output")
    d = rows[..., :6].cpu().clone()
    valid = d[..., 5] > 0
    d[..., 5] = z.sigmoid()
    if mode == "joint":
        wh = d[..., 2:4] - d[..., :2]
        bounds = d.new_tensor(sizes).repeat(1, 2)[:, None, :]
        refined = (d[..., :4] + delta * wh.repeat(1, 1, 2)).clamp_min(0)
        refined = torch.minimum(bounds, refined)
        good = (refined[..., 2:] > refined[..., :2]).all(-1)
        d[..., :4] = torch.where(good[..., None], refined, d[..., :4])
    output = []
    for frame, keep in zip(d, valid, strict=True):
        frame = frame[keep & (frame[:, 5] > 0)]
        idx = frame[:, 5].argsort(descending=True, stable=True)[:100]
        output.append(frame[idx].numpy())
    return output


def count(decoder):
    return sum(p.numel() for p in decoder.parameters())
