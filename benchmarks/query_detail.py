"""Sparse stride-four proposals for VV Query, independent of the 300 decoder slots.

Use extract(core, rgb) once, reuse output for the original QueryHead and feed
the four phase features to DetailHead. The encoder class scores choose spatial
sites only. They are never added to the new classifier. Training accepts
normalized small-box targets and optional crowd exclusions. No COCO split,
pretrained weights, external code or device are selected here.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


class Sites(NamedTuple):
    detail: torch.Tensor  # [batch, sites, 4, 64], in TL, TR, BL, BR order
    context: torch.Tensor  # [batch, sites, 256]
    centers: torch.Tensor  # [batch, sites, 4, 2] normalized x, y
    unit: torch.Tensor  # [2] normalized size of a single stride-four cell


class Predictions(NamedTuple):
    logits: torch.Tensor
    quality: torch.Tensor
    boxes: torch.Tensor  # normalized cxcywh


def select(detail, context, encoder_logits, count=512):
    """Select the top scoring stride-8 sites and all four of their finer cells."""
    if context.ndim != 4 or context.shape[1] != 256:
        raise ValueError("Expected 256-channel context")
    b, _, h, w = context.shape
    if (
        detail.shape != (b, 64, 2 * h, 2 * w)
        or encoder_logits.ndim != 3
        or encoder_logits.shape[0] != b
        or encoder_logits.shape[1] < h * w
        or encoder_logits.shape[-1] != 80
        or type(count) is not int
        or count < 1
    ):
        raise ValueError("Invalid feature pyramid, logits or site count")
    score = encoder_logits[:, : h * w].amax(-1)
    ids = score.topk(min(count, h * w), dim=-1).indices
    y, x = ids // w, ids % w
    phase = torch.arange(4, device=ids.device)
    row = 2 * y[..., None] + phase // 2
    col = 2 * x[..., None] + phase % 2

    def gather(features, indices):
        flat = features.flatten(2).transpose(1, 2)
        return flat.gather(1, indices[..., None].expand(-1, -1, flat.shape[-1]))

    fine = gather(detail, (row * (2 * w) + col).flatten(1)).reshape(
        b, ids.shape[1], 4, 64
    )
    unit = context.new_tensor([1 / (2 * w), 1 / (2 * h)])
    centers = (torch.stack((col, row), -1).to(unit.dtype) + 0.5) * unit
    return Sites(fine, gather(context, ids), centers, unit)


def extract(core, rgb, count=512):
    """One local D-FINE-S forward. Use a dedicated model, never a shared threaded hook."""
    captured = []
    layer = core.backbone.model.encoder.stages[0]
    handle = layer.register_forward_hook(lambda _layer, _args, z: captured.append(z))
    try:
        out = core(rgb)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Expected one stride-four stage")
    return out, select(
        captured[0], out.encoder_last_hidden_state[0], out.enc_outputs_class, count
    )


class DetailHead(nn.Module):
    """Condition local phase contrast on the semantic vector of the coarse site."""

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 96))
        self.detail = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 48))
        self.fuse = nn.Sequential(nn.SiLU(), nn.Linear(48, 48), nn.SiLU())
        self.out = nn.Linear(48, 85)
        with torch.no_grad():
            self.out.bias[:80].fill_(-4.6)
            self.out.bias[80].fill_(-2.0)
            self.out.weight[81:].zero_()
            self.out.bias[81:].zero_()

    def forward(self, sites):
        local, ctx, centers, unit = sites
        scale, bias = self.context(ctx).unsqueeze(-2).chunk(2, -1)
        contrast = local - local.mean(-2, keepdim=True)
        z = self.detail(torch.cat((local, contrast), -1))
        z = self.fuse(z * (1 + scale.tanh()) + bias)
        raw = self.out(z).flatten(1, 2)
        delta = raw[..., 81:]
        # Ten input pixels on either side reach adjacent stride-eight sites.
        c = centers.flatten(1, 2) + 2.5 * delta[..., :2].tanh() * unit
        size = 4 * unit * delta[..., 2:].clamp(-3, 2).exp()
        return Predictions(raw[..., :80], raw[..., 80], torch.cat((c, size), -1))


def corners(boxes):
    c, wh = boxes.chunk(2, -1)
    return torch.cat((c - wh * 0.5, c + wh * 0.5), -1).clamp(0, 1)


def overlap(a, b):
    """Broadcast IoU and GIoU on xyxy tensors, including empty boxes."""
    l, r = a.chunk(2, -1)
    s, t = b.chunk(2, -1)
    intersection = (torch.minimum(r, t) - torch.maximum(l, s)).clamp_min(0).prod(-1)
    union = (
        (r - l).clamp_min(0).prod(-1) + (t - s).clamp_min(0).prod(-1) - intersection
    ).clamp_min(1e-8)
    outer = (
        (torch.maximum(r, t) - torch.minimum(l, s))
        .clamp_min(0)
        .prod(-1)
        .clamp_min(1e-8)
    )
    iou = intersection / union
    return iou, iou - (outer - union) / outer


@torch.no_grad()
def assign(sites, truth, labels, ignored=None):
    """Assign the closest free phase to each small GT, without an initial IoU gate.

    Inputs are lists of normalized xyxy tensors, and zero-based class indices.
    Pass all crowd regions as ignored boxes. Mark a cell's negatives invalid
    when its center is in such a region. A true instance always wins.
    """
    centers = sites.centers.flatten(1, 2)
    b, n, _ = centers.shape
    classes = torch.full((b, n), -1, dtype=torch.long, device=centers.device)
    target = centers.new_zeros(b, n, 4)
    if ignored is None:
        ignored = [centers.new_empty(0, 4) for _ in range(b)]
    for i, (p, gt, cls, exclude) in enumerate(
        zip(centers, truth, labels, ignored, strict=True)
    ):
        if (
            gt.shape != (len(gt), 4)
            or cls.shape != (len(gt),)
            or cls.dtype != torch.long
            or exclude.shape != (len(exclude), 4)
            or not gt.isfinite().all()
            or not exclude.isfinite().all()
            or (gt < 0).any()
            or (gt > 1).any()
            or (gt[:, 2:] <= gt[:, :2]).any()
            or (cls < 0).any()
            or (cls >= 80).any()
        ):
            raise ValueError("Invalid small-object targets")
        if len(exclude):
            inside = (p[:, None] >= exclude[:, :2]) & (p[:, None] < exclude[:, 2:])
            classes[i, inside.all(-1).any(-1)] = -2
        if not len(gt):
            continue
        mid = (gt[:, :2] + gt[:, 2:]) * 0.5
        diff = (mid[:, None] - p) / sites.unit
        dist = diff.square().sum(-1).masked_fill(diff.abs().amax(-1) >= 2.5, torch.inf)
        # One small CPU matching problem per frame. Sort only reachable pairs.
        dist = dist.cpu()
        row, col = torch.where(dist.isfinite())
        order = dist[row, col].argsort(stable=True)
        used, occupied = set(), set()
        pairs = []
        for j, k in zip(row[order].tolist(), col[order].tolist(), strict=True):
            if j not in used and k not in occupied:
                used.add(j)
                occupied.add(k)
                pairs.append((j, k))
        if pairs:
            j, k = zip(*pairs, strict=True)
            classes[i, list(k)] = cls[list(j)]
            target[i, list(k)] = gt[list(j)]
    return classes, target


def loss(out, classes, target):
    """Class focal loss, box GIoU, relative displacement and detached IoU quality."""
    pos = classes >= 0
    valid = classes != -2
    binary = torch.zeros_like(out.logits).scatter_(
        -1, classes.clamp_min(0)[..., None], pos[..., None].to(out.logits.dtype)
    )
    ce = F.binary_cross_entropy_with_logits(out.logits, binary, reduction="none")
    focal = ce * (out.logits.sigmoid() - binary).square()
    cls = (focal.sum(-1) * valid).sum()
    boxes = corners(out.boxes)
    iou, giou = overlap(boxes, target)
    wh = (target[..., 2:] - target[..., :2]).clamp_min(1e-4)
    relative = ((boxes - target) / torch.cat((wh, wh), -1)).abs().mean(-1)
    quality = F.binary_cross_entropy_with_logits(
        out.quality, iou.detach(), reduction="none"
    )
    reg = ((2 * (1 - giou) + relative + 0.5 * quality) * pos).sum()
    return (cls + reg) / pos.sum().clamp_min(1)


@torch.no_grad()
def combine(logits, boxes, out, *, limit=64, threshold=0.08, duplicate=0.5):
    """Add novel candidates. Retain all original boxes and logits byte for byte.

    Keep the strongest class per new box. Suppress duplicate same-class boxes
    against confident original queries and stronger new candidates only.
    Masked additions use zero extents so query_source.detections drops them.
    """
    if not (
        0 < threshold < 1 and 0 < duplicate < 1 and type(limit) is int and limit > 0
    ):
        raise ValueError("Invalid detail selection")
    conf, labels = out.logits.max(-1)
    score = conf.sigmoid() * out.quality.sigmoid()
    score, ids = score.topk(min(score.shape[1], limit), dim=-1)
    label = labels.gather(1, ids)
    extra = out.boxes.gather(1, ids[..., None].expand(-1, -1, 4))
    rect = corners(extra)
    base = corners(boxes)
    shared = (
        logits.sigmoid()
        .gather(2, label[:, None, :].expand(-1, boxes.shape[1], -1))
        .transpose(1, 2)
    )
    match = overlap(rect[:, :, None], base[:, None])[0]
    keep = (score >= threshold) & ((rect[..., 2:] > rect[..., :2]).all(-1))
    keep &= ~((match >= duplicate) & (shared >= threshold)).any(-1)
    same = label[:, :, None] == label[:, None, :]
    both = overlap(rect[:, :, None], rect[:, None])[0]
    # Fast parallel suppression. Only eligible, higher ranked extras veto.
    earlier = torch.arange(ids.shape[1], device=ids.device)
    veto = (
        (both >= duplicate)
        & same
        & keep[:, None, :]
        & (earlier[:, None] > earlier[None, :])
    )
    keep &= ~veto.any(-1)
    prior = logits.new_full((*score.shape, 80), -1e4)
    prior.scatter_(-1, label[..., None], score.clamp(1e-6, 1 - 1e-6).logit()[..., None])
    return torch.cat((logits, prior), 1), torch.cat(
        (boxes, extra.masked_fill(~keep[..., None], 0)), 1
    )
