"""E60 inference adapted from VV Field 04, 09 and 10 by Yura Volokitin."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from ..v04.learn import flat, project
from ..v04.model import K, S

if TYPE_CHECKING:
    from .model import FieldNet

PRE_NMS = 800
MAX_BOXES_PER_VIEW = 100
VIEW_IOU = 0.55
Size = tuple[int, int]


def _dense(
    net: FieldNet, pixels: Tensor, sizes: Sequence[Size]
) -> tuple[Tensor, np.ndarray, np.ndarray]:
    """Keep the original cell distributions and class scores for the top proposals."""
    maps = net.features(pixels)
    outputs = [head(x) for head, x in zip(net.heads, maps, strict=True)]
    raw, box = flat(outputs)
    batch, _, classes = raw.shape
    centers, strides = [], []
    for step, (scores, _) in zip(S, outputs, strict=True):
        height, width = scores.shape[2:]
        index = torch.arange(height * width, device=raw.device)
        centers.append(torch.stack([index % width, index // width], 1).float().add(0.5) * step)
        strides.append(index.new_full((height * width,), step, dtype=torch.float32))
    centers, strides = torch.cat(centers), torch.cat(strides)
    bounds = centers.new_tensor(sizes)
    valid = (centers[None] < bounds[:, None, :]).all(-1)
    scores, indices = raw.masked_fill(~valid[:, :, None], -100.0).flatten(1).topk(PRE_NMS)
    cell = indices // classes
    geo = box.gather(1, cell[..., None].expand(-1, -1, 4 * K)).reshape(batch, -1, 4, K)
    stride = strides[cell][..., None]
    distance = project(geo) * stride
    xy = centers[cell]
    corners = torch.cat([xy - distance[:, :, :2], xy + distance[:, :, 2:]], -1).clamp_min(0)
    corners = torch.minimum(corners, bounds.repeat(1, 2)[:, None])
    good = (corners[:, :, 2:] > corners[:, :, :2]).all(-1)
    scores = scores.masked_fill(~good, -float("inf"))
    top = torch.cat([corners, (indices % classes).unsqueeze(-1), scores.sigmoid().unsqueeze(-1)], -1)
    probs = raw.gather(1, cell[..., None].expand(-1, -1, classes)).sigmoid()
    competing = probs.topk(4, dim=-1).values
    info = torch.cat(
        (geo.float().softmax(-1).flatten(2), xy, stride, competing, probs.sum(-1, keepdim=True)), 2
    )
    return maps[0], top.cpu().numpy(), info.cpu().numpy()


def _refine(proposals: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Vote on each NMS winner using same-class proposals in their original order."""
    raw = proposals.astype(np.float64, copy=False)
    output = raw[keep]
    x, y, right, bottom, category, score = raw.T
    cx, cy = ((output[:, :2] + output[:, 2:4]) * 0.5).T
    # IoU >= 0.55 implies that the winner's center is inside the proposal.
    winner, candidate = np.nonzero(
        (output[:, 4, None] == category)
        & (cx[:, None] > x)
        & (cx[:, None] < right)
        & (cy[:, None] > y)
        & (cy[:, None] < bottom)
    )
    i, j = keep[winner], candidate
    width = np.minimum(right[i], right[j]) - np.maximum(x[i], x[j])
    height = np.minimum(bottom[i], bottom[j]) - np.maximum(y[i], y[j])
    inter = width * height
    area = (right - x) * (bottom - y)
    iou = inter / (area[i] + area[j] - inter)
    peak = np.zeros(len(raw))
    np.maximum.at(peak, j, iou)
    # Break ties by the NMS order so that each proposal contributes only once.
    choose = (iou >= VIEW_IOU) & (iou == peak[j])
    owner = np.full(len(raw), len(keep), dtype=np.intp)
    np.minimum.at(owner, j[choose], winner[choose])
    used = np.flatnonzero(owner < len(keep))
    group = owner[used]
    weights = score[used] ** 3 * np.exp(-((1 - peak[used]) ** 2) / 0.125)
    total = np.bincount(group, weights=weights, minlength=len(keep))
    shifts = raw[used, :4] - output[group, :4]
    delta = np.zeros_like(output[:, :4])
    np.add.at(delta, group, (weights / total[group])[:, None] * shifts)
    output[:, :4] += delta
    return output


def _pair_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """COCO rectangle IoU for positive-area xywh boxes, as used in VV Field M68."""
    x, y, w, h = a.T[:, :, None]
    u, v, p, q = b.T
    width = np.maximum(0, np.minimum(x + w, u + p) - np.maximum(x, u))
    height = np.maximum(0, np.minimum(y + h, v + q) - np.maximum(y, v))
    inter = width * height
    return inter / (w * h + p * q - inter)


def _features(
    proposals: np.ndarray, keep: np.ndarray, size: Size
) -> tuple[np.ndarray, np.ndarray]:
    """Summarize supporting proposals and competing classes around each winner."""
    voted = _refine(proposals, keep)
    corners = proposals[:, :4].astype(np.float64)
    boxes = corners.copy()
    boxes[:, 2:] -= boxes[:, :2]
    wh = boxes[keep, 2:].clip(0.01)
    scores = proposals[:, 5].astype(np.float64)
    best = scores[keep]
    classes = proposals[:, 4]
    overlap = _pair_iou(boxes[keep], boxes)
    same_class = classes[keep, None] == classes[None, :]
    same = overlap * same_class
    owners = same.argmax(0)
    peak = same[owners, np.arange(len(scores))]
    used = np.flatnonzero(peak >= VIEW_IOU)
    group = owners[used]
    winners = np.arange(len(keep))
    if not np.array_equal(owners[keep], winners):
        raise ValueError("Inconsistent VV Field box ownership after NMS")
    overlap[winners, keep] = 0
    same[winners, keep] = 0

    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(group, weights=values, minlength=len(keep))

    def pooled(values: np.ndarray) -> np.ndarray:
        return np.column_stack([total(column) for column in values.T])

    def largest(values: np.ndarray) -> np.ndarray:
        result = np.zeros(len(keep))
        np.maximum.at(result, group, values)
        return result

    delta = (corners[used] - voted[group, :4]) / np.tile(wh[group], 2)
    relative = scores[used] / best[group]
    affinity = peak[used]
    weight = relative**3 * np.exp(-((1 - affinity) ** 2) / 0.125)
    support = total(weight)
    weight /= support[group]
    scaled = (voted[:, :4] - corners[keep]) / np.tile(wh, 2)
    spread = np.sqrt(pooled(delta**2 * weight[:, None]))
    center_delta = (delta[:, :2] + delta[:, 2:]) * 0.5
    scale_delta = delta[:, 2:] - delta[:, :2]
    center_spread = np.sqrt(pooled(center_delta**2 * weight[:, None]))
    scale_spread = np.sqrt(pooled(scale_delta**2 * weight[:, None]))
    border = np.minimum(voted[:, :2], np.array(size, dtype=float) - voted[:, 2:4]) / wh
    raw = best.clip(1e-10, 1 - 1e-7)
    other = overlap * ~same_class
    competing = (other * scores).max(1)
    # The checkpoint fixes the order of these 38 columns.
    basic = np.column_stack(
        [
            np.log(raw / (1 - raw)),
            best,
            np.log(wh),
            np.log(wh[:, 0] / wh[:, 1]),
            np.log(wh.prod(1)),
            np.minimum(1.0, border),
            border < 0.01,
            np.abs(scaled),
            spread,
            center_spread,
            scale_spread,
            np.log1p(total(np.ones_like(weight))),
            support,
            np.log1p(total(relative)),
            total(weight * affinity),
            total(weight * relative),
            largest(relative * (used != keep[group])),
            largest(affinity * (used != keep[group])),
            total(weight**2),
            total(weight * np.log(weight.clip(1e-30))),
            (same * scores).max(1),
            same.max(1),
            competing,
            other.max(1),
            np.minimum(3.0, competing / best),
            np.log1p((same > 0.25).sum(1)),
            np.log1p((same > 0.7).sum(1)),
        ]
    )
    return voted, basic.astype(np.float32)


def _sample_edges(tap: Tensor, voted: np.ndarray) -> np.ndarray:
    """Sample five parallel lines per edge and average five points along each line."""
    batch, channels, height, width = tap.shape
    boxes = torch.as_tensor(voted[:, :, :4], dtype=torch.float32, device=tap.device)
    lo, hi = boxes[:, :, :2], boxes[:, :, 2:]
    wh = (hi - lo).clamp_min(1.0)
    step = (1.65 + 0.022 * wh).clamp_max(12.0).repeat(1, 1, 2)
    normal = lo.new_tensor([[-1, 0], [0, -1], [1, 0], [0, 1]])
    offset = lo.new_tensor([-2, -1, 0, 1, 2])
    frac = lo.new_tensor([0.10, 0.30, 0.50, 0.70, 0.90])
    x, y = (lo[:, :, None] + wh[:, :, None] * frac[:, None]).unbind(-1)
    left, top, right, bottom = boxes.unbind(-1)
    anchor = torch.stack(
        [
            torch.stack((left[:, :, None].expand_as(y), y), -1),
            torch.stack((x, top[:, :, None].expand_as(x)), -1),
            torch.stack((right[:, :, None].expand_as(y), y), -1),
            torch.stack((x, bottom[:, :, None].expand_as(x)), -1),
        ],
        2,
    )
    grid = anchor[:, :, :, None] + (
        normal[:, None, None, :] * offset[:, None, None] * step[..., None, None, None]
    )
    grid = grid * grid.new_tensor([2 / (width * S[0]), 2 / (height * S[0])]) - 1
    sampled = F.grid_sample(
        tap, grid.reshape(batch, -1, 5, 2), mode="bilinear", padding_mode="zeros", align_corners=False
    )
    traces = sampled.mean(-1).transpose(1, 2).reshape(batch, MAX_BOXES_PER_VIEW, 4, 5 * channels)
    return traces.cpu().numpy()


def gather(
    net: FieldNet, pixels: Tensor, sizes: Sequence[Size]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Apply class-wise CPU NMS and pack up to 100 winners per image."""
    tap, top, info = _dense(net, pixels, sizes)
    shape = (len(top), MAX_BOXES_PER_VIEW)
    voted = np.zeros((*shape, 6), np.float64)
    basic = np.zeros((*shape, 38), np.float32)
    first = np.zeros((*shape, info.shape[-1]), np.float32)
    for i, (proposals, size) in enumerate(zip(top, sizes, strict=True)):
        valid = proposals[:, 5] > 0
        raw = torch.from_numpy(proposals[valid])
        keep = batched_nms(raw[:, :4], raw[:, 5], raw[:, 4], VIEW_IOU)[:MAX_BOXES_PER_VIEW].numpy()
        count = len(keep)
        if count:
            voted[i, :count], basic[i, :count] = _features(raw.numpy(), keep, size)
            first[i, :count] = info[i, valid][keep]
    # The edge predictor was fitted on traces rounded to half precision.
    traces = _sample_edges(tap, voted).astype(np.float16)
    if not all(np.isfinite(a).all() for a in (top, basic, first, traces)):
        raise ValueError("Nonfinite VV Field prediction")
    return top, dict(voted=voted, basic=basic, info=first, traces=traces, sizes=np.array(sizes, np.int32))


def describe(
    voted: Tensor, basic: Tensor, info: Tensor, traces: Tensor, sizes: Tensor
) -> tuple[Tensor, Tensor]:
    """Build per-edge and per-box features for the nonempty winners."""
    corners = voted[:, :4].float()
    wh = (corners[:, 2:] - corners[:, :2]).clamp_min(0.01)
    unit = wh.repeat(1, 2)
    depth = info[:, : 4 * K].reshape(-1, 4, K)
    xy, stride, best, total = info[:, 4 * K :].split((2, 1, 4, 1), dim=1)
    # Positive distances point outwards in left, top, right, bottom order.
    sign = unit.new_tensor([-1, -1, 1, 1])
    horizontal = unit.new_tensor([1, 0, 1, 0])
    bins = torch.arange(K, device=depth.device, dtype=torch.float32) - 1
    dist = (depth * bins).sum(-1)
    raw = xy.repeat(1, 2) + dist * stride * sign
    border = torch.cat([corners[:, :2], sizes - corners[:, 2:]], 1) / unit
    change = sign * (raw - corners) / unit
    entropy = -(depth * depth.clamp_min(1e-10).log()).sum(-1)
    variance = (depth * (bins - dist[..., None]).square()).sum(-1)
    spread = (variance.clamp_min(1e-6).sqrt() * stride / unit).clamp_max(2.0)
    floor = (dist + 1).floor().long().clamp(0, K - 2)
    p0 = depth.gather(2, floor[..., None]).squeeze(-1)
    p1 = depth.gather(2, floor[..., None] + 1).squeeze(-1)
    leak = (1 - p0 - p1).clamp_min(0.0)
    relative = torch.stack([entropy, spread, leak, depth.amax(-1)], 2)
    spatial = torch.stack(
        [
            unit.log(),
            unit[:, [1, 0, 3, 2]].log(),
            border.clamp(0, 1),
            change.clamp(-0.5, 0.5),
            dist,
            dist.frac(),
            p0,
            p1,
            basic[:, 14:18],  # Coordinate spread
            stride.log().expand_as(unit),
            basic[:, :1].expand_as(unit),  # Score logit
            sign.expand_as(unit),
            horizontal.expand_as(unit),
            basic[:, 22:23].expand_as(unit),  # Log proposal count
        ],
        2,
    )
    edges = torch.cat((traces.float(), spatial, relative, depth), 2)
    original = basic[:, 1:2].clamp_min(1e-8)
    alternatives = torch.cat(
        (
            best,
            (best[:, :1] - original).abs(),
            total,
            (best[:, 1:2] / original).clamp_max(3.0),
            stride.log(),
        ),
        1,
    )
    confidence = torch.cat(
        [
            basic,
            alternatives,
            relative.mean(1),
            relative.amax(1),
            relative.amin(1),
            change.abs().clamp_max(1.0).mean(1, keepdim=True),
        ],
        1,
    )
    return edges, confidence


class _Predictor(nn.Module):
    """The input normalization statistics are part of the checkpoint."""

    def __init__(self, width: int, hidden: int, outputs: int, dropout: float):
        super().__init__()
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))
        self.net = nn.Sequential(
            nn.Linear(width, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, outputs),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(((x - self.mean) / self.scale).clamp(-7, 7))


class Strip(_Predictor):
    """Predict an offset and eight uncertainty logits for each box edge."""

    def __init__(self, width: int):
        super().__init__(width, 128, 9, 0.15)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logits = super().forward(x)
        delta = 0.12 * logits[..., 0].tanh() * x.new_tensor([-1, -1, 1, 1])
        return delta, logits[..., 1:]


class Match(_Predictor):
    """Combine the predicted match probability with the original score in logit space."""

    def __init__(self, width: int):
        super().__init__(width, 96, 10, 0.05)

    def scores(self, x: Tensor) -> Tensor:
        prob = self(x).sigmoid().mean(1)
        return (0.5 * (prob.logit(eps=1e-7) + x[:, 0])).sigmoid()


def adjust(
    voted: Tensor, offset: Tensor, uncertainty: Tensor, sizes: Tensor, conf: Tensor
) -> tuple[Tensor, Tensor]:
    """Clip the adjusted boxes and complete the inputs to Match."""
    lo, hi = voted[:, :2], voted[:, 2:4]
    delta = 0.8 * offset
    changes = delta.double() * (hi - lo).repeat(1, 2)
    coords = torch.minimum((voted[:, :4] + changes).clamp_min(0.0), sizes.repeat(1, 2).double())
    prob = uncertainty.sigmoid()
    augmented = torch.cat(
        (
            conf,
            delta.abs().amax(1, keepdim=True),
            delta.abs().mean(1, keepdim=True),
            prob.mean(1),
            prob.amin(1),
        ),
        1,
    )
    return coords, augmented


def rows(
    ids: Sequence[int], cats: Sequence[int], boxes: Tensor, scores: Tensor, ratio: Tensor
) -> list[dict]:
    """Compute COCO widths and heights before rescaling to original image pixels."""
    xywh = torch.cat([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], 1) * ratio.repeat(1, 2)
    if not ((xywh[:, 2:] > 0).all() and torch.isfinite(xywh).all() and torch.isfinite(scores).all()):
        raise ValueError("Invalid VV Field box or score")
    return [
        dict(image_id=key, category_id=category, bbox=box, score=score)
        for key, category, box, score in zip(ids, cats, xywh.tolist(), scores.tolist(), strict=True)
    ]
