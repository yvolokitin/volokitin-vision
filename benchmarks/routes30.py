"""Policy-only Pilot 30 comparisons. No annotation or model access in the selectors."""
from __future__ import annotations

import math
import random

import numpy as np

from volokitin_vision.detectors.rfdetr.classes import COCO
from volokitin_vision.tiling import grid, iou


FIXED = ("uniform", "random", "person", "evidence", "scout", "focus", "reserve")
ROUTES = (*FIXED, "sparse", "dense")
SEED = 300042
CATEGORIES = {c.category_id for c in COCO}
USES_TEXTURE = ("scout", "reserve")


def windows(width, height):
    return grid(width, height, 1024, 192)


def texture(image):
    """Mean of the normalized horizontal and vertical differences in millionths.

    Accumulate integers to allow exact cross-platform replay without GPU data.
    """
    gray = np.asarray(image.convert("L"))
    scores = []
    for left, top, right, bottom in windows(*image.size):
        patch = gray[top:bottom, left:right].astype(np.int16)
        h, w = patch.shape
        dx = int(np.abs(np.diff(patch, axis=1)).sum(dtype=np.int64))
        dy = int(np.abs(np.diff(patch, axis=0)).sum(dtype=np.int64))
        nx, ny = max(1, h * (w-1)), max(1, w * (h-1))
        num, den = (dx * ny + dy * nx) * 1_000_000, 510 * nx * ny
        scores.append((num + den//2) // den)
    return scores


def signals(overview, image, *, measure_texture=True):
    return dict(proposals=[[d.category_id, d.score, *d.xyxy] for d in overview if d.score > .05],
                texture=texture(image) if measure_texture else [0]*len(windows(*image.size)))


def validate(width, height, route_input):
    if not isinstance(route_input, dict) or set(route_input) != {"proposals", "texture"}:
        raise ValueError("Invalid selector inputs")
    values, boxes = route_input["texture"], route_input["proposals"]
    if (not isinstance(values, list) or len(values) != len(windows(width, height))
            or any(type(v) is not int or not 0 <= v <= 1_000_000 for v in values)):
        raise ValueError("Invalid texture measurements")
    if not isinstance(boxes, list) or len(boxes) > 300:
        raise ValueError("Invalid number of overview signals")
    for row in boxes:
        if (not isinstance(row, list) or len(row) != 6 or type(row[0]) is not int or row[0] not in CATEGORIES
                or not all(type(v) in (float, int) and math.isfinite(v) for v in row[1:])
                or not .05 < row[1] <= 1 or not 0 <= row[2] < row[4] <= width
                or not 0 <= row[3] < row[5] <= height):
            raise ValueError("Invalid preview proposal")


def _sparse(regions, boxes):
    # Positive intersection after 8x quantization. A narrow box can disappear.
    masks = [tuple(int(c/8) for c in coords) for _, p, *coords in boxes if p > .25]
    keep = []
    for i, win in enumerate(regions):
        x, y, r, b = (c//8 for c in win)
        if any(max(x, l) < min(r, u) and max(y, t) < min(b, v) for l, t, u, v in masks):
            keep.append(i)
    return keep


def _spread(regions, index, picks):
    if not picks:
        return 0.
    x, y = regions[index][:2]  # All windows have equal extent.
    return min(math.hypot(regions[j][0]-x, regions[j][1]-y) for j in picks)


def _normalize(values):
    top = max(values) or 1
    return [v/top for v in values]


def _pick(regions, k, rank):
    """Only grid ID breaks equal ranks. Batch the result in spatial order."""
    available = list(range(len(regions)))
    picks = []
    while len(picks) < k:
        best = max(available, key=lambda i: rank(i, picks))
        picks.append(best)
        available.remove(best)
    return sorted(picks)


def _scout(method, regions, k, hints, textures, area):
    # Controlled adaptations of the evidence, exploration and diversity
    # terms in ScaleScout. See protocol30.md for differences in geometry.
    evidence = []
    for l, t, r, b in regions:
        evidence.append(sum((1-p)*max(0., 1-math.sqrt(a/area)/.15)
                            for c, p, x, y, a in hints if l <= x < r and t <= y < b
                            and (method != "person" or c == 1)))
    values = _normalize(evidence)

    def rank(i, picks):
        utility = values[i]
        if method == "scout":
            utility = (textures[i] if len(picks) < math.ceil(k/4)
                       else .7*values[i] + .3*textures[i])
        return utility - .35 * max((iou(regions[j], regions[i]) for j in picks), default=0.)

    return _pick(regions, k, rank)


def _focus(regions, k, hints, textures, width, height, reserve):
    """Favor unresolved evidence while giving partial credit near internal cuts."""
    support = [[] for _ in regions]
    mass = []
    for j, (c, p, x, y, area) in enumerate(hints):
        mass.append((3 if c == 1 else 1)*p*(1-p)/(1+math.sqrt(area)/32))
        for i, (l, t, r, b) in enumerate(regions):
            if l <= x < r and t <= y < b:
                margin = min(x-l if l else 96, y-t if t else 96, r-x if r < width else 96,
                             b-y if b < height else 96, 96)
                support[i].append((j, .25 + .75 * margin / 96))
    seen = [0.] * len(hints)
    picks = []
    for step in range(k):
        def rank(i):
            distance = _spread(regions, i, picks)
            if step >= k - reserve:
                return distance*(1+textures[i]), distance
            gain = sum(mass[j] * max(0., visibility-seen[j]) for j, visibility in support[i])
            return gain, distance

        best = max((i for i in range(len(regions)) if i not in picks), key=rank)
        picks.append(best)
        for j, visibility in support[best]:
            seen[j] = max(seen[j], visibility)
    return sorted(picks)


def choose(method, width, height, image_id, route_input):
    """Select source-grid indices using no label information. The ID seeds random only."""
    validate(width, height, route_input)
    regions = windows(width, height)
    n = len(regions)
    k = math.ceil(n/4)
    if method == "dense":
        return list(range(n))
    if method == "sparse":
        return _sparse(regions, route_input["proposals"])
    if method == "uniform":
        return _pick(regions, k, lambda i, picks: _spread(regions, i, picks))
    if method == "random":
        return sorted(random.Random(SEED + image_id).sample(range(n), k))
    hints = [(c, p, (l+r)/2, (t+b)/2, (r-l)*(b-t)) for c, p, l, t, r, b in route_input["proposals"]]
    textures = _normalize(route_input["texture"])
    if method in ("person", "evidence", "scout"):
        return _scout(method, regions, k, hints, textures, width*height)
    if method in ("focus", "reserve"):
        return _focus(regions, k, hints, textures, width, height, math.ceil(k/4) if method == "reserve" else 0)
    raise ValueError(f"Unknown selector {method}")
