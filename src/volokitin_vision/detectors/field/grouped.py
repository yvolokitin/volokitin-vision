"""Opt-in grouped single-view CPU inference for VV Field R50."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .. import Prediction
from . import decode
from .multi import STEPS, Multi


def folded(model):
    """Make an isolated inference-only copy, handling both bottlenecks and sequential heads."""
    if (
        not isinstance(model, Multi)
        or model.training
        or next(model.parameters()).device.type != "cpu"
    ):
        raise ValueError("Expected an evaluation-mode VV Field R50 on CPU")
    out = copy.deepcopy(model)
    for module in list(out.modules()):
        if isinstance(module, nn.Sequential):
            pairs = [(str(i), str(i + 1)) for i in range(len(module) - 1)]
        else:
            pairs = [(f"conv{i}", f"bn{i}") for i in (1, 2, 3)]
        for a, b in pairs:
            layer, norm = getattr(module, a, None), getattr(module, b, None)
            if isinstance(layer, nn.Conv2d) and isinstance(norm, nn.BatchNorm2d):
                setattr(module, a, fuse_conv_bn_eval(layer, norm))
                setattr(module, b, nn.Identity())
    if any(isinstance(block, nn.BatchNorm2d) for block in out.modules()):
        raise RuntimeError("Unexpected unmatched BatchNorm layer")
    return out.requires_grad_(False).eval()


CORE = 640
HALO = 64
LIMIT = 800
MAX_PIXELS = 2048 * 1216


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    w: int
    h: int

    @property
    def shape(self):
        return tuple((v + 31) // 32 * 32 + 2 * HALO for v in (self.h, self.w))

    @property
    def pixels(self):
        h, w = self.shape
        return h * w

    def cells(self):
        for dy in range(0, self.h, CORE):
            for dx in range(0, self.w, CORE):
                yield dx, dy, min(self.w - dx, CORE), min(self.h - dy, CORE)


def layout(size):
    """Choose one rectangular group shape, minimizing total input pixels.

    No frame-sized activation. At most 2.49 MP per grouped forward. Original
    grid, 32-pixel alignment and local top-k boundaries are unchanged.
    """
    w, h = size
    if w < 1 or h < 1:
        raise ValueError("Invalid image size")
    plans = []
    for nx in range(1, 4):
        for ny in range(1, 4):
            cw, ch = CORE * nx, CORE * ny
            if Region(0, 0, min(w, cw), min(h, ch)).pixels > MAX_PIXELS:
                continue
            groups = [
                Region(x, y, min(cw, w - x), min(ch, h - y))
                for y in range(0, h, ch)
                for x in range(0, w, cw)
            ]
            plans.append(groups)
    return min(plans, key=lambda g: (sum(r.pixels for r in g), len(g)))


def _tensor(image, region, device):
    x, y = region.x, region.y
    h, w = region.shape
    left, top = x - HALO, y - HALO
    box = (
        max(0, left),
        max(0, top),
        min(image.width, left + w),
        min(image.height, top + h),
    )
    u, v = box[0] - left, box[1] - top
    arr = np.full((h, w, 3), 114, dtype=np.uint8)
    arr[v : v + box[3] - box[1], u : u + box[2] - box[0]] = np.asarray(image.crop(box))
    return torch.from_numpy(arr).to(device).permute(2, 0, 1).unsqueeze(0)


def _level(tensor, step, x, y):
    # Extract the original 640-cell core. Zero fill only unused logits outside
    # the image, which the standard decoder masks before top-k selection.
    col, row = (x + HALO) // step, (y + HALO) // step
    n = CORE // step
    out = tensor[:, :, row : row + n, col : col + n]
    if out.shape[-2:] != (n, n):
        out = nn.functional.pad(out, (0, n - out.shape[3], 0, n - out.shape[2]))
    return out


def _decode_region(outputs, region, steps=STEPS):
    cells = list(region.cells())
    sizes = [(w, h) for _, _, w, h in cells]
    rows = []
    for step, pair in zip(steps, outputs, strict=True):
        level = [
            torch.cat([_level(t, step, x, y) for x, y, _, _ in cells], dim=0)
            for t in pair
        ]
        rows.append(decode.decode(level, sizes, CORE, 0, step, 6 * step, LIMIT))
    merged = torch.cat(rows, dim=1)
    idx = merged[:, :, 7].topk(min(LIMIT, merged.shape[1])).indices
    proposals = merged.gather(1, idx[:, :, None].expand(-1, -1, 8)).cpu().numpy()
    for (x, y, _, _), values in zip(cells, proposals, strict=True):
        yield (region.y + y, region.x + x), values[values[:, 7] > 0, :7].copy()


@torch.inference_mode()
def compact(model, image):
    """One native-resolution view with context shared across cores."""
    if not isinstance(model, Multi) or model.training or image.mode != "RGB":
        raise ValueError("Expected RGB image plus eval-mode VV Field multi model")
    device = next(model.parameters()).device
    if device.type != "cpu":
        raise ValueError("Grouped VV Field inference requires CPU weights")
    proposals = {}
    for region in layout(image.size):
        out = model(_tensor(image, region, device))
        for (y, x), r in _decode_region(out, region, model.steps):
            r[:, [0, 2]] = np.clip(r[:, [0, 2]] + x, 0, image.width)
            r[:, [1, 3]] = np.clip(r[:, [1, 3]] + y, 0, image.height)
            proposals[y, x] = r[(r[:, 0] < r[:, 2]) & (r[:, 1] < r[:, 3])]
        del out
    return np.concatenate([proposals[k] for k in sorted(proposals)])


def _single_view(recipe):
    options = decode.checked(recipe)
    if tuple(map(tuple, options["views"])) != ((1.0, 0),):
        raise ValueError("Expected one native view without a flip")
    return options


def infer(model, image, recipe, *, person=False):
    """Single native-scale view only. Keep the original ranking and clipping."""
    options = _single_view(recipe)
    c = compact(model, image)
    out = decode.finish(c, person=person, **decode.decoder(options))
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, image.width)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, image.height)
    return out[(out[:, 0] < out[:, 2]) & (out[:, 1] < out[:, 3])]


class GroupedCPU:
    """An inference-only snapshot. The source detector stays trainable."""

    device = "cpu"

    def __init__(self, source):
        if source.device != "cpu":
            raise ValueError("Load VV Field R50 with device='cpu' before optimization")
        self.recipe = copy.deepcopy(_single_view(source.recipe))
        self.net = folded(source.net)
        self.person = source.person
        self.categories = source.categories
        self.weights_sha256 = source.weights_sha256
        self.backend = source.backend
        self.version = source.version
        self.dtype = source.dtype
        self.fixed_inference = source.fixed_inference
        self.max_detections = source.max_detections
        self._stats = copy.deepcopy(source.frame_stats())
        self._stats["field_cpu_optimization"] = "folded-grouped-v1"

    def synchronize(self):
        """CPU predictions are synchronous."""

    def frame_stats(self):
        return copy.deepcopy(self._stats)

    def predict_frame(self, image, score):
        out = infer(self.net, image, self.recipe, person=self.person)
        return [
            Prediction(int(k), confidence, (x, y, r, b))
            for x, y, r, b, k, confidence in out.tolist()
            if confidence > score
        ]

    def predict(self, image, classes=None, **options):
        """Apply the standard result builder, class filters and score threshold."""
        from ...inference import predict

        return predict(self, image, classes=classes, **options)
