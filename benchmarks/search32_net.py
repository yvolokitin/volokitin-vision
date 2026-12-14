"""VV Pyramid. A source-pixel detector with three coupled scales and a quality head."""

from __future__ import annotations

import hashlib
import math
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.vismetric17 import CLASSES
from volokitin_vision.detectors import Detection

STRIDES = (4, 8, 16)
PRIOR = 5.0
CORE = 512
HALO = 80
SIDE = 320
DEFAULT_CLASSES = len(CLASSES)


def conv(a, b, size=3, stride=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(a, b, size, stride, size // 2 * dilation, dilation, bias=False),
        nn.BatchNorm2d(b),
        nn.SiLU(),
    )


class Residual(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        c = width // 2
        self.branch = nn.Sequential(
            conv(width, c, 1),
            conv(c, c, dilation=dilation),
            nn.Conv2d(c, width, 1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, x):
        return F.silu(x + self.branch(x))


class Pyramid(nn.Module):
    """Retain local detail at stride four and feed it context from strides eight and sixteen."""

    def __init__(self, spec, classes=CLASSES, class_ids=None):
        super().__init__()
        keys = {
            "wide_context",
            "multiple",
            "joint_score",
            "hard_background",
            "wide_zoom",
        }
        if (
            not isinstance(spec, dict)
            or set(spec) != keys | {"width", "overlap"}
            or any(type(spec[k]) is not bool for k in keys)
            or type(spec["width"]) is not int
            or spec["width"] not in (32, 48)
            or type(spec["overlap"]) is not float
            or spec["overlap"] not in (1.0, 2.5)
        ):
            raise ValueError("Invalid pyramid architecture")
        self.classes = tuple(classes)
        n = len(self.classes)
        self.class_ids = (
            tuple(range(1, n + 1)) if class_ids is None else tuple(class_ids)
        )
        if (
            not 0 < n <= 2048
            or len(self.class_ids) != n
            or any(type(k) is not int or k < 0 for k in self.class_ids)
            or any(type(s) is not str or not s or s.strip() != s for s in self.classes)
            or len(set(self.class_ids)) != n
            or len(set(self.classes)) != n
        ):
            raise ValueError("Invalid pyramid label map")
        self.spec = dict(spec)
        c = spec["width"]
        d = 2 if spec["wide_context"] else 1
        self.entry = nn.Sequential(
            nn.PixelUnshuffle(2), conv(12, c), conv(c, 2 * c, stride=2), Residual(2 * c)
        )
        self.middle = nn.Sequential(
            conv(2 * c, 3 * c, stride=2), Residual(3 * c), Residual(3 * c, d)
        )
        self.deep = nn.Sequential(
            conv(3 * c, 4 * c, stride=2),
            Residual(4 * c),
            Residual(4 * c, d),
            Residual(4 * c),
        )
        self.p16 = conv(4 * c, 2 * c, 1)
        self.p8 = conv(5 * c, 2 * c)
        self.p4 = conv(4 * c, 2 * c)
        self.heads = nn.ModuleList()
        for _ in STRIDES:
            head = nn.Sequential(
                conv(2 * c, 2 * c), conv(2 * c, 2 * c), nn.Conv2d(2 * c, n + 5, 1)
            )
            nn.init.constant_(head[-1].bias[:n], -4.6)
            nn.init.zeros_(head[-1].bias[n:])
            self.heads.append(head)

    @staticmethod
    def fuse(skip, context):
        return torch.cat(
            (skip, F.interpolate(context, scale_factor=2, mode="nearest")), 1
        )

    def forward(self, rgb):
        low = self.entry((rgb.float() - 127.5) / 64.0)
        mid = self.middle(low)
        p16 = self.p16(self.deep(mid))
        p8 = self.p8(self.fuse(mid, p16))
        p4 = self.p4(self.fuse(low, p8))
        return torch.cat(
            [layer(x).flatten(2) for layer, x in zip(self.heads, (p4, p8, p16))], 2
        ).transpose(1, 2)


def cells(side):
    """Order agrees with the flattened network output."""
    if side % STRIDES[-1]:
        raise ValueError("Pyramid input size must be divisible by 16")
    rows = []
    for stride in STRIDES:
        yy, xx = np.mgrid[: side // stride, : side // stride]
        rows.append(
            np.column_stack(
                (
                    (xx.ravel() + 0.5) * stride,
                    (yy.ravel() + 0.5) * stride,
                    np.full(xx.size, stride),
                )
            )
        )
    return np.concatenate(rows).astype(np.float32)


def targets(labels, ignored, region, spec, side=SIDE, *, classes=DEFAULT_CLASSES):
    """One or several nearby anchors per center. Training geometry is in input pixels."""
    if side % 16:
        raise ValueError("Invalid training side")
    instances = np.asarray(labels, np.float32).reshape(-1, 5)
    void = np.asarray(ignored, np.float32).reshape(-1, 4)
    rects = instances[:, 1:]
    centers = (rects[:, :2] + rects[:, 2:]) / 2
    wh = rects[:, 2:] - rects[:, :2]
    xl, yl, xr, yr = region
    if (
        not np.isfinite(instances).all()
        or not np.isfinite(void).all()
        or np.any(wh <= 0)
        or np.any(
            (instances[:, 0] < 1)
            | (instances[:, 0] > classes)
            | (instances[:, 0] % 1 != 0)
        )
    ):
        raise ValueError("Invalid training boxes")
    valid = (
        (centers[:, 0] >= xl)
        & (centers[:, 0] < xr)
        & (centers[:, 1] >= yl)
        & (centers[:, 1] < yr)
    )
    scale = np.sqrt(wh.prod(1))
    planes = []
    for stride, lower, upper in zip(STRIDES, (0, 32, 80), (32, 80, np.inf)):
        n = side // stride
        # Class -1 ignores unlabeled pixels, zero is background. Targets use
        # offsets and log box dimensions relative to this feature level.
        plane = np.zeros((n, n, 6), dtype=np.float32)
        axis = (np.arange(n) + 0.5) * stride
        plane[:, :, 0] = -(
            (axis[:, None] < yl)
            | (axis[:, None] >= yr)
            | (axis[None, :] < xl)
            | (axis[None, :] >= xr)
        ).astype(np.float32)
        for l, t, r, b in void:
            if l < side and t < side and r > 0 and b > 0:
                plane[
                    max(int(t / stride), 0) : math.ceil(b / stride),
                    max(int(l / stride), 0) : math.ceil(r / stride),
                    0,
                ] = -1
        obj = np.flatnonzero(valid & (scale >= lower) & (scale < upper))
        if obj.size:
            offsets = (
                [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
                if spec["multiple"]
                else [(0, 0)]
            )
            idx = np.repeat(obj, len(offsets))
            xy = centers[idx] / stride
            coord = xy.astype(np.int32) + np.tile(offsets, (len(obj), 1))
            delta = xy - (coord + 0.5)
            d = (delta**2).sum(1)
            eligible = (d <= 1.25) & (coord >= 0).all(1) & (coord < n).all(1)
            order = np.lexsort((idx, scale[idx], d))
            order = order[eligible[order]]
            pos = coord[order]
            _, take = np.unique(pos[:, 1] * n + pos[:, 0], return_index=True)
            take = order[take]
            j = idx[take]
            x, y = coord[take].T
            plane[y, x, 0] = instances[j, 0]
            plane[y, x, 1:3] = delta[take]
            plane[y, x, 3:5] = np.log(wh[j] / (stride * PRIOR))
            plane[y, x, 5] = np.exp(-0.6 * d[take])
        planes.append(plane.reshape(-1, 6))
    return np.concatenate(planes)


def _geometry(pred, target):
    """GIoU and ordinary IoU for boxes relative to their common anchor."""
    edges = []
    for tensor in (pred, target):
        xy = tensor[..., :2]
        half = tensor[..., 2:].clamp(-7.0, 7.0).exp() * (PRIOR * 0.5)
        edges.append((xy - half, xy + half, half[..., 0] * half[..., 1] * 4))
    a, b, area = edges[0]
    c, d, other = edges[1]
    overlap = (torch.minimum(b, d) - torch.maximum(a, c)).clamp_min(0).prod(-1)
    union = (area + other - overlap).clamp_min(1.0e-6)
    iou = (overlap / union).clamp(0, 1)
    hull = (torch.maximum(b, d) - torch.minimum(a, c)).prod(-1).clamp_min(1.0e-6)
    return 1.0 - iou + (1.0 - union / hull), iou


def objective(pred, target, spec):
    """Dense focal classification plus localization and calibrated box ranking."""
    logits = pred[..., :-5].float()
    quality = pred[..., -5].float()
    geo = pred[..., -4:].float()
    label = target[..., 0].long()
    positive = label > 0
    weight = positive * target[..., -1]
    denominator = weight.sum().clamp_min(1)
    giou, iou = _geometry(geo, target[..., 1:5])
    cost = F.smooth_l1_loss(geo, target[..., 1:5], reduction="none", beta=0.25).sum(-1)
    loc = (weight * (giou * spec["overlap"] + cost * 0.5)).sum()
    match = iou.detach()
    q = (
        F.binary_cross_entropy_with_logits(quality, match, reduction="none") * weight
    ).sum()
    desired = (match * 0.7 + 0.3) if spec["joint_score"] else torch.ones_like(match)
    active = label[..., None] == torch.arange(
        1, logits.shape[-1] + 1, device=label.device
    )
    truth = active * (desired * weight)[..., None]
    cls = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    cls = (cls * (truth - logits.sigmoid()).square()).sum(-1)
    cls = cls * (label >= 0)
    if spec["hard_background"]:
        # Penalize confusing background cells in addition to the complete dense loss.
        hard = cls.masked_fill(positive, 0).topk(min(128, cls.size(1)), dim=1).values
        extra = hard.sum() * 1.5
    else:
        extra = 0.0
    return (cls.sum() + extra + loc + 0.5 * q) / denominator


def decode(raw, shape, spec, people):
    """Pool each level in one batch and return boxes relative to the valid core."""
    prob = raw[..., :-5].float().sigmoid()
    if people:
        prob = prob[..., :2]
    conf, label = prob.max(-1)
    q = raw[..., -5].float().sigmoid()
    conf = conf * (0.5 + 0.5 * q) if spec["joint_score"] else (conf * q).sqrt()
    grid = torch.as_tensor(cells(CORE + 2 * HALO), device=raw.device)
    extent = grid[None, :, :2] - HALO
    size = raw.new_tensor(shape, dtype=torch.float32)[:, None, :]
    valid = ((extent >= 0) & (extent < size)).all(-1)
    # Include partial cells on right and bottom edges even for odd image sizes.
    valid = valid | ((extent >= 0) & (extent - grid[None, :, 2:] * 0.5 < size)).all(-1)
    score, index = conf.masked_fill(~valid, -1.0).topk(256, dim=-1)
    anchors = grid[index]
    g = raw[..., -4:].float().gather(1, index[..., None].expand(-1, -1, 4))
    xy = anchors[..., :2] + g[..., :2].clamp(-2, 2) * anchors[..., 2:] - HALO
    half = g[..., 2:].clamp(-7, 7).exp() * anchors[..., 2:] * (PRIOR * 0.5)
    return torch.cat(
        (
            xy - half,
            xy + half,
            score[..., None],
            (1 + label.gather(1, index))[..., None],
        ),
        -1,
    )


@torch.inference_mode()
def predict(model, pixels, *, people=False, batch=8):
    """One full native image. Clip global boxes once and suppress duplicates per class."""
    from torchvision.ops import batched_nms

    if model.training or batch < 1:
        raise ValueError("Use an evaluation model and positive batch size")
    if people and model.classes != CLASSES:
        raise ValueError("Person evaluation requires the VisDrone head")
    h, w = pixels.shape[:2]
    device = next(model.parameters()).device
    side = CORE + 2 * HALO
    blocks = [
        (x, y, min(w - x, CORE), min(h - y, CORE))
        for y in range(0, h, CORE)
        for x in range(0, w, CORE)
    ]
    results = []
    for offset in range(0, len(blocks), batch):
        group = blocks[offset : offset + batch]
        # Match the black extension used by PIL.Image.crop during training.
        rgb = np.zeros((len(group), side, side, 3), dtype=np.uint8)
        for item, (x, y, _, _) in zip(rgb, group):
            l, t = max(x - HALO, 0), max(y - HALO, 0)
            sub = pixels[t : y + CORE + HALO, l : x + CORE + HALO]
            i, j = l - x + HALO, t - y + HALO
            item[j : j + sub.shape[0], i : i + sub.shape[1]] = sub
        tensor = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)
        raw = model(tensor)
        dets = decode(raw, [(a, b) for _, _, a, b in group], model.spec, people)
        delta = dets.new_tensor([[x, y, x, y] for x, y, _, _ in group])
        dets[..., :4] += delta[:, None, :]
        results.append(dets.flatten(0, 1))
    rows = torch.cat(results, 0)
    if not torch.isfinite(rows).all():
        raise ValueError("Non-finite pyramid detections")
    if device.type == "mps":
        rows = rows.cpu()  # torchvision NMS kernels need CPU or CUDA here.
    rows[:, :4:2].clamp_(0, w)
    rows[:, 1:4:2].clamp_(0, h)
    keep = (rows[:, 4] > 0) & (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1])
    rows = rows[keep]
    labels = (
        rows[:, 5].long()
        if not people
        else torch.ones_like(rows[:, 5], dtype=torch.long)
    )
    indices = batched_nms(
        rows[:, :4].contiguous(), rows[:, 4].contiguous(), labels, 0.50
    )[:500]
    detections = []
    for l, t, r, b, score, label in rows[indices].cpu().tolist():
        idx = int(label) - 1
        detections.append(
            Detection(
                1 if people else model.class_ids[idx],
                "person" if people else model.classes[idx],
                score,
                (l, t, r, b),
                0,
                (0, 0, w, h),
            )
        )
    return detections


def write_state(path, data):
    """Atomically save a plain PyTorch checkpoint in its own directory."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        torch.save(data, f)
    os.replace(f.name, path)


def load(path, device="cpu"):
    try:
        data = torch.load(Path(path), map_location="cpu", weights_only=True)
        if (
            data["format"] != "vv-pyramid/1"
            or not isinstance(data["classes"], list)
            or "class_ids" not in data
            and data["classes"] != list(CLASSES)
        ):
            raise ValueError("Wrong detector checkpoint")
        with torch.random.fork_rng(devices=[]):
            model = Pyramid(data["spec"], data["classes"], data.get("class_ids"))
        expected = model.state_dict()
        state = data["weights"]
        if not isinstance(state, dict) or state.keys() != expected.keys():
            raise ValueError("Unexpected pyramid state")
        for key, tensor in state.items():
            ref = expected[key]
            if (
                not isinstance(tensor, torch.Tensor)
                or tensor.layout != torch.strided
                or tensor.shape != ref.shape
                or tensor.dtype != ref.dtype
                or tensor.device.type != "cpu"
                or not torch.isfinite(tensor).all()
                or key.endswith(("running_var", "num_batches_tracked"))
                and (tensor < 0).any()
            ):
                raise ValueError("Invalid pyramid tensor " + key)
        model.load_state_dict(state, strict=True)
    except (
        AttributeError,
        KeyError,
        TypeError,
        RuntimeError,
        EOFError,
        IndexError,
        pickle.UnpicklingError,
    ) as e:
        raise ValueError("Invalid VV Pyramid checkpoint") from e
    return model.eval().to(device)


def portable(model):
    """Raw little-endian FP32 weights and int64 batch counters, in known module order."""
    return b"".join(
        v.detach()
        .cpu()
        .contiguous()
        .numpy()
        .astype("<i8" if v.dtype == torch.int64 else "<f4", copy=False)
        .tobytes()
        for v in model.state_dict().values()
    )


def restore(raw, spec, sha256):
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Wrong VV Pyramid weight digest")
    model = Pyramid(spec)
    state = model.state_dict()
    offset = 0
    for name, value in state.items():
        dtype = "<i8" if value.dtype == torch.int64 else "<f4"
        size = np.dtype(dtype).itemsize * value.numel()
        array = np.frombuffer(
            raw, dtype=dtype, count=value.numel(), offset=offset
        ).copy()
        if not np.isfinite(array).all() or (
            name.endswith(("running_var", "num_batches_tracked")) and (array < 0).any()
        ):
            raise ValueError("Invalid model state")
        state[name] = torch.from_numpy(array).reshape(value.shape)
        offset += size
    if len(raw) != offset:
        raise ValueError("Invalid model length")
    model.load_state_dict(state, strict=True)
    return model.eval()
