"""Learned person proposal refinement with local RGB and wider spatial context."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MODES = ("dual", "local", "image")
FORMAT = "vv-rank/32"
PRIMARY = "lab-native-4-42"


def _conv(ni, no, stride=1):
    return nn.Sequential(
        nn.Conv2d(ni, no, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(no),
        nn.SiLU(),
    )


class Refiner(nn.Module):
    """Two logits and a bounded center/log-size residual in proposal coordinates."""

    def __init__(self, mode="dual"):
        super().__init__()
        if mode not in MODES:
            raise ValueError("Unknown Rank 32 mode")
        self.mode = mode
        self.body = nn.Sequential(
            _conv(32, 24),
            _conv(24, 32, 2),
            _conv(32, 48),
            _conv(48, 64, 2),
            _conv(64, 64),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 12 + 3, 96), nn.SiLU(), nn.Dropout(0.10), nn.Linear(96, 6)
        )
        with torch.no_grad():
            self.head[-1].weight.mul_(0.01)
            self.head[-1].bias.copy_(torch.tensor([-1.5, -2.0, 0.0, 0.0, 0.0, 0.0]))

    def forward(self, crops, attrs):
        if self.mode == "local":
            crops = torch.cat((crops[..., :3], crops[..., :3]), dim=-1)
        if self.mode == "image":
            attrs = torch.zeros_like(attrs)
        x = (crops.permute(0, 3, 1, 2).float() - 127.5) / 70.0
        gray = (x[:, 0::3] + x[:, 1::3] + x[:, 2::3]) / 3.0
        mean = gray.mean((2, 3), keepdim=True)
        aux = (gray - mean) * torch.rsqrt(
            (gray - mean).square().mean((2, 3), keepdim=True) + 0.04
        )
        h = self.body(F.pixel_unshuffle(torch.cat((x, aux), dim=1), 2))
        outputs = self.head(torch.cat((h, attrs), dim=1))
        delta, scale = (
            outputs[:, 2:4].tanh() * 0.5,
            (outputs[:, 4:6].tanh() * 0.85).exp(),
        )
        offsets = torch.cat(
            (delta + 0.5 * (1 - scale), delta + 0.5 * (scale - 1)), dim=1
        )
        return outputs[:, 0], outputs[:, 1], offsets


def attrs(proposals):
    wh = proposals[:, 2:4] - proposals[:, :2]
    score = torch.logit(proposals[:, 4:5], eps=1e-5)
    return torch.cat((score, (wh.clamp(min=0.1) / 24).log()), dim=1)


def augment(crops, targets, generator):
    """Apply the same photometric transform to local and wide crops."""
    n = len(crops)
    flip = torch.rand(n, generator=generator) < 0.5
    crops = torch.where(flip[:, None, None, None], crops.flip(2), crops).float()
    a, b, c, d = targets[:, 1:].unbind(1)
    mirrored = torch.stack((targets[:, 0], -c, b, -a, d), dim=1)
    y = torch.where(flip[:, None], mirrored, targets)
    noise = torch.rand((n, 1, 1, 5), generator=generator) - 0.5
    color = noise[:, :, :, 2:].repeat(1, 1, 1, crops.shape[-1] // 3) * 38.0
    gain = 1 + noise[..., :1] * 0.70
    crops = ((crops - 127.5) * gain + 127.5 + noise[..., 1:2] * 60.0 + color).clamp(
        0, 255
    )
    return crops, y


def overlap(a, b):
    """Per-pair IoU on edges expressed relative to the same proposal."""
    left = torch.maximum(a[:, :2], b[:, :2])
    right = torch.minimum(a[:, 2:], b[:, 2:])
    common = (1.0 + right - left).clamp(min=0).prod(1)
    area_a = (1.0 + a[:, 2:] - a[:, :2]).clamp(min=0).prod(1)
    area_b = (1.0 + b[:, 2:] - b[:, :2]).clamp(min=0).prod(1)
    return common / (area_a + area_b - common).clamp(min=1e-6)


def objective(output, y):
    """Quality target uses the refined IoU, with no gradient into the box branch."""
    cls, quality, shift = output
    iou, target = y[:, 0], y[:, 1:]
    positive = (iou >= 0.25).float()
    final = overlap(target, shift)
    score = ((final.detach() - 0.45) * 2.0).clamp(0, 1) * positive
    obj = ((iou - 0.20) * 5).clamp(0, 1)
    loc = F.smooth_l1_loss(shift, target, beta=0.08, reduction="none").mean(1)
    reg = ((2 * loc + (1.0 - final)) * positive).sum() / positive.sum().clamp(min=1)
    return (
        F.binary_cross_entropy_with_logits(cls, obj)
        + F.binary_cross_entropy_with_logits(quality, score)
        + reg
    )


def save(path, model):
    """Write trainable tensors and BatchNorm state without pickle."""
    arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    with Path(path).open("xb") as f:
        np.savez(f, version=np.asarray(FORMAT), mode=np.asarray(model.mode), **arrays)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        if str(z["version"]) != FORMAT:
            raise ValueError("Unknown Rank 32 format")
        with torch.random.fork_rng(devices=[]):
            model = Refiner(str(z["mode"])).float()
        refs = model.state_dict()
        if set(z.files) != set(refs) | {"version", "mode"}:
            raise ValueError("Unexpected Rank 32 tensors")
        state = {}
        for key, ref in refs.items():
            value = torch.from_numpy(z[key])
            if (
                value.shape != ref.shape
                or value.dtype != ref.dtype
                or not torch.isfinite(value).all()
                or key.endswith(("running_var", "num_batches_tracked"))
                and (value < 0).any()
            ):
                raise ValueError(f"Bad Rank 32 tensor: {key}")
            state[key] = value
        model.load_state_dict(state, strict=True)
    return model.eval()


@torch.inference_mode()
def infer(model, proposals, crops, batch=256):
    if model.training or batch < 1 or len(proposals) != len(crops):
        raise ValueError("Inconsistent evaluation settings")
    if not len(crops):
        return np.empty((0, 6), np.float32)
    raw = torch.as_tensor(proposals, dtype=torch.float32)
    x = torch.as_tensor(crops)
    feat = attrs(raw)
    result = []
    for i in range(0, len(crops), batch):
        obj, quality, delta = model(x[i : i + batch], feat[i : i + batch])
        result.append(torch.cat((obj[:, None], quality[:, None], delta), dim=1))
    out = torch.cat(result).numpy()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite Rank 32 output")
    return out


def adjust(
    proposals,
    outputs,
    shape,
    *,
    base_weight=0.0,
    object_weight=0.25,
    gain=1.0,
    bias=0.0,
):
    """Mix score logits, move box edges, clip, then sort. Shape is (height, width)."""
    if not all(map(math.isfinite, (base_weight, object_weight, gain, bias))) or not (
        0 <= base_weight <= 1 and 0 <= object_weight <= 1 and 0 <= gain <= 1
    ):
        raise ValueError("Invalid score blend or residual gain")
    p = np.asarray(proposals, dtype=np.float64)
    if p.shape != (len(p), 5) or outputs.shape != (len(p), 6):
        raise ValueError("Expected paired Nx5 proposals and Nx6 outputs")
    rows = p.copy()
    prior = p[:, 4].clip(1e-7, 1 - 1e-7)
    logits = object_weight * outputs[:, 0] + (1 - object_weight) * outputs[:, 1]
    result = (
        base_weight * np.log(prior / (1 - prior)) + (1 - base_weight) * logits + bias
    )
    rows[:, 4] = 1.0 / (1.0 + np.exp(-result.clip(-40, 40)))
    rows[:, :4] += gain * outputs[:, 2:] * np.tile(p[:, 2:4] - p[:, :2], (1, 2))
    rows[:, :4] = rows[:, :4].clip(0, np.tile((shape[1], shape[0]), 2))
    if not np.isfinite(rows).all() or (rows[:, 2:4] <= rows[:, :2]).any():
        raise ValueError("Degenerate Rank 32 prediction")
    return rows[np.argsort(-rows[:, 4], kind="stable")]
