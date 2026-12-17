# SPDX-License-Identifier: Apache-2.0
# Original PP-HGNetV2 copyright (c) 2023 PaddlePaddle Authors. All Rights Reserve.
# PyTorch implementation by Ross Wightman and timm contributors, Apache-2.0.
# Modified for Volokitin Vision. See LICENSE for the Apache License, Version 2.0.
"""Standalone HGNetv2-B1 classification features for VV Field v0.4.0.

Based on the PP-HGNetV2 architecture and the timm 1.0.32 PyTorch graph.
This adaptation fixes the B1 dimensions, omits the classifier and registry,
and reads only two pinned CPU tensor payloads. The reduced payload omits
head.* with no changes to any other tensor.

https://github.com/PaddlePaddle/PaddleClas/blob/release/2.5.1/ppcls/arch/backbone/legendary_models/pp_hgnet_v2.py
https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/models/hgnet.py
https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/tree/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import OrderedDict
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

FULL_SHA256 = "4a9d49b24bcab4d76136c5468ba9c982962cad85dda3efae4484446592331957"
TRUNK_SHA256 = "2b1fdb962974883367565aabbaa911180927257842970fc14ed54556b8fad310"
_FILES = {25_463_072: FULL_SHA256, 8_877_256: TRUNK_SHA256}


def tensors(path) -> dict[str, torch.Tensor]:
    """Read the exact B1 payload, verifying the bytes before interpreting them."""
    if sys.byteorder != "little":
        raise RuntimeError("The fixed B1 payload requires a little-endian host")
    with Path(path).open("rb") as stream:
        data = bytearray(stream.read(max(_FILES) + 1))
    if hashlib.sha256(data).hexdigest() != _FILES.get(len(data)):
        raise ValueError("Unexpected HGNetv2-B1 tensor payload")
    start = 8 + int.from_bytes(data[:8], "little")
    state = {}
    for key, spec in json.loads(data[8:start]).items():
        dtype = {"F32": torch.float32, "I64": torch.int64}[spec["dtype"]]
        shape = spec["shape"]
        lo, hi = spec["data_offsets"]
        size = math.prod(shape)
        if hi - lo != size * dtype.itemsize or not 0 <= lo < hi <= len(data) - start:
            raise ValueError("Invalid tensor span")
        view = torch.frombuffer(data, dtype=dtype, count=size, offset=start + lo)
        state[key] = view.reshape(shape).clone()
    return state


class _Affine(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.scale * x + self.bias


def _sequence(**layers):
    return nn.Sequential(OrderedDict(layers))


def _unit(a, b, kernel=1, stride=1, groups=1, active=True):
    return _sequence(
        conv=nn.Conv2d(a, b, kernel, stride, (kernel - 1) // 2, groups=groups, bias=False),
        bn=nn.BatchNorm2d(b),
        act=nn.ReLU() if active else nn.Identity(),
        lab=_Affine() if active else nn.Identity(),
    )


class _Stem(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem1 = _unit(3, 24, 3, 2)
        self.stem2a = _unit(24, 12, 2)
        self.stem2b = _unit(12, 24, 2)
        self.stem3 = _unit(48, 24, 3, 2)
        self.stem4 = _unit(24, 32)
        self.pool = nn.MaxPool2d(2, 1, ceil_mode=True)

    def forward(self, x):
        a = self.stem1(x)
        pad = (0, 1, 0, 1)
        # Affine ReLU outputs can be negative even at the last pixel.
        peak = self.pool(F.pad(a, pad, value=-math.inf))
        b = self.stem2a(F.pad(a, pad))
        b = self.stem2b(F.pad(b, pad))
        return self.stem4(self.stem3(torch.cat((peak, b), 1)))


class _Block(nn.Module):
    def __init__(self, a, mid, b, light, residual):
        super().__init__()
        self.layers = nn.ModuleList()
        for width in (a, mid, mid):
            if light:
                layer = _sequence(
                    conv1=_unit(width, mid, active=False),
                    conv2=_unit(mid, mid, 5, groups=mid),
                )
            else:
                layer = _unit(width, mid, 3)
            self.layers.append(layer)
        self.aggregation = nn.Sequential(_unit(a + 3 * mid, b // 2), _unit(b // 2, b))
        self.residual = residual

    def forward(self, x):
        maps = [x]
        for layer in self.layers:
            maps.append(layer(maps[-1]))
        fused = self.aggregation(torch.cat(maps, 1))
        return fused + x if self.residual else fused


def _stage(a, mid, b, *, down=True, light=False, repeat=False):
    first = _unit(a, a, 3, 2, groups=a, active=False) if down else nn.Identity()
    blocks = [_Block(a, mid, b, light, False)]
    if repeat:
        blocks.append(_Block(b, mid, b, light, True))
    return _sequence(downsample=first, blocks=nn.Sequential(*blocks))


class _Info:
    """Feature metadata for the four native output levels."""

    def __init__(self):
        self.out_indices = (0, 1, 2, 3)
        self.info = [
            dict(num_chs=c, reduction=4 << i, module=f"stages.{i}", index=i)
            for i, c in enumerate((64, 256, 512, 1024))
        ]

    def __len__(self):
        return len(self.info)

    def from_other(self, out_indices):
        subset = deepcopy(self)
        if isinstance(out_indices, int):
            out_indices = range(-out_indices, 0)
        subset.out_indices = tuple(out_indices)
        return subset

    def __getitem__(self, idx):
        return self.info[idx]

    def get_dicts(self, keys=None, idx=None):
        def row(i):
            return self[i] if keys is None else {k: self[i][k] for k in keys}

        if isinstance(idx, int):
            return row(idx)
        return [row(i) for i in (self.out_indices if idx is None else idx)]

    def get(self, key, idx=None):
        if isinstance(idx, int):
            return self[idx][key]
        return [row[key] for row in self.get_dicts(idx=idx)]

    def channels(self, idx=None):
        return self.get("num_chs", idx)

    def reduction(self, idx=None):
        return self.get("reduction", idx)

    def module_name(self, idx=None):
        return self.get("module", idx)


class _Features(nn.ModuleDict):
    def __init__(self):
        super().__init__()
        self.feature_info = _Info()
        self.stem = _Stem()
        self.stages_0 = _stage(32, 32, 64, down=False)
        self.stages_1 = _stage(64, 48, 256)
        self.stages_2 = _stage(256, 96, 512, light=True, repeat=True)
        self.stages_3 = _stage(512, 192, 1024, light=True)
        self.return_layers = {f"stages_{i}": str(i) for i in self.feature_info.out_indices}
        # Match the reference RNG stream so later Field layers have identical
        # initialization for a shared seed. No classifier parameters are retained.
        tail = nn.Conv2d(1024, 2048, 1, bias=False)
        nn.Linear(2048, 1000)
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(tail.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        levels = []
        for name, layer in self.items():
            x = layer(x)
            if name in self.return_layers:
                levels.append(x)
        return levels


def features_b1() -> nn.Module:
    """Return B1 features with stage names matching timm's features_only=True."""
    return _Features()
