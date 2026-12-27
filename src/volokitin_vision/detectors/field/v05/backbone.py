# SPDX-License-Identifier: Apache-2.0
# Original PP-HGNetV2 copyright (c) 2023 PaddlePaddle Authors. All Rights Reserve.
# PyTorch implementation by Ross Wightman and timm contributors, Apache-2.0.
# Modified for Volokitin Vision. See LICENSE for the Apache License, Version 2.0.
"""HGNetv2-B2 feature pyramid for VV Field, without the classification head.

The stem and convolution units are shared with B1. B2 uses wider stages,
four layers per block and three blocks in the stride-16 stage.

https://github.com/PaddlePaddle/PaddleClas/blob/release/2.5.1/ppcls/arch/backbone/legendary_models/pp_hgnet_v2.py
https://github.com/huggingface/pytorch-image-models/blob/v1.0.32/timm/models/hgnet.py
https://huggingface.co/timm/hgnetv2_b2.ssld_stage2_ft_in1k/tree/7a3092bc87118c7974bb9000b1eb6d9c560f8f75
"""

from __future__ import annotations

import torch
from torch import nn

from ..v04.backbone import _Stem, _sequence, _unit


class _Block(nn.Module):
    def __init__(self, a, mid, b, *, light, residual):
        super().__init__()
        self.layers = nn.ModuleList()
        for width in (a, mid, mid, mid):
            if light:
                layer = _sequence(
                    conv1=_unit(width, mid, active=False),
                    conv2=_unit(mid, mid, 5, groups=mid),
                )
            else:
                layer = _unit(width, mid, 3)
            self.layers.append(layer)
        self.aggregation = nn.Sequential(_unit(a + 4 * mid, b // 2), _unit(b // 2, b))
        self.residual = residual

    def forward(self, x):
        maps = [x]
        for layer in self.layers:
            maps.append(layer(maps[-1]))
        fused = self.aggregation(torch.cat(maps, 1))
        return fused + x if self.residual else fused


class HGNetV2B2(nn.ModuleDict):
    """Return one feature map at each of strides 4, 8, 16 and 32."""

    channels = (96, 384, 768, 1536)

    def __init__(self):
        super().__init__()
        self.stem = _Stem()
        a = 32
        for i, (mid, b) in enumerate(zip((32, 64, 128, 256), self.channels, strict=True)):
            down = _unit(a, a, 3, 2, groups=a, active=False) if i else nn.Identity()
            blocks = [_Block(a, mid, b, light=i >= 2, residual=False)]
            if i == 2:
                blocks.extend(_Block(b, mid, b, light=True, residual=True) for _ in range(2))
            self[f"stages_{i}"] = _sequence(downsample=down, blocks=nn.Sequential(*blocks))
            a = b

    def forward(self, x):
        levels = []
        for name, layer in self.items():
            x = layer(x)
            if name != "stem":
                levels.append(x)
        return levels
