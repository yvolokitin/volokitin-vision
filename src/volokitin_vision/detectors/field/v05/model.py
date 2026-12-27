"""VV Field v0.5.0 dense detector with the HGNetv2-B2 backbone."""

from __future__ import annotations

import torch
from torch import nn

from ..v04.model import W
from ..v04.model import FieldNet as FieldNetB1
from .backbone import HGNetV2B2


class FieldNet(FieldNetB1):
    """E60 shares the B1 detector's RGB detail path, feature exchange and heads."""

    def __init__(self, classes=80):
        super().__init__(classes)
        # Match the original initialization. B2 and the new projection kernels
        # each start at the end of B1 initialization without advancing its RNG.
        with torch.random.fork_rng(devices=[]):
            self.trunk = HGNetV2B2()
        with torch.random.fork_rng(devices=[]):
            for i, (c, w) in enumerate(zip(self.trunk.channels, W, strict=True)):
                # Only the stride-4 map is concatenated with the RGB detail stream.
                self.project[i][0][0] = nn.Conv2d(c + (16 if i == 0 else 0), w, 1, bias=False)
