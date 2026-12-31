"""VV Field v0.4.0. Four dense scales, image-level exchange and subpixel detail."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import features_b1
from .backbone import tensors as load_file

IMAGE = "hgnetv2_b1.ssld_stage2_ft_in1k"
SHA = "2b1fdb962974883367565aabbaa911180927257842970fc14ed54556b8fad310"
S = (4, 8, 16, 32)
W = (48, 96, 160, 224)
K = 17


def conv(a, b, k=1, step=1, groups=1, act=True):
    parts = [
        nn.Conv2d(a, b, k, stride=step, padding=k // 2, groups=groups, bias=False),
        nn.BatchNorm2d(b),
    ]
    if act:
        parts.append(nn.SiLU())
    return nn.Sequential(*parts)


class Mix(nn.Module):
    """Keep the original coordinate stream and a learned spatial residual."""

    def __init__(self, width):
        super().__init__()
        self.filter = nn.Sequential(
            conv(width, width * 2),
            conv(width * 2, width * 2, 5, groups=width * 2),
            conv(width * 2, width, act=False),
        )
        nn.init.constant_(self.filter[-1][1].weight, 0.3)

    def forward(self, x):
        return x + self.filter(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, c * 3))
        self.mix = nn.Linear(c, c)
        self.ff = nn.Sequential(
            nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.SiLU(), nn.Linear(2 * c, c)
        )

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.proj(x).reshape(b, n, 3, 6, c // 6).permute(2, 0, 3, 1, 4).unbind()
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.mix(y.transpose(1, 2).reshape(b, n, c))
        return x + self.ff(x)


class Exchange(nn.Module):
    def __init__(self, c=192):
        super().__init__()
        self.balance = nn.Parameter(torch.full((1, sum(W[:-1]), 1, 1), -2.0))
        self.pre = conv(sum(W), c)
        self.pos = conv(c, c, 3, groups=c, act=False)
        self.attend = nn.Sequential(Attention(c), Attention(c))
        self.control = nn.Conv2d(c, 2 * sum(W), 1)
        nn.init.normal_(self.control.weight, std=0.003)
        nn.init.zeros_(self.control.bias)

    def forward(self, levels):
        avg = torch.cat(
            [F.avg_pool2d(f, s, s) for s, f in zip((8, 4, 2), levels[:-1], strict=True)],
            1,
        )
        peak = torch.cat(
            [F.max_pool2d(f, s, s) for s, f in zip((8, 4, 2), levels[:-1], strict=True)],
            1,
        )
        pooled = avg + (peak - avg) * self.balance.sigmoid()
        z = self.pre(torch.cat((pooled, levels[-1]), 1))
        z = z + self.pos(z)
        b, c, h, w = z.shape
        j = self.attend(z.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(b, c, h, w)
        terms = self.control(j).split([2 * n for n in W], 1)
        result = []
        for x, e in zip(levels, terms, strict=True):
            gain, bias = F.interpolate(
                e, size=x.shape[-2:], mode="bilinear", align_corners=False
            ).chunk(2, 1)
            result.append(x * (1 + 0.5 * gain.tanh()) + 0.25 * bias)
        return result


class Top(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.up = conv(a, b)
        self.join = nn.Sequential(conv(b * 2, b), Mix(b))

    def forward(self, x, source):
        y = F.interpolate(self.up(source), scale_factor=2.0, mode="nearest")
        return self.join(torch.cat((x, y), 1))


class Bottom(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.down = nn.Sequential(conv(a, a, 3, 2, groups=a), conv(a, b))
        self.join = nn.Sequential(conv(b * 2, b), Mix(b), Mix(b))

    def forward(self, x, source):
        return self.join(torch.cat((x, self.down(source)), 1))


class FieldHead(nn.Module):
    def __init__(self, width, hidden, classes):
        super().__init__()
        self.attend = nn.Sequential(conv(width, hidden), Mix(hidden))
        self.box = nn.Sequential(conv(hidden, hidden, 3, groups=4), nn.Conv2d(hidden, 4 * K, 1))
        self.semantic = nn.Sequential(
            conv(hidden, hidden, 3, groups=4), nn.Conv2d(hidden, classes, 1)
        )
        # Start with small valid widths. -1 allows a cell just outside a tiny instance.
        nn.init.normal_(self.box[-1].weight, std=0.01)
        nn.init.normal_(self.semantic[-1].weight, std=0.01)
        nn.init.constant_(self.semantic[-1].bias, -5.0)
        with torch.no_grad():
            self.box[-1].bias.copy_((-0.55 * (torch.arange(K) - 3.5).abs()).repeat(4))

    def forward(self, x):
        z = self.attend(x)
        return self.semantic(z), self.box(z)


class FieldNet(nn.Module):
    def __init__(self, classes=80, classification=None):
        super().__init__()
        self.names_count = classes
        self.trunk = features_b1()
        if tuple(self.trunk.feature_info.reduction()) != S:
            raise RuntimeError("HGNetv2-B1 returned unexpected feature strides")
        if classification is not None:
            path = Path(classification)
            if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
                raise ValueError("Different ImageNet weights")
            raw = load_file(path)
            weights = {
                k.replace("stages.", "stages_", 1): v
                for k, v in raw.items()
                if not k.startswith("head.")
            }
            self.trunk.load_state_dict(weights, strict=True)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255)
        self.rgb = conv(48, 16)
        self.project = nn.ModuleList(
            nn.Sequential(conv(c + (16 if i == 0 else 0), w), Mix(w))
            for i, (c, w) in enumerate(zip(self.trunk.feature_info.channels(), W, strict=True))
        )
        self.exchange = Exchange()
        self.top = nn.ModuleList(Top(a, b) for a, b in zip(W[1:], W[:-1], strict=True))
        self.feedback = nn.ModuleList(Bottom(a, b) for a, b in zip(W[:-1], W[1:], strict=True))
        self.heads = nn.ModuleList(
            FieldHead(w, d, classes) for w, d in zip(W, (48, 96, 160, 192), strict=True)
        )

    def features(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.shape[2] % 32 or rgb.shape[3] % 32:
            raise ValueError("Expected NCHW with height and width divisible by 32")
        x = (rgb.float() - self.mean) / self.std
        low = F.avg_pool2d(x, 2)
        rgb_detail = self.rgb(
            F.pixel_unshuffle(x - F.interpolate(low, scale_factor=2.0, mode="nearest"), 4)
        )
        maps = list(self.trunk(x))
        maps[0] = torch.cat([maps[0], rgb_detail], 1)
        features = self.exchange([layer(m) for layer, m in zip(self.project, maps, strict=True)])
        for k in (2, 1, 0):
            features[k] = self.top[k](features[k], features[k + 1])
        for k in (1, 2, 3):
            features[k] = self.feedback[k - 1](features[k], features[k - 1])
        return features

    def forward(self, rgb):
        return [head(m) for head, m in zip(self.heads, self.features(rgb), strict=True)]
