"""An experimental multiclass detector operating in source pixels.

An appearance stream takes 2x2 means, a second stream takes the four
signed residuals within each block. All steps are relative to the original
image. Only one batch of blocks needs dense activations during inference.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

STRIDE = 4
CORE = 384
HALO = 40
PRIOR = (16., 24.)
MODES = ("appearance", "detail")


def _block(c, n, kernel=3, dilation=1):
    return nn.Sequential(nn.Conv2d(c, n, kernel, dilation=dilation, padding=kernel//2*dilation, bias=False),
                         nn.BatchNorm2d(n), nn.SiLU())


class SpatialNet(nn.Module):
    """The control uses the same convolutions with replicated block means."""

    def __init__(self, classes, mode="detail"):
        super().__init__()
        if type(classes) is not int or classes < 1 or mode not in MODES:
            raise ValueError("Invalid spatial head")
        self.classes = classes
        self.mode = mode
        self.appearance = _block(12, 32)
        self.subpixels = nn.Sequential(_block(48, 16, 1), _block(16, 32))
        self.trunk = nn.Sequential(_block(32, 32), _block(32, 32, dilation=2),
                                   _block(32, 32), _block(32, 32))
        self.regressor = nn.Sequential(_block(32, 32), nn.Conv2d(32, 4, 1))
        self.classifier = nn.Sequential(_block(32, 32), nn.Conv2d(32, classes, 1))
        nn.init.constant_(self.classifier[-1].bias, -4.)
        nn.init.zeros_(self.regressor[-1].bias)

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3 or any(s % STRIDE for s in rgb.shape[2:]):
            raise ValueError("Supply NCHW RGB with sides divisible by four")
        x = (rgb.float()-127.5)/64
        low = F.avg_pool2d(x, 2)
        replicated = F.interpolate(low, scale_factor=2., mode="nearest")
        signal = x-replicated if self.mode == "detail" else replicated
        z = self.appearance(F.pixel_unshuffle(low, 2)) + self.subpixels(F.pixel_unshuffle(signal, 4))
        z = self.trunk(z)
        return self.classifier(z), self.regressor(z)


def encode(boxes, ignored, side, classes, margin, *, observed=None):
    """Assign one object per cell and ignore known void and padded background.

    Targets are center heatmaps, offsets from cell center, log dimensions,
    and one supervision mask. Neighboring assignments resolve colliding centers.
    """
    if side % STRIDE or margin % STRIDE or margin < 0 or side <= 2*margin:
        raise ValueError("Invalid crop alignment")
    n, m = side//STRIDE, margin//STRIDE
    target = np.zeros((classes+5, n, n), dtype=np.float32)
    centers = (np.arange(n)+.5)*STRIDE
    a, b, c, d = (0, 0, side, side) if observed is None else observed
    target[-1] = ((centers[:, None] >= max(b, margin)) & (centers[:, None] < min(d, side-margin))
                  & (centers[None, :] >= max(a, margin)) & (centers[None, :] < min(c, side-margin)))
    for l, t, r, bottom in ignored:
        i, j = max(math.floor(l/STRIDE), 0), max(math.floor(t/STRIDE), 0)
        if r > 0 and bottom > 0:
            target[-1, j:math.ceil(bottom/STRIDE), i:math.ceil(r/STRIDE)] = 0

    objects = []
    for k, (l, t, r, bottom) in boxes:
        x, y = (l+r)/(2*STRIDE), (t+bottom)/(2*STRIDE)
        if not (0 <= k < classes and l < r and t < bottom and all(map(math.isfinite, (l, t, r, bottom)))):
            raise ValueError("Invalid class or box")
        if m <= x < n-m and m <= y < n-m:
            objects.append((x, y, k, r-l, bottom-t))

    used = set()
    primary = {(int(x), int(y)) for x, y, *_ in objects}
    for x, y, k, w, h in sorted(objects):
        i, j = int(x), int(y)
        if (i, j) in used:
            possible = [((u+.5-x)**2+(v+.5-y)**2, u, v)
                        for u in range(max(m, i-2), min(n-m, i+3))
                        for v in range(max(m, j-2), min(n-m, j+3))
                        if (u, v) not in primary and (u, v) not in used]
            if not possible:
                raise ValueError("Coincident centers exceed the spatial head's capacity")
            _, i, j = min(possible)
        used.add((i, j))
        radius = min(8, int(.25*min(w, h)/STRIDE))
        if radius:
            dx = np.arange(max(0, i-radius), min(n, i+radius+1))
            dy = np.arange(max(0, j-radius), min(n, j+radius+1))
            weight = np.exp(-((dy[:, None]-j)**2+(dx[None, :]-i)**2)/(2*(.5*radius)**2))
            band = target[k, dy[0]:dy[-1]+1, dx[0]:dx[-1]+1]
            np.maximum(band, weight, out=band)
        target[k, j, i] = 1.
        target[classes:, j, i] = (x-i-.5, y-j-.5, math.log(w/PRIOR[0]), math.log(h/PRIOR[1]), 1.)
    return target


def objective(output, target):
    """Focal center loss with a soft neighborhood and robust geometry loss."""
    logits, geometry = output
    centers, boxes, mask = target[:, :-5], target[:, -5:-1], target[:, -1]
    if centers.shape != logits.shape or boxes.shape != geometry.shape:
        raise ValueError("Target and output geometry differ")
    positive = centers.eq(1.)
    signed = torch.where(positive, -logits, logits)
    terms = F.softplus(signed)*signed.sigmoid().square()
    weights = torch.where(positive, 1., (1.-centers)**4)
    cls = (terms*weights*mask[:, None]).sum()
    loc = F.smooth_l1_loss(geometry, boxes, beta=.25, reduction="none")
    reg = (loc.sum(1)*positive.any(1)).sum()
    return (cls+reg)/positive.sum().clamp(min=1)


def decode(output, valid_sizes, limit=100):
    """Return local class, score, center and size for each candidate in a batch."""
    logits, geometry = output
    if type(limit) is not int or limit < 1:
        raise ValueError("Invalid candidate budget")
    m = HALO//STRIDE
    logits, geometry = (value[:, :, m:-m, m:-m] for value in (logits, geometry))
    n, classes, height, width = logits.shape
    if width*STRIDE != CORE or height*STRIDE != CORE or len(valid_sizes) != n:
        raise ValueError("Expected fixed-size spatial blocks")
    sizes = logits.new_tensor(valid_sizes)
    axis = torch.arange(width, device=logits.device)*STRIDE
    valid = (axis[None, :, None] < sizes[:, 1, None, None]) & (axis[None, None, :] < sizes[:, 0, None, None])
    scores = logits.masked_fill(~valid[:, None], -torch.inf)
    peaks = scores == F.max_pool2d(scores, 3, 1, 1)
    values, idx = scores.masked_fill(~peaks, -torch.inf).flatten(1).topk(min(limit, classes*height*width))
    cell = idx % (height*width)
    boxes = geometry.flatten(2).gather(2, cell[:, None].expand(-1, 4, -1))
    center = (torch.stack((cell % width, cell // width), dim=1) + .5 + boxes[:, :2].clamp(-2.5, 2.5))*STRIDE
    extent = boxes[:, 2:].clamp(-6, 6).exp()*boxes.new_tensor(PRIOR)[None, :, None]
    return torch.cat(((idx//(height*width))[:, None], values.sigmoid()[:, None], center, extent), 1).transpose(1, 2)
