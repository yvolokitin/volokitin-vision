"""PTL02-X3: a frozen detector teaches feature maps, not boxes or scores.

D-FINE-L runs on the same augmented canvas as the student. Its hybrid-encoder maps at strides
8, 16 and 32 are the targets for the student maps that feed the heads. A 1 x 1 convolution per
level translates widths. These convolutions exist only while training.

cost = 1 - Pearson correlation of each channel over all positions of the batch, averaged
"""

import torch
from torch import nn

from volokitin_vision.detectors.field.v04.model import W

from . import lab

LEVELS = (1, 2, 3)


class Teacher(nn.Module):
    """Encoder maps of D-FINE-L. The decoder never runs."""

    def __init__(self, device="xpu", dtype=torch.float16):
        super().__init__()
        from transformers import DFineForObjectDetection

        net = DFineForObjectDetection.from_pretrained(lab.DATA / "dl" / "dfine-large", use_safetensors=True).model
        self.backbone, self.project, self.encoder = net.backbone, net.encoder_input_proj, net.encoder
        self.dtype = dtype
        self.eval().requires_grad_(False).to(device, dtype)

    @torch.no_grad()
    def forward(self, pixels):
        """`pixels` are RGB values from 0 to 255, NCHW."""
        x = (pixels / 255).to(self.dtype)
        mask = torch.ones(x.shape[0], *x.shape[-2:], device=x.device)
        maps = [layer(m) for layer, (m, _) in zip(self.project, self.backbone(x, mask), strict=True)]
        return [m.float() for m in self.encoder(maps).last_hidden_state]


def adapters(width=256):
    return nn.ModuleList(nn.Conv2d(W[k], width, 1, bias=False) for k in LEVELS)


def cost(maps, layers, target):
    """Mean over levels of 1 - r. A linear rescaling of either side changes nothing."""
    out = 0
    for k, layer, t in zip(LEVELS, layers, target, strict=True):
        s = layer(maps[k].float()).transpose(0, 1).flatten(1)
        t = t.transpose(0, 1).flatten(1)
        s, t = s - s.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
        r = (s * t).sum(1) / (s.square().sum(1) * t.square().sum(1)).clamp_min(1e-12).sqrt()
        out = out + (1 - r).mean() / len(LEVELS)
    return out


def share(value, maps):
    """Norm of a loss gradient at the student maps that have a teacher."""
    grads = torch.autograd.grad(value, [maps[k] for k in LEVELS], retain_graph=True)
    return float(torch.stack([g.float().square().sum() for g in grads]).sum().sqrt())
