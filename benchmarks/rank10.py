"""Frozen Pilot 09 features, paired ranking heads, and a horizontal flip control."""
from __future__ import annotations

import hashlib
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import detail09_net as net
from .detail09 import _identity, _pixels, restore

METHODS = ("baseline", "binary", "quality", "mirror", "agreement", "fusion")
PHASES = ((0, 0), (2, 0), (0, 2), (2, 2))
FORMAT = "vv-rank10/1"
INPUTS = 11
SEED = 42
STEPS = 600


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def frozen(path, train):
    model, cfg = restore(path)
    if cfg["overfit"] or cfg["variant"] != "detail" or cfg["train_sha256"] != _identity(train):
        raise ValueError("Expected a detail checkpoint for this complete training split")
    return model.requires_grad_(False)


def batches(pixels):
    patches = net.patches(pixels)
    while part := list(islice(patches, 4)):
        origins, arrays = zip(*part)
        yield origins, torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)


def features(raw):
    """Local features of an individual cell, independent of labels and frame ID."""
    score = raw[:, :1]
    bounded = net.geometry(raw[:, 1:])
    offsets, scales = bounded.split(2, 1)
    prob = score.sigmoid()
    local = [score, offsets.abs(), scales, scales[:, :1] - scales[:, 1:]]
    for size in (3, 7):
        mean = F.avg_pool2d(prob, size, stride=1, padding=size//2)
        peak = F.max_pool2d(prob, size, stride=1, padding=size//2)
        local.extend((mean, peak-prob))
    return torch.cat([*local, prob], 1).permute(0, 2, 3, 1)


def cell_boxes(geom, anchor):
    """Boxes relative to each cell center, in pixels. Last dimension is xyxy."""
    center = geom[..., :2] * net.STRIDE
    half = .5 * geom.new_tensor(anchor) * geom[..., 2:].exp()
    return torch.cat((center-half, center+half), -1)


def overlaps(a, b):
    """IoU for broadcastable xyxy tensors. Empty or collapsed boxes have zero IoU."""
    def area(delta):
        return delta.clamp_min(0).prod(-1)
    lower = torch.maximum(a[..., :2], b[..., :2])
    upper = torch.minimum(a[..., 2:], b[..., 2:])
    inter = area(upper - lower)
    total = area(a[..., 2:]-a[..., :2]) + area(b[..., 2:]-b[..., :2])
    return inter / (total-inter).clamp_min(1e-12)


def shift(pixels, truth, dx, dy):
    """Translate train pixels right and down without wrapping at image edges."""
    height, width = pixels.shape[:2]
    if not (0 <= dx < width and 0 <= dy < height):
        raise ValueError("Invalid training translation")
    image = np.full_like(pixels, 128)
    image[dy:, dx:] = pixels[:height-dy, :width-dx]
    boxes = truth + truth.new_tensor([dx, dy, dx, dy])
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    return image, boxes[(boxes[:, 2:] > boxes[:, :2]).all(1)]


def training_cells(raw, origins, width, height, anchor, truth):
    """Sample hard candidates, a fixed background grid, and train-only neighborhoods."""
    margin = net.HALO // net.STRIDE
    n = net.CORE // net.STRIDE
    pos = (torch.arange(n) + .5) * net.STRIDE
    y, x = torch.meshgrid(pos, pos, indexing="ij")
    coords = torch.stack((x, y), -1)
    centers = (truth[:, :2] + truth[:, 2:]) * .5
    volume = features(raw)
    geom = net.geometry(raw[:, 1:]).permute(0, 2, 3, 1)
    for k, (left, top, _, _) in enumerate(origins):
        start = coords.new_tensor([left, top])
        valid = ((x+left-net.STRIDE/2 < width) & (y+top-net.STRIDE/2 < height))
        scores = raw[k, 0, margin:-margin, margin:-margin]
        peak = scores.masked_fill(~valid, -torch.inf).flatten().topk(net.PER_TILE).indices
        keep = torch.zeros_like(valid)
        keep.view(-1)[peak] = True
        keep[::8, ::8] = True
        for i, j in ((centers-start)/net.STRIDE).floor().long().tolist():
            if -3 <= i < n+3 and -3 <= j < n+3:
                keep[max(0, j-3):j+4, max(0, i-3):i+4] = True
        v, u = (keep & valid).nonzero(as_tuple=True)
        origins_xy = coords[v, u] + start
        v, u = v+margin, u+margin
        boxes = cell_boxes(geom[k, v, u], anchor) + origins_xy.repeat(1, 2)
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        quality = overlaps(boxes[:, None], truth).amax(1) if len(truth) else torch.zeros(len(v))
        yield volume[k, v, u], quality


@torch.no_grad()
def training_table(model, train):
    values, quality = [], []
    for frame in train:
        pixels = _pixels(frame)
        truth = torch.tensor([b for _, b in frame.boxes], dtype=torch.float32).reshape(-1, 4)
        for dx, dy in PHASES:
            image, labels = shift(pixels, truth, dx, dy)
            for origins, batch in batches(image):
                for x, q in training_cells(model(batch), origins, frame.width, frame.height,
                                           model.anchor, labels):
                    values.append(x)
                    quality.append(q)
        print(f"Training frame {frame.image_id}", flush=True)
    return torch.cat(values), torch.cat(quality)


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.zeros(INPUTS))
        self.register_buffer("std", torch.ones(INPUTS))
        self.head = nn.Sequential(nn.Linear(INPUTS, 24), nn.SiLU(), nn.Linear(24, 1))

    def forward(self, x):
        return self.head(((x-self.mean)/self.std).clamp(-8, 8)).squeeze(-1)


def fit_pair(features, quality, steps=STEPS):
    """Only the positive target differs. Both heads see identical batches and initialization."""
    positive = torch.where(quality >= .5)[0]
    other = torch.where(quality < .5)[0]
    if not len(positive) or not len(other) or steps < 1:
        raise ValueError("Need positive and negative training cells and at least one update")
    if (not torch.isfinite(features).all() or not torch.isfinite(quality).all()
            or quality.min() < 0 or quality.max() > 1):
        raise ValueError("Invalid training features or overlap")
    generator = torch.Generator().manual_seed(SEED)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        binary = Ranker()
        soft = Ranker()
    binary.mean.copy_(features.mean(0))
    binary.std.copy_(features.std(0).clamp_min(.001))
    soft.load_state_dict(binary.state_dict())
    optimizer = torch.optim.AdamW([*binary.parameters(), *soft.parameters()], lr=.003)
    history = []
    for step in range(steps):
        ids = torch.cat((positive[torch.randint(len(positive), (32,), generator=generator)],
                         other[torch.randint(len(other), (480,), generator=generator)]))
        batch, iou = features[ids], quality[ids]
        same = (iou >= .5).float()
        hard_loss = F.binary_cross_entropy_with_logits(binary(batch), same)
        soft_loss = F.binary_cross_entropy_with_logits(soft(batch), same*iou)
        optimizer.zero_grad(set_to_none=True)
        loss = hard_loss + soft_loss
        if not torch.isfinite(loss):
            raise ValueError("Invalid optimization loss")
        loss.backward()
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            history.append([step+1, hard_loss.item(), soft_loss.item()])
    return {"binary": binary.eval(), "quality": soft.eval()}, history


def train_heads(checkpoint, train, output):
    model = frozen(checkpoint, train)
    x, quality = training_table(model, train)
    heads, history = fit_pair(x, quality)
    spec = dict(format=FORMAT, detector_sha256=sha(checkpoint), train_sha256=_identity(train),
                seed=SEED, steps=STEPS, phases=PHASES, cells=len(x), positives=int((quality >= .5).sum()),
                history=history)
    with output.open("xb") as file:
        torch.save(dict(**spec, heads={key: head.state_dict() for key, head in heads.items()}), file)
    return spec


def load_heads(path, checkpoint, train):
    data = torch.load(path, weights_only=True, map_location="cpu")
    if (data["format"] != FORMAT or data["train_sha256"] != _identity(train)
            or data.get("seed") != SEED or data.get("steps") != STEPS or data.get("phases") != PHASES
            or data["detector_sha256"] != sha(checkpoint) or set(data["heads"]) != {"binary", "quality"}):
        raise ValueError("Wrong detector, training set or schedule for ranking heads")
    heads = {}
    for key, weights in data["heads"].items():
        head = Ranker()
        head.load_state_dict(weights, strict=True)
        if (head.std <= 0).any() or any(not t.isfinite().all() for t in head.state_dict().values()):
            raise ValueError("Invalid head weights")
        heads[key] = head.eval()
    return heads


def unmirror(raw):
    """Align the horizontally flipped patch. Odd tanh preserves offset sign."""
    aligned = raw.flip(-1)
    aligned[:, 1].neg_()
    return aligned


def _rescore(raw, score):
    # Zero agreement is deliberately absent. _decode skips such candidates.
    return torch.cat((torch.logit(score.clamp(max=1.-1e-7))[:, None], raw[:, 1:]), dim=1)


def paired_views(raw, flipped, anchor):
    aligned = unmirror(flipped)
    prob = (raw[:, 0].sigmoid() * aligned[:, 0].sigmoid()).sqrt()
    g1, g2 = (net.geometry(x[:, 1:]).permute(0, 2, 3, 1) for x in (raw, aligned))
    quality = overlaps(cell_boxes(g1, anchor), cell_boxes(g2, anchor)).clamp(0, 1)
    score = prob * quality
    limits = raw.new_tensor((1.5, 1.5, net.LIMIT, net.LIMIT))
    normalized = ((g1+g2)*.5 / limits).clamp(-1.+1e-7, 1.-1e-7)
    midpoint = (limits * normalized.atanh()).permute(0, 3, 1, 2)
    fused = torch.cat((raw[:, :1], midpoint), dim=1)
    return {"mirror": _rescore(raw, prob), "agreement": _rescore(raw, score),
            "fusion": _rescore(fused, score)}


@torch.inference_mode()
def predict(model, heads, pixels):
    """Shared execution for diagnostics only. No annotations or group IDs as inputs."""
    if model.training or any(h.training for h in heads.values()):
        raise ValueError("Inference requires eval mode")
    height, width = pixels.shape[:2]
    candidates = {key: [] for key in METHODS}
    begin = 0
    for origins, batch in batches(pixels):
        raw = model(batch)
        x = features(raw)
        outputs = {"baseline": raw}
        for key in ("binary", "quality"):
            estimate = heads[key](x).sigmoid()
            outputs[key] = _rescore(raw, (raw[:, 0].sigmoid()*estimate).sqrt())
        outputs.update(paired_views(raw, model(batch.flip(-1)), model.anchor))
        for key, tensor in outputs.items():
            candidates[key].extend(net._decode(tensor, origins, begin, width, height, model.anchor))
        begin += len(origins)
    return {key: net.nms(items, .5)[:net.MAX_BOXES] for key, items in candidates.items()}
