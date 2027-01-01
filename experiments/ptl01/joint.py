"""A set decoder trained together with the dense VV Field detector.

The dense heads keep the release loss with several positives per object. Their POOL best
cells, thinned at a loose IoU, become QUERIES queries. The decoder compares them with each
other and samples the image maps around every box. It corrects the dense scores and boxes,
so before training it repeats the dense detector. Each object is matched to one query, and
the final rows need no suppression.

Two earlier versions are not kept. The first learned its own query scorer and lost objects
before the decoder. The second filled spare places with the most confident copies. Until
31 December 2026 the third one also trained on queries from the padding of the canvases.

Earlier decoders of the project were trained on top of a frozen detector. Here the losses
of the decoder also reach the neck and the backbone unless `detach` is set.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from volokitin_vision.detectors.field.v04.learn import flat, project
from volokitin_vision.detectors.field.v04.model import K, S, W

C, HEADS, POINTS, QUERIES, DEPTH = 192, 6, 4, 300, 3
POOL, THIN, EMPTY = 1000, 0.7, -12.0


def logit(x, eps=1e-4):
    x = x.clamp(eps, 1 - eps)
    return torch.log(x / (1 - x))


def corners(box):
    mid, half = box[..., :2], box[..., 2:] / 2
    return torch.cat([mid - half, mid + half], -1)


def overlaps(a, b):
    """IoU and GIoU of corner boxes that broadcast against each other."""
    both = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    hull = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    area = [(v[..., 2:] - v[..., :2]).clamp_min(0).prod(-1) for v in (a, b)]
    union = (area[0] + area[1] - both).clamp_min(1e-9)
    return both / union, both / union - 1 + union / hull.clamp_min(1e-9)


@torch.no_grad()
def queries(raw, geo, side, size=None, thin=THIN):
    """Cells, levels, dense logits and start boxes of the QUERIES queries of every image.

    The POOL best cells are thinned by class at a loose IoU. `size` holds (width, height) of a
    picture in the upper left corner, or (x0, y0, x1, y1) of a shifted one. The dense loss skips
    the padding, so its scores mean nothing and can be high. Without `size` they become queries.
    """
    n = [side // s for s in S]
    cells = [torch.arange(k * k, device=raw.device) for k in n]
    point = torch.cat([torch.stack([a % k, a // k], 1).float().add(0.5) * s for a, k, s in zip(cells, n, S, strict=True)])
    level = torch.cat([torch.full_like(a, i) for i, a in enumerate(cells)])
    best, name = raw.float().amax(-1).sigmoid(), raw.argmax(-1)
    if size is not None:
        low, high = size[:, None, :-2], size[:, None, -2:]
        inside = (point < high).all(-1) & ((point >= low).all(-1) if low.shape[-1] else True)
        best = best.masked_fill(~inside, 0.0)
    best, cell = best.topk(min(POOL, len(point)))
    name = name.gather(1, cell)
    step = point.new_tensor(S)[level[cell]][..., None]
    d = project(geo.gather(1, cell[..., None].expand(-1, -1, 4 * K)).float().reshape(*cell.shape, 4, K)) * step
    box = torch.cat([point[cell] - d[..., :2], point[cell] + d[..., 2:]], -1).clamp(0, side)
    # Fewer distinct boxes than places leave places over. They hold copies with a score near zero.
    group = name + 80 * torch.arange(len(raw), device=raw.device)[:, None]
    first = torch.zeros(cell.numel(), device=raw.device)
    first[batched_nms(box.flatten(0, 1), best.flatten(), group.flatten(), thin)] = 1.0
    alive = (first.view_as(best) > 0) & (best > 0)
    chosen = (best + alive).topk(QUERIES).indices
    alive = alive.gather(1, chosen)
    mine = box.gather(1, chosen[..., None].expand(-1, -1, 4))
    cell = cell.gather(1, chosen)
    low, high = mine[..., :2], mine[..., 2:]
    start = raw.gather(1, cell[..., None].expand(-1, -1, raw.shape[-1])).float().masked_fill(~alive[..., None], EMPTY)
    return cell, level[cell], start, torch.cat([(low + high) / 2, (high - low).clamp_min(1)], -1) / side


class Sampler(nn.Module):
    """Reads POINTS places per head and level. Offsets are measured in halves of the box."""

    def __init__(self):
        super().__init__()
        self.offset = nn.Linear(C, HEADS * len(S) * POINTS * 2)
        self.weight = nn.Linear(C, HEADS * len(S) * POINTS)
        self.out = nn.Linear(C, C)
        turn = torch.arange(HEADS) * 2 * math.pi / HEADS
        way = torch.stack([turn.cos(), turn.sin()], -1)
        way = way / way.abs().amax(-1, keepdim=True)
        far = (torch.arange(POINTS) + 1) / POINTS
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)
        with torch.no_grad():
            self.offset.bias.copy_((way[:, None, None] * far[None, None, :, None]).expand(-1, len(S), -1, -1).flatten())

    def forward(self, q, box, maps):
        b, n, _ = q.shape
        shift = self.offset(q).float().reshape(b, n, HEADS, len(S) * POINTS, 2)
        place = box[:, :, None, None, :2] + shift * box[:, :, None, None, 2:] / 2
        grid = (2 * place - 1).transpose(1, 2).flatten(0, 1).split(POINTS, 2)
        read = [F.grid_sample(m, g.to(m.dtype), padding_mode="zeros", align_corners=False)
                for m, g in zip(maps, grid, strict=True)]
        share = self.weight(q).reshape(b, n, HEADS, -1).softmax(-1).transpose(1, 2).flatten(0, 1)
        y = (torch.cat(read, -1) * share[:, None]).sum(-1)
        return self.out(y.reshape(b, C, n).transpose(1, 2))


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qk, self.v, self.mix = nn.Linear(C, 2 * C), nn.Linear(C, C), nn.Linear(C, C)
        self.look = Sampler()
        self.ff = nn.Sequential(nn.Linear(C, 4 * C), nn.SiLU(), nn.Linear(4 * C, C))
        self.norm = nn.ModuleList(nn.LayerNorm(C) for _ in range(3))

    def forward(self, x, place, box, maps, bias):
        b, n, _ = x.shape
        q, k = self.qk(x + place).reshape(b, n, 2, HEADS, -1).permute(2, 0, 3, 1, 4).unbind()
        v = self.v(x).reshape(b, n, HEADS, -1).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias).transpose(1, 2).reshape(b, n, C)
        x = self.norm[0](x + self.mix(y))
        x = self.norm[1](x + self.look(x + place, box, maps))
        return self.norm[2](x + self.ff(x))


class Joint(nn.Module):
    def __init__(self, base, classes=80, detach=False):
        super().__init__()
        self.base, self.detach = base, detach
        hidden = [head.semantic[-1].in_channels for head in base.heads]
        self.read = nn.ModuleList(nn.Linear(h, C) for h in hidden)
        self.maps = nn.ModuleList(nn.Sequential(nn.Conv2d(w, C, 1), nn.GroupNorm(HEADS, C)) for w in W)
        self.place = nn.Sequential(nn.Linear(4, 2 * C), nn.SiLU(), nn.Linear(2 * C, C))
        self.told = nn.Linear(classes, C)
        self.bias = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, HEADS * DEPTH))
        self.start = nn.LayerNorm(C)
        self.layers = nn.ModuleList(Layer() for _ in range(DEPTH))
        self.score = nn.ModuleList(nn.Linear(C, classes) for _ in range(DEPTH))
        self.move = nn.ModuleList(nn.Sequential(nn.Linear(C, C), nn.SiLU(), nn.Linear(C, 4)) for _ in range(DEPTH))
        for score, move in zip(self.score, self.move, strict=True):
            for last in (score, move[-1]):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def new(self):
        """Parameters that the dense detector does not have."""
        return [p for k, p in self.named_parameters() if not k.startswith("base.")]

    def relation(self, start, box):
        """Attention bias from overlap, class and score order of the start queries. Empty places are hidden."""
        top, name = start.max(-1)
        iou = overlaps(corners(box)[:, :, None], corners(box)[:, None])[0]
        same = (name[:, :, None] == name[:, None]).float()
        lead = (top[:, None] - top[:, :, None]).clamp(-4, 4) / 4
        bias = self.bias(torch.stack([iou, iou * same, same, lead], -1)).permute(0, 3, 1, 2)
        return bias.masked_fill((top <= EMPTY)[:, None, None], -1e4)

    def forward(self, rgb, size=None):
        """Dense outputs, then scores and boxes of the queries before and after every layer.

        `size` is the place of the picture inside every canvas, see `queries`.
        """
        side = rgb.shape[-1]
        found = self.base.features(rgb)
        inner = [head.attend(m) for head, m in zip(self.base.heads, found, strict=True)]
        dense = [(head.semantic(v), head.box(v)) for head, v in zip(self.base.heads, inner, strict=True)]
        if self.detach:
            found, inner = [m.detach() for m in found], [v.detach() for v in inner]
        cell, level, start, box = queries(*flat(dense), side, size)
        take = cell[..., None]
        widest = max(m.in_features for m in self.read)
        inner = torch.cat([F.pad(v.flatten(2).transpose(1, 2), (0, widest - v.shape[1])) for v in inner], 1)
        inner = inner.gather(1, take.expand(-1, -1, widest))
        x = sum(m(inner[..., : m.in_features]) * (level == i)[..., None] for i, m in enumerate(self.read))
        x = self.start(x + self.told(start.sigmoid()))
        bias = self.relation(start, box).chunk(DEPTH, 1)
        maps = [m(v) for m, v in zip(self.maps, found, strict=True)]
        maps = [m.reshape(len(rgb) * HEADS, C // HEADS, *m.shape[2:]) for m in maps]
        out = [(start, box)]
        for layer, score, move, extra in zip(self.layers, self.score, self.move, bias, strict=True):
            x = layer(x, self.place(logit(box)), box, maps, extra)
            box = (logit(box) + move(x).float()).sigmoid()
            out.append((start + score(x).float(), box))
            box = box.detach()
        return dense, out


def match(out, labels, side):
    """One query per object for every output. Returns lists of (image, query, object) indices."""
    from scipy.optimize import linear_sum_assignment

    jobs, sizes = [], [len(t) for t in labels]
    with torch.no_grad():
        for raw, box in out:
            for i, t in enumerate(labels):
                if not len(t):
                    continue
                p = raw[i][:, t[:, 0].long()].sigmoid()
                gain = 0.25 * (1 - p).square() * -(p + 1e-8).log() - 0.75 * p.square() * -(1 - p + 1e-8).log()
                want = t[:, 1:5] / side
                mid = torch.cat([(want[:, :2] + want[:, 2:]) / 2, want[:, 2:] - want[:, :2]], -1)
                wide = (box[i][:, None] - mid[None]).abs().sum(-1)
                jobs.append((2 * gain + 5 * wide - 2 * overlaps(corners(box[i])[:, None], want[None])[1]).flatten())
        cost = torch.cat(jobs).float().cpu().numpy() if jobs else None
    found, at = [], 0
    for raw, _ in out:
        rows = []
        for i, n in enumerate(sizes):
            if n:
                size = raw.shape[1] * n
                q, k = linear_sum_assignment(cost[at : at + size].reshape(-1, n))
                rows += [(i, a, b) for a, b in zip(q.tolist(), k.tolist(), strict=True)]
                at += size
        found.append(torch.tensor(rows, dtype=torch.long, device=raw.device).reshape(-1, 3))
    return found


def loss(out, y, side):
    """Class and box loss of every output. `y` is the padded annotation matrix of the canvases."""
    rows = y[:, 1:]
    labels = [r[r[:, 5] == 1] for r in rows]
    hidden = [r[r[:, 5] == 2] for r in rows]
    norm = max(1, sum(map(len, labels)))
    total, parts = 0.0, []
    for (raw, box), pick in zip(out, match(out, labels, side), strict=True):
        image, query, item = pick.unbind(1)
        target, weight = torch.zeros_like(raw), raw.detach().sigmoid().pow(1.5)
        with torch.no_grad():
            # Queries inside a crowd or an uncertain box are neither right nor wrong for that class.
            for i, t in enumerate(hidden):
                if len(t):
                    b, low, high = corners(box[i]) * side, t[None, :, 1:3], t[None, :, 3:5]
                    both = (torch.minimum(b[:, None, 2:], high) - torch.maximum(b[:, None, :2], low)).clamp_min(0).prod(-1)
                    inside = both / (b[:, 2:] - b[:, :2]).clamp_min(1e-6).prod(-1)[:, None] > 0.5
                    q, j = inside.nonzero(as_tuple=True)
                    weight[i, q, t[j, 0].long()] = 0
        regression = raw.sum() * 0
        if len(pick):
            mine = box[image, query]
            truth = torch.stack([labels[i][j] for i, j in zip(image.tolist(), item.tolist(), strict=True)])
            want = truth[:, 1:5] / side
            iou, giou = overlaps(corners(mine), want)
            mid = torch.cat([(want[:, :2] + want[:, 2:]) / 2, want[:, 2:] - want[:, :2]], -1)
            regression = (5 * (mine - mid).abs().sum(-1) + 2 * (1 - giou)).sum() / norm
            cls = truth[:, 0].long()
            target[image, query, cls] = iou.detach().clamp(0, 1).pow(1.5).to(target.dtype)
            weight[image, query, cls] = 1
        classes = (F.binary_cross_entropy_with_logits(raw, target, reduction="none") * weight).sum() / norm
        total = total + classes + regression
        parts.append((float(classes.detach()), float(regression.detach())))
    return total, parts


@torch.no_grad()
def decode(out, side, cap=100):
    """Rows of x0, y0, x1, y1, class, score in canvas pixels. No suppression."""
    raw, box = out[-1]
    p, index = raw.sigmoid().flatten(1).topk(cap)
    c = raw.shape[-1]
    rows = corners(box).gather(1, (index // c)[..., None].expand(-1, -1, 4)) * side
    return torch.cat([rows, (index % c)[..., None].float(), p[..., None]], -1)
