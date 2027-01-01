"""Short paired continuation of the v0.4.0 graph with and without a detector teacher.

Both arms see identical canvases, targets, order, learning rate and step count.
The teacher runs once per source image. Its boxes follow the same crop and flip as
the labels. In the teacher arm the classification targets of the strongest student
pairs change; the box loss and every other term stay equal to the release loss.

target = teacher probability of that class * IoU(student box, teacher box)

An unassigned pair normally has target 0. A pair assigned to a label normally has
0.2 + 0.8 IoU; it moves halfway to the teacher target. Student boxes are detached.
"""

import copy
import math
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from volokitin_vision.detectors.field.v04.learn import MAX_BOXES, assign, flat, project
from volokitin_vision.detectors.field.v04.model import K, S

from .splits import image_path, labels

SIDE = 640
TEACHER = 100


def annotations():
    """Boxes per image as [class index, x0, y0, x1, y1, crowd]."""
    data = labels("train2017")
    index = {c: i for i, c in enumerate(sorted(c["id"] for c in data["categories"]))}
    out = {im["id"]: [] for im in data["images"]}
    for a in data["annotations"]:
        x, y, w, h = a["bbox"]
        if w > 0 and h > 0:
            out[a["image_id"]].append((index[a["category_id"]], x, y, x + w, y + h, a["iscrowd"]))
    return {k: np.array(v, np.float32).reshape(-1, 6) for k, v in out.items()}


def cuts(rows, lo=0.3, hi=0.7):
    """Score threshold per class so that pseudo labels are as frequent as COCO labels.

    COCO states that unlabeled2017 follows the class distribution of the labeled images,
    so the count per image is known without looking at any validation label.
    """
    data = labels("train2017")
    index = {c: i for i, c in enumerate(sorted(c["id"] for c in data["categories"]))}
    want = np.zeros(len(index))
    for a in data["annotations"]:
        want[index[a["category_id"]]] += not a["iscrowd"]
    want = want / len(data["images"]) * len(rows)
    flat = rows.reshape(-1, 6)
    out = np.empty(len(index), np.float32)
    for c in range(len(index)):
        score = np.sort(flat[flat[:, 0] == c, 5])[::-1]
        out[c] = score[min(len(score) - 1, round(want[c]))] if len(score) else hi
    return out.clip(lo, hi)


def pseudo(rows, cut, twin=0.8, near=0.4):
    """Teacher rows of one image as labels. Scores from half the cut up to the cut are ignored.

    An uncertain box beside a label is a duplicate. It is dropped, because an ignored
    region there would switch off the negatives that keep duplicates low.
    """
    rows = rows[rows[:, 5] >= 0.5 * cut[rows[:, 0].astype(int)]]
    rows = rows[np.argsort(-rows[:, 5], kind="stable")]
    lo, hi = rows[:, None, 1:3], rows[:, None, 3:5]
    both = (np.minimum(hi, hi.swapaxes(0, 1)) - np.maximum(lo, lo.swapaxes(0, 1))).clip(0).prod(-1)
    area = (rows[:, 3:5] - rows[:, 1:3]).clip(0).prod(1)
    iou = both / np.maximum(area[:, None] + area[None] - both, 1e-9)
    unsure = rows[:, 5] < cut[rows[:, 0].astype(int)]
    keep = []
    for i in np.argsort(unsure, kind="stable"):
        if area[i] > 0 and not (iou[i, keep] > (near if unsure[i] else twin)).any():
            keep.append(i)
    return np.column_stack([rows[keep, :5], unsure[keep]]).astype(np.float32).reshape(-1, 6)


def view(rgb, rng):
    """Random zoom, partial stretch, crop, flip and color. Returns pixels and the box map."""
    w, h = rgb.size
    base = SIDE / max(w, h)
    stretch = min(1.5, math.sqrt(max(w, h) / min(w, h))) ** rng.random()
    sx, sy = (base, base * stretch) if w >= h else (base * stretch, base)
    zoom = 2 ** rng.uniform(-0.6, 0.6)
    sx, sy = sx * zoom, sy * zoom
    # Free space is split at random; a larger canvas is cropped at random.
    ox = rng.uniform(min(0, SIDE - w * sx), max(0, SIDE - w * sx) if zoom < 1 else 0)
    oy = rng.uniform(min(0, SIDE - h * sy), max(0, SIDE - h * sy) if zoom < 1 else 0)
    im = rgb.transform(
        (SIDE, SIDE),
        Image.Transform.EXTENT,
        (-ox / sx, -oy / sy, (SIDE - ox) / sx, (SIDE - oy) / sy),
        Image.Resampling.BILINEAR,
        fillcolor=(114, 114, 114),
    )
    flip = rng.random() < 0.5
    if flip:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.7:
        gain = [(rng.uniform(0.83, 1.17), rng.uniform(-14, 14)) for _ in range(3)]
        im = im.point([min(255, max(0, round(i * a + b))) for a, b in gain for i in range(256)])
    x0, y0, x1, y1 = max(0, ox), max(0, oy), min(SIDE, ox + w * sx), min(SIDE, oy + h * sy)

    def move(box):
        out = box * np.array([sx, sy, sx, sy]) + np.array([ox, oy, ox, oy])
        full = (out[:, 2:] - out[:, :2]).prod(1)
        out = np.clip(out, [x0, y0, x0, y0], [x1, y1, x1, y1])
        seen = np.clip(out[:, 2:] - out[:, :2], 0, None).prod(1) / np.maximum(full, 1e-9)
        if flip:
            out[:, [0, 2]] = SIDE - out[:, [2, 0]]
        return out, seen

    valid = (SIDE - x1, y0, SIDE - x0, y1) if flip else (x0, y0, x1, y1)
    return np.asarray(im), move, valid


def example(key, boxes, teacher, seed, name="fit", whole=False):
    """One canvas, its release targets and up to TEACHER transformed teacher boxes.

    `whole` adds the padded annotation matrix the targets were made from.
    """
    rng = random.Random(seed)
    with Image.open(image_path(name, key)) as im:
        rgb = im.convert("RGB")
    pixels, move, valid = view(rgb, rng)
    y = np.zeros((MAX_BOXES + 1, 6), np.float32)
    y[0, 1:5] = valid
    out, seen = move(boxes[:, 1:5].astype(float))
    size = out[:, 2:] - out[:, :2]
    alive = (size > 0.5).all(1)
    ignore = (boxes[:, 5] == 1) | (size.min(1) < 2) | (seen < 0.25)
    rows = np.column_stack([boxes[:, 0], out, np.where(ignore, 2, 1)])[alive][:MAX_BOXES]
    y[1 : len(rows) + 1] = rows
    t = np.zeros((TEACHER, 6), np.float32)
    if teacher is not None:
        out, seen = move(teacher[:, 1:5].astype(float))
        good = (seen >= 0.5) & ((out[:, 2:] - out[:, :2]) > 1).all(1)
        rows = np.column_stack([out, teacher[:, 0], teacher[:, 5]])[good][:TEACHER]
        t[: len(rows)] = rows
    mask, pos = assign(y, SIDE)
    return (pixels, mask, pos, t, y) if whole else (pixels, mask, pos, t)


def collate(parts):
    pixels, mask, pos, teacher, *whole = zip(*parts, strict=True)
    size = max(32, ((max(map(len, pos)) + 31) // 32) * 32)
    rows = np.zeros((len(pos), size, 8), np.float32)
    for i, p in enumerate(pos):
        rows[i, : len(p)] = p
    return [torch.from_numpy(np.stack(a)) for a in (pixels, mask, rows, teacher, *whole)]


def stream(ids, boxes, teacher, batch, steps, seed, workers=10, ahead=6, first=0, extra=(), whole=False, rank=0, world=1):
    """Deterministic batches from step `first`. A view depends on the seed and position alone.

    Images whose number is in `extra` are read from the split of that name. With several
    processes each one receives its own slice of the same global order.
    """
    order = []
    epoch = 0
    while len(order) < batch * steps * world:
        part = list(ids)
        random.Random(seed * 1000 + epoch).shuffle(part)
        order += part
        epoch += 1

    def make(step):
        start = (step * world + rank) * batch
        keys = order[start : start + batch]
        return collate(
            [
                example(k, boxes[k], None if teacher is None else teacher[k], (seed << 32) + start + j,
                        "extra" if k in extra else "fit", whole)
                for j, k in enumerate(keys)
            ]
        )

    # One pool builds batches and PIL releases the interpreter lock while it works.
    with ThreadPoolExecutor(workers) as pool:
        jobs = deque(pool.submit(make, s) for s in range(first, min(first + ahead + workers, steps)))
        for step in range(first, steps):
            yield jobs.popleft().result()
            if step + ahead + workers < steps:
                jobs.append(pool.submit(make, step + ahead + workers))


def anchors(device):
    xy, stride = [], []
    for s in S:
        n = SIDE // s
        a = torch.arange(n * n, device=device)
        xy.append(torch.stack([a % n, a // n], 1).float().add(0.5) * s)
        stride.append(torch.full((n * n,), float(s), device=device))
    return torch.cat(xy), torch.cat(stride)


def ltrb(a, b):
    """IoU and GIoU of paired distance vectors, as in the release loss."""
    from volokitin_vision.detectors.field.v04.learn import geometry

    return geometry(a, b)


def teacher_target(logits, boxes, mask, teacher, top, points):
    """Strongest valid student pairs with their teacher targets."""
    b, n, c = logits.shape
    xy, stride = points
    pair = logits.masked_fill(~mask[:, :, None], -100.0).flatten(1).topk(top, sorted=False).indices
    cell, cls = pair // c, pair % c
    geom = boxes.gather(1, cell[..., None].expand(-1, -1, 4 * K)).float().reshape(b, top, 4, K)
    d = project(geom) * stride[cell][..., None]
    p = xy[cell]
    lo, hi = p - d[..., :2], p + d[..., 2:]
    tl, th = teacher[:, None, :, :2], teacher[:, None, :, 2:4]
    inter = (torch.minimum(hi[:, :, None], th) - torch.maximum(lo[:, :, None], tl)).clamp_min(0).prod(-1)
    area = (hi - lo).clamp_min(0).prod(-1)[:, :, None] + (th - tl).prod(-1)
    iou = inter / (area - inter).clamp_min(1e-4)
    same = teacher[:, None, :, 4] == cls[..., None]
    return pair, (iou * same * teacher[:, None, :, 5]).amax(-1)


def loss(outputs, mask, rows, teacher=None, points=None, top=400, blend=0.5):
    """Release loss at progress 1. A teacher changes classification targets only."""
    raw, boxes = flat(outputs)
    logits = raw.float()
    b, _, c = logits.shape
    cell, cls, obj = rows[:, :, :3].long().unbind(-1)
    mass, truth = rows[:, :, 3], rows[:, :, 4:]
    selected = cell * c + cls
    z = logits.reshape(b, -1).gather(1, selected)
    geom = boxes.gather(1, cell[..., None].expand(-1, -1, 4 * K)).float().reshape(b, -1, 4, K)
    iou, giou = ltrb(project(geom), truth)
    rel = mass * (0.20 + 0.80 * iou.detach()).pow(3) * (0.2 + 0.8 * z.sigmoid().detach()).sqrt()

    def by_obj(x):
        return x.new_zeros(b, MAX_BOXES + 1).scatter_add_(1, obj, x).gather(1, obj)

    align = rel / by_obj(rel).clamp_min(1e-8)
    base = mass / by_obj(mass).clamp_min(1e-8)
    weight = base.lerp(align, 0.75) * 4.0
    norm = weight.sum().clamp_min(4.0)
    negatives = F.softplus(logits) * logits.sigmoid().square()
    zero = (negatives.sum(-1) * mask).sum() - (negatives.reshape(b, -1).gather(1, selected) * (mass > 0)).sum()
    soft = 0.2 + 0.8 * iou.detach()
    extra = logits.new_zeros(())
    if teacher is not None:
        with torch.no_grad():
            pair, target = teacher_target(logits, boxes, mask, teacher, top, points)
            # Zero for pairs already assigned to a label: those are handled below.
            owned = logits.new_zeros(b, logits.shape[1] * c, dtype=torch.bool)
            owned.scatter_(1, selected, mass > 0)
            free = ~owned.gather(1, pair)
            full = logits.new_zeros(b, logits.shape[1] * c)
            full.scatter_(1, pair, target)
            here = logits.new_zeros(b, logits.shape[1] * c, dtype=torch.bool).scatter_(1, pair, True)
            known = here.gather(1, selected)
            soft = torch.where(known, soft.lerp(full.gather(1, selected), blend), soft)
        s = logits.reshape(b, -1).gather(1, pair)
        p = s.sigmoid()
        # Quality focal form: equals the release negative term when the target is zero.
        cost = F.binary_cross_entropy_with_logits(s, target, reduction="none") * (p - target).square()
        extra = ((cost - F.softplus(s) * p.square()) * free).sum()
    rank = F.binary_cross_entropy_with_logits(z, soft, reduction="none")
    classification = (0.75 * (zero + extra) + (rank * weight).sum()) / norm
    target = (truth + 1.0).clamp(0, K - 1.0)
    lo = target.floor().long()
    hi = (lo + 1).clamp(max=K - 1)
    logp = geom.log_softmax(-1)
    costs = [-logp.gather(-1, i[..., None]).squeeze(-1) for i in (lo, hi)]
    dfl = costs[0].lerp(costs[1], target - lo.float()).mean(-1)
    regression = ((2.5 * (1 - giou) + 0.5 * dfl) * weight).sum() / norm
    return classification + regression, (float(classification.detach()), float(regression.detach()))


def pace(step, steps, peak, cycles=1, low=1e-6):
    """Learning rate with a linear start and a cosine end. Every cycle repeats the same curve."""
    size = steps // cycles
    warm = min(500, size // 10)
    step %= size
    if step < warm:
        return peak * (step + 1) / warm
    return low + (peak - low) * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, size - warm)))


class Average:
    """Exponential moving average with a short ramp."""

    def __init__(self, net, decay=0.999):
        self.net = copy.deepcopy(net).eval().requires_grad_(False)
        self.decay, self.step = decay, 0

    @torch.no_grad()
    def update(self, net):
        self.step += 1
        d = self.decay * (1 - math.exp(-self.step / 200))
        torch._foreach_lerp_(list(self.net.parameters()), list(net.parameters()), 1 - d)
