"""Streaming VV Field prediction, suppression and box voting."""

from itertools import islice

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.ops import nms

from .net import STRIDE


def blocks(image, core, halo):
    """Cover every source pixel once with symmetric context."""
    w, h = image.size
    side = core + 2 * halo
    if not core > 0 or core % 32 or halo < 0 or halo % 32:
        raise ValueError("Expected core and halo aligned to 32")
    for y in range(0, h, core):
        for x in range(0, w, core):
            l, t = max(0, x - halo), max(0, y - halo)
            box = (l, t, min(w, x + core + halo), min(h, y + core + halo))
            tile = np.full((side, side, 3), 114, dtype=np.uint8)
            u, v = l - x + halo, t - y + halo
            tile[v : v + box[3] - t, u : u + box[2] - l] = np.asarray(image.crop(box))
            yield (x, y, min(core, w - x), min(core, h - y)), tile


def decode(outputs, sizes, core, halo, step, prior, limit):
    logits, geo = outputs
    device = geo.device
    side = core // step
    m = halo // step
    logits = logits[:, :, m : m + side, m : m + side]
    geo = geo[:, :, m : m + side, m : m + side]
    scores = logits.sigmoid()
    conf = geo[:, 4:5].sigmoid()
    rank = scores * conf
    # Retain soft local maxima as well as neighboring cells to allow
    # box voting. The final NMS is class-aware in source coordinates.
    cols = torch.arange(side, device=device, dtype=torch.float32) * step
    # Keep odd image dimensions exact under BF16.
    sizes = geo.new_tensor(sizes, dtype=torch.float32)
    valid = (cols[None, None, :, None] < sizes[:, 1, None, None, None]) & (
        cols[None, None, None, :] < sizes[:, 0, None, None, None]
    )
    loc = rank.amax(dim=1, keepdim=True).masked_fill(~valid, -1)
    cand = rank * torch.where(loc == F.max_pool2d(loc, 3, 1, 1), 1.0, 0.25)
    cand = cand.masked_fill(~valid, -1)
    vals, idx = cand.flatten(1).topk(min(cand[0].numel(), limit))
    cell = idx % (side * side)
    shape = geo.flatten(2).gather(2, cell[:, None].expand(-1, 5, -1))
    centers = (
        torch.stack((cell % side, cell // side), dim=1)
        + 0.5
        + shape[:, :2].clamp(-3, 3)
    ) * step
    extent = shape[:, 2:4].clamp(-5, 5).exp() * (prior * 0.5)
    raw = scores.flatten(1).gather(1, idx)
    return torch.cat(
        (
            centers - extent,
            centers + extent,
            (idx // (side * side))[:, None],
            raw[:, None],
            shape[:, 4:5].sigmoid(),
            vals[:, None],
        ),
        1,
    ).transpose(1, 2)


@torch.inference_mode()
def proposals(
    model, image, scale=1.0, *, core=640, halo=64, batch=4, flip=False, limit=800
):
    if model.training or batch < 1 or scale <= 0 or image.mode != "RGB":
        raise ValueError("Expected RGB image, inference mode, positive scale and batch")
    device = next(model.parameters()).device
    w, h = image.size
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    if size != image.size:
        image = image.resize(size, Image.Resampling.BILINEAR)
    if flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    stream = blocks(image, core, halo)
    result = []
    while items := list(islice(stream, batch)):
        arr = np.stack([tile for xy, tile in items])
        bx = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2)
        outputs = model(bx)
        sizes = [v[0][2:] for v in items]
        if isinstance(outputs, list):
            from .multi import STEPS

            rows = [
                decode(z, sizes, core, halo, step, 6 * step, limit)
                for step, z in zip(getattr(model, "steps", STEPS), outputs, strict=True)
            ]
            merged = torch.cat(rows, dim=1)
            top = merged[:, :, 7].topk(min(limit, merged.shape[1])).indices
            out = merged.gather(1, top[:, :, None].expand(-1, -1, 8))
        else:
            out = decode(outputs, sizes, core, halo, STRIDE, 32, limit)
        out = out.cpu().numpy()
        for ((x, y, _, _), _), r in zip(items, out, strict=True):
            r = r[r[:, 7] > 0, :7].copy()
            r[:, [0, 2]] += x
            r[:, [1, 3]] += y
            if flip:
                r[:, [0, 2]] = size[0] - r[:, [2, 0]]
            r[:, :4] *= np.array(
                [w / size[0], h / size[1], w / size[0], h / size[1]], np.float32
            )
            r[:, [0, 2]] = np.clip(r[:, [0, 2]], 0, w)
            r[:, [1, 3]] = np.clip(r[:, [1, 3]], 0, h)
            result.append(r[(r[:, 0] < r[:, 2]) & (r[:, 1] < r[:, 3])])
    return np.concatenate(result)


def suppress(candidates, *, quality=1.0, iou=0.45, top=500, pre=10000, person=False):
    """Output x1,y1,x2,y2,zero-based class,score after merging all scales."""
    d = np.asarray(candidates, dtype=np.float32)
    if person:
        d = d[d[:, 4] <= 1].copy()
        d[:, 4] = 0
    values = d[:, 5] * np.power(d[:, 6], quality)
    idx = np.argsort(-values, kind="stable")[:pre]
    d = d[idx]
    values = values[idx]
    kept = []
    for cls in np.unique(d[:, 4]):
        sub = np.flatnonzero(d[:, 4] == cls)
        ids = nms(
            torch.from_numpy(d[sub, :4]), torch.from_numpy(values[sub]), iou
        ).numpy()
        kept.extend(sub[ids].tolist())
    kept = np.sort(kept).astype(int)[:top]
    return np.column_stack((d[kept, :5], values[kept]))


def refine(d, ref, quality, vote, power):
    """Vote on coordinates among candidates that agree with the retained center."""
    if not vote or not len(d):
        return d
    out = d.copy()
    for cls in np.unique(d[:, 4]):
        ids = np.flatnonzero(d[:, 4] == cls)
        a = d[ids, :4]
        b = ref[ref[:, 4] == cls]
        if not len(b):
            continue
        score = b[:, 5] * np.power(b[:, 6], quality)
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        for start in range(0, len(ids), 80):
            x = a[start : start + 80]
            left = np.maximum(x[:, None, 0], b[None, :, 0])
            top = np.maximum(x[:, None, 1], b[None, :, 1])
            right = np.minimum(x[:, None, 2], b[None, :, 2])
            bottom = np.minimum(x[:, None, 3], b[None, :, 3])
            inter = np.maximum(0, right - left) * np.maximum(0, bottom - top)
            union = (
                ((x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1]))[:, None]
                + area[None, :]
                - inter
            )
            ov = inter / np.maximum(union, 1e-8)
            weight = (ov >= vote) * (score[None, :] ** power)
            norm = weight.sum(axis=1, keepdims=True)
            out[ids[start : start + 80], :4] = np.where(
                norm > 0, weight @ b[:, :4] / np.maximum(norm, 1e-20), x
            )
    return out


def prepare(c, quality, iou, pre=4000, person=False):
    if person:
        c = c[c[:, 4] < 2].copy()
        c[:, 4] = 0
    score = c[:, 5] * np.power(c[:, 6], quality)
    c = c[np.argsort(-score, kind="stable")[:pre]]
    det = suppress(c, iou=iou, quality=quality, pre=pre)
    return det, c


def finish(c, quality=1.0, iou=0.45, vote=0.0, power=0.0, pre=4000, person=False):
    d, r = prepare(c, quality, iou, pre, person)
    return refine(d, r, quality, vote, power)


def decoder(parameters):
    options = {k: float(parameters[k]) for k in ("iou", "quality", "vote", "power")}
    if not (
        0 < options["iou"] < 1
        and 0 <= options["quality"] <= 4
        and 0 <= options["vote"] <= 1
        and 0 <= options["power"] <= 5
    ):
        raise ValueError("Unsafe decoder parameters")
    return options


def checked(params):
    views = params["views"]
    if (
        not views
        or len(views) > 8
        or any(not 0.1 <= scale <= 3 or flip not in (0, 1) for scale, flip in views)
    ):
        raise ValueError("Unexpected scales or mirror flags")
    result = dict(views=views, **decoder(params))
    if "consensus" in params:
        if params["consensus"] != "soft-v1":
            raise ValueError("Unknown VV Field consensus mode")
        if len(views) < 2 or len({tuple(v) for v in views}) != len(views):
            raise ValueError("Consensus requires at least two distinct views")
        result["consensus"] = "soft-v1"
    return result


def infer(model, image, recipe, *, person=False, batch=4):
    """The same implementation is used for validation and interactive prediction."""
    if "consensus" in recipe:
        recipe = checked(recipe)
    c = [
        proposals(model, image, v, flip=flip, batch=batch)
        for v, flip in recipe["views"]
    ]
    return combine(c, image.size, recipe, person=person)


def combine(c, size, recipe, *, person=False):
    """Apply the same decoder to live or cached predictions in source coordinates."""
    if len(c) != len(recipe["views"]):
        raise ValueError("Expected predictions for each view")
    if "consensus" in recipe:
        from .consensus import soft_v1

        return soft_v1(c, size, recipe, person=person)
    out = finish(np.concatenate(c), person=person, **decoder(recipe))
    # Weighted coordinate averages may round one ulp outside the frame.
    out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, size[0])
    out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, size[1])
    return out[(out[:, 0] < out[:, 2]) & (out[:, 1] < out[:, 3])]
