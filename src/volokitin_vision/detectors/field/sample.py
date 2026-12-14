"""RGB crop sampling for training VV Field."""

import math

import numpy as np
from PIL import Image

from .net import labels


def sample(
    frame,
    side,
    rng,
    cache=None,
    *,
    encoder=labels,
    classes=10,
    zoom_range=(-0.72, 1.18),
    image=None,
    focus=None,
    priority=None,
):
    """For fine-tuning, supply an upright PIL image and optionally a required box."""
    if image is not None:
        w, h = image.size
    elif cache:
        rgb = np.load(cache / (frame.name + ".npy"), mmap_mode="r")
    else:
        with Image.open(frame.path) as im:
            rgb = np.asarray(im.convert("RGB"))
    if image is None:
        h, w = rgb.shape[:2]
    items = np.asarray([(k - 1, *box) for k, box in frame.boxes], np.float32).reshape(
        -1, 5
    )
    ignore = np.asarray(frame.ignored, np.float32).reshape(-1, 4)
    zoom = 2 ** rng.uniform(*zoom_range)
    raw = round(side / zoom)
    if focus is not None:
        a, b, c, d = focus
        # Keep a complete large object in view. Magnify tiny objects to
        # provide at least one well-supported positive grid location.
        raw = max(
            math.ceil(1.3 * max(c - a, d - b)),
            min(raw, int(side * min(c - a, d - b) / 5)),
        )
        raw = max(raw, math.ceil(c) - math.floor(a), math.ceil(d) - math.floor(b))
        x = max(math.ceil(c - raw), math.floor(rng.uniform(c - raw, a)))
        y = max(math.ceil(d - raw), math.floor(rng.uniform(d - raw, b)))
        if priority is None:
            priority = next(
                i
                for i, (_, box) in enumerate(frame.boxes)
                if tuple(box) == tuple(focus)
            )
    elif len(items) and rng.random() < 0.78:
        _, a, b, c, d = items[rng.randrange(len(items))]
        x = int((a + c) * 0.5 - rng.uniform(0.1, 0.9) * raw)
        y = int((b + d) * 0.5 - rng.uniform(0.1, 0.9) * raw)
        x = max(-raw // 5, min(w - raw + raw // 5, x))
        y = max(-raw // 5, min(h - raw + raw // 5, y))
    else:
        x = rng.randint(0, max(w - raw, 0))
        y = rng.randint(0, max(h - raw, 0))
    zoom = side / raw
    x0 = max(x, 0)
    y0 = max(y, 0)
    x1 = min(w, x + raw)
    y1 = min(h, y + raw)
    if image is None:
        crop = np.full((raw, raw, 3), 114, dtype=np.uint8)
        crop[y0 - y : y1 - y, x0 - x : x1 - x] = rgb[y0:y1, x0:x1]
        im = Image.fromarray(crop).resize((side, side), Image.Resampling.BILINEAR)
    else:
        im = image.transform(
            (side, side),
            Image.Transform.EXTENT,
            (x, y, x + raw, y + raw),
            Image.Resampling.BILINEAR,
            fillcolor=(114, 114, 114),
        )
    flip = rng.random() < 0.5

    def move(box):
        out = (box - np.array([x, y, x, y], np.float32)) * zoom
        if flip:
            out[:, [0, 2]] = side - out[:, [2, 0]]
        return out

    items[:, 1:] = move(items[:, 1:])
    mask = move(ignore)
    valid = move(np.array([[x0, y0, x1, y1]], np.float32))[0]
    if flip:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.7:
        lut = [
            min(255, max(0, round(i * rng_mult + bias)))
            for rng_mult, bias in [
                (rng.uniform(0.83, 1.17), rng.uniform(-14, 14)) for _ in range(3)
            ]
            for i in range(256)
        ]
        im = im.point(lut)
    y = encoder(items, mask, side, classes, valid)
    if focus is not None:
        # Keep the selected object even at an edge, below the ordinary
        # two-pixel cutoff or behind another annotation at the same center.
        # Reserve one cell of maximal target weight for this view.
        selected = items[[priority]]
        _, left, top, right, bottom = selected[0]
        if min(right - left, bottom - top) < 0.22:
            raise ValueError(
                "An object is too thin for this crop. Increase input_size."
            )
        single = encoder(selected, (), side, classes, (0, 0, side, side), min_axis=0.2)
        index = int(np.argmax(single[-2]))
        if single[-2].flat[index] <= 0:
            raise ValueError("Failed to encode a focused training object")
        y.reshape(classes + 6, -1)[:, index] = single.reshape(classes + 6, -1)[:, index]
    return np.asarray(im), y
