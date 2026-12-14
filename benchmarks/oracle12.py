"""Pilot 12 geometric control. No model, learned scores, images or data labels.

python -m benchmarks.oracle12 --output NEW_DIRECTORY
"""
from __future__ import annotations

import argparse
from itertools import product
import math
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.tiling import iou

from . import detail09_net as net
from .geometry10 import save


HEIGHTS = (6, 8, 10, 12, 16, 24, 32)
FRAMES = ((3840, 2160), (7680, 4320), (3841, 2163), (7683, 4321))
SIDE = net.CORE + 2 * net.HALO


def centers(width, height, px, py):
    """Keep the same phase at five positions. Edge tests use visible areas."""
    yield "interior", 128 + px, 128 + py
    yield "before_seam", net.CORE - 4 + px, net.CORE - 4 + py
    yield "after_seam", net.CORE + px, net.CORE + py
    yield "top_left", px, py
    yield "bottom_right", width - 1 - (width - 1 - px) % 4, height - 1 - (height - 1 - py) % 4


def _owner(windows, x, y, box):
    """Require one positive over all windows whose padded context contains the center."""
    assigned = []
    for tile, window in enumerate(windows):
        x0, y0 = window[0] - net.HALO, window[1] - net.HALO
        if x0 <= x < x0 + SIDE and y0 <= y < y0 + SIDE:
            local = np.subtract(box, (x0, y0, x0, y0))
            target = net.encode([local], SIDE)
            for j, i in zip(*np.nonzero(target[0]), strict=True):
                if (window[0] + 4*i - net.HALO, window[1] + 4*j - net.HALO) != (x//4*4, y//4*4):
                    raise ValueError("Wrong primary cell")
                assigned.append((tile, window, j, i, target[1:, j, i]))
    if len(assigned) != 1:
        raise ValueError("Expected exactly one owner")
    return assigned[0]


def _recover(width, height, tile, window, j, i, target):
    """Run the actual decoder with perfect logits, then zero only the offsets."""
    raw = torch.zeros(1, 5, SIDE//4, SIDE//4, dtype=torch.float32)
    raw[:, 0] = -torch.inf
    raw[0, 0, j, i] = 0.
    # A missing validity mask would let padding displace the real cell in top-k.
    margin = net.HALO//4
    raw[0, 0, margin + math.ceil((height-window[1])/4):, :] = 10.
    raw[0, 0, :, margin + math.ceil((width-window[0])/4):] = 10.
    bounds = torch.tensor([1.5, 1.5, net.LIMIT, net.LIMIT], dtype=torch.float64)
    raw[0, 1:, j, i] = bounds * torch.atanh(torch.from_numpy(target)/bounds)
    for snapped in (False, True):
        if snapped:
            raw[0, 1:3, j, i] = 0.
        det, = net._decode(raw, [window], tile, width, height)
        if det.tile_id != tile or det.score != .5:
            raise ValueError("Unexpected decoded cell")
        yield det.xyxy


def _raster_iou(a, b):
    """Count half-pixel intervals on each axis for exact half-integer input boxes."""
    def spans(box):
        l, t, r, bottom = (int(2*v) for v in box)
        return set(range(l, r)), set(range(t, bottom))

    x, y = spans(a)
    u, v = spans(b)
    area = len(x & u) * len(y & v)
    return area / (len(x)*len(y) + len(u)*len(v) - area)


def measure(width, height):
    """Separate trials. Changing height or phase never introduces a collision."""
    if net.STRIDE != 4 or min(width, height) < net.CORE + 20:
        raise ValueError("Expected stride four and room for both sides of the seam")
    blank = np.broadcast_to(np.uint8(0), (height, width, 3))
    windows = [window for window, _ in net.patches(blank)]
    for h, px, py in product(HEIGHTS, range(4), range(4)):
        for region, x, y in centers(width, height, px, py):
            box = (x-h/4, y-h/2, x+h/4, y+h/2)
            tile, *owner = _owner(windows, x, y, box)
            ideal, snapped = _recover(width, height, tile, *owner)
            truth = np.clip(box, 0, [width, height]*2)
            reference = np.clip(np.add(box, [2-px, 2-py]*2), 0, [width, height]*2)
            error = float(np.max(np.abs(truth - ideal)))
            snap_error = float(np.max(np.abs(reference - snapped)))
            exact = _raster_iou(truth, reference)
            recovered = iou(truth, snapped)
            # A float32 log-size can move an exact half-overlap below the threshold.
            if not (error <= 1e-5 and snap_error <= 1e-5 and iou(truth, reference) == exact
                    and abs(recovered - exact) <= 1e-6
                    and (exact == .5 or (recovered >= .5) == (exact >= .5))):
                raise ValueError(f"Geometry mismatch at {width}x{height}, center {(x, y)}, height {h}")
            yield dict(width=width, height=height, h=h, w=h/2, region=region, phase_x=px, phase_y=py,
                       cx=x, cy=y, tile=tile, max_error=error, snapped_error=snap_error,
                       ideal_iou=iou(truth, ideal), snapped_iou=recovered, exact_snapped_iou=exact)


def run(output):
    if output.exists():
        raise FileExistsError(output)
    rows = [r for frame in FRAMES for r in measure(*frame)]
    summary = []
    for region, h in product(sorted({r["region"] for r in rows}), HEIGHTS):
        values = [r for r in rows if r["region"] == region and r["h"] == h]
        summary.append(dict(region=region, h=h, n=len(values),
                            ideal=sum(r["ideal_iou"] >= .5 for r in values),
                            snapped=sum(r["snapped_iou"] >= .5 for r in values),
                            exact_snapped=sum(r["exact_snapped_iou"] >= .5 for r in values),
                            exact_ties=sum(r["exact_snapped_iou"] == .5 for r in values),
                            max_error=max(r["max_error"] for r in values)))
    output.mkdir(parents=True, exist_ok=False)
    save(output/"cases.csv", rows)
    save(output/"summary.csv", summary)
    print(f"{len(rows)} trials, max coordinate error {max(r['max_error'] for r in rows):.3g} px")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    torch.set_num_threads(1)
    run(parser.parse_args().output)
