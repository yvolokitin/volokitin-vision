"""Plan variable-count square crops from selector output, without annotations."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .prepare import windows


@dataclass(frozen=True)
class Policy:
    side: int = 1088
    step: int = 32
    margin: int = 64
    min_windows: int = 4
    max_windows: int = 8
    min_gain: float = 3.5
    weak_mass: float = 12.0

    def __post_init__(self):
        if not (0 <= self.margin < self.side / 2 and 0 < self.step <= self.side):
            raise ValueError("Invalid crop, step or margin")
        if not 0 <= self.weak_mass < np.inf:
            raise ValueError("Invalid fallback threshold")
        if not (1 <= self.min_windows <= self.max_windows and 0 <= self.min_gain < np.inf):
            raise ValueError("Invalid window limits or minimum gain")


def _axis(length, cells, side, step, margin):
    last = max(0, length - side)
    coords = np.r_[np.arange(0, last, step), last]
    centres = (np.arange(cells) + .5) * length / cells
    # Keep the actual frame edges. Only an internal cut can be avoided by moving a crop.
    lo = np.searchsorted(centres, np.where(coords == 0, 0, coords + margin))
    hi = np.searchsorted(centres, np.where(coords == last, length, coords + side - margin))
    return coords, lo, hi


@lru_cache(maxsize=16)
def _geometry(width, height, shape, side, step, margin):
    return (_axis(width, shape[1], side, step, margin),
            _axis(height, shape[0], side, step, margin))


def _validate(heat, width, height):
    heat = np.asarray(heat)
    if (heat.ndim != 2 or not heat.size or min(width, height) < 1
            or not np.isfinite(heat).all() or heat.min() < 0):
        raise ValueError("Expected finite nonnegative 2D heat and positive image dimensions")
    return heat


def plan(heat, width, height, policy=Policy()):
    """Maximise marginal heat coverage, then relocate each window once.

    Candidate positions are in source pixels. The selector heat is sigmoid(logits)**4.
    Use a summed-area table per step instead of allocating a mask per candidate.
    """
    heat = _validate(heat, width, height)
    (xs, left, right), (ys, top, bottom) = _geometry(
        width, height, heat.shape, policy.side, policy.step, policy.margin)
    # Suppress the diffuse background and cap dominant peaks so sparse cars still matter.
    mass = (np.clip(heat - .003, 0, .08) / .08) ** .6
    integral = np.zeros((heat.shape[0] + 1, heat.shape[1] + 1))
    selected = []

    def region(pos):
        i, j = pos
        return np.s_[top[i]:bottom[i], left[j]:right[j]]

    def best(remaining):
        np.cumsum(remaining, axis=1, out=integral[1:, 1:])
        integral.cumsum(axis=0, out=integral)
        strips = integral[bottom] - integral[top]
        scores = strips[:, right] - strips[:, left]
        for pos in selected:
            scores[pos] = -np.inf
        pos = np.unravel_index(scores.argmax(), scores.shape)
        return pos, scores[pos]

    remaining = mass.copy()
    for _ in range(min(policy.max_windows, len(xs) * len(ys))):
        pos, gain = best(remaining)
        if len(selected) >= policy.min_windows and gain < policy.min_gain:
            break
        if gain <= 0:
            # With no usable peaks, spread the remaining minimum budget over the frame.
            background = np.ones_like(mass)
            for other in selected:
                background[region(other)] = 0
            pos, _ = best(background)
        selected.append(pos)
        remaining[region(pos)] *= .01

    # Reconsider early greedy choices given what the other crops now cover.
    for k in range(len(selected)):
        old = selected.pop(k)
        remaining = mass.copy()
        for other in selected:
            remaining[region(other)] *= .01
        pos, gain = best(remaining)
        selected.insert(k, pos if gain > 0 else old)
    return [(int(xs[j]), int(ys[i])) for i, j in selected]


def choose_crops(heat, width, height, policy=Policy()):
    """Fall back to six overlapping views when the 4K overview has little signal."""
    if sorted((width, height)) == [2160, 3840] and policy.weak_mass:
        heat = _validate(heat, width, height)
        if heat.sum() < policy.weak_mass:
            return 1536, windows(width, height, 1536, 1152)
    return policy.side, plan(heat, width, height, policy)


def supported(preds, heat, width, height, threshold, min_heat):
    """Retain weaker candidates only near a selector peak. Preserve raw scores and order.

    Input is already filtered at the lower confidence floor, NMS and seams.
    A rejected weak detection cannot suppress a stronger, above-threshold one.
    """
    keep = preds[:, 4] > threshold
    rows, cols = heat.shape
    for i in np.flatnonzero(~keep):
        x1, y1, x2, y2 = preds[i, :4]
        c = int((x1 + x2) * cols / (2 * width))
        r = int((y1 + y2) * rows / (2 * height))
        keep[i] = heat[max(0, r - 1):r + 2, max(0, c - 1):c + 2].max() >= min_heat
    return preds[keep]
