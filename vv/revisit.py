"""Optional second pass when the selector and detector disagree on a dense crop."""
import numpy as np

from .compare import nms, predict
from .dynamic import Policy, plan, supported
from .seams import filter_seams


def residual(heat, width, height, origins, side, preds):
    """Return unexplained heat if a dense crop produced unexpectedly few detections."""
    rows, cols = heat.shape
    cx, cy = ((preds[:, :2] + preds[:, 2:4]) / 2).T
    for x, y in origins:
        area = heat[round(y*rows/height):round((y+side)*rows/height),
                    round(x*cols/width):round((x+side)*cols/width)]
        mass = area.sum()
        count = np.count_nonzero((x <= cx) & (cx <= x+side) & (y <= cy) & (cy <= y+side))
        if mass >= 10 and count < .75 * mass:
            break
    else:
        return None
    remaining = heat.copy()
    for x, y in zip(cx, cy):
        c, r = int(x*cols/width), int(y*rows/height)
        remaining[max(0, r-1):r+2, max(0, c-1):c+2] = 0
    return remaining if remaining.max() > .003 else None


def revisit(model, image, heat, remaining, preds, threshold, support):
    """Revisit the strongest residual regions at two scales and merge with the first pass."""
    extra = []
    batches = [preds]
    for side in (640, 1536):
        origins = plan(remaining, *image.size, Policy(side=side, min_windows=2, max_windows=2))
        candidates, _ = predict(model, image, 3, support["floor"], side, origins=origins)
        cleaned = filter_seams(candidates, origins, side, *image.size)
        batches.append(supported(cleaned, heat, *image.size, threshold, support["min_heat"]))
        extra.extend((x, y, side) for x, y in origins)
    combined = np.concatenate(batches)
    return nms(combined[np.argsort(-combined[:, 4], kind="stable")]), extra
