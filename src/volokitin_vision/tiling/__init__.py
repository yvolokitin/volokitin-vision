"""Plan crops and merge detections in oriented source-image pixels.

Every rectangle uses half-open xyxy coordinates, matching PIL.Image.crop.
Detectors own all resizing and padding inside a crop.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from PIL.Image import Image

from ..detectors import Box, Category, Detection, Prediction, Window


class WindowPlanner(Protocol):
    """Read an unscaled RGB frame and return in-bounds windows in execution order."""

    def __call__(self, image: Image, /) -> Sequence[Window]: ...


class Merger(Protocol):
    """Combine source-coordinate candidates with their category and provenance."""

    def __call__(self, detections: Iterable[Detection], iou_threshold: float, /) -> list[Detection]: ...


def _check_size(width: int, height: int) -> None:
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("width and height must be positive integers")


def whole(width: int, height: int) -> list[Window]:
    """Pass the entire frame to a single-pass or internally routed detector."""
    _check_size(width, height)
    return [(0, 0, width, height)]


def grid(width: int, height: int, tile_size: int, overlap: int) -> list[Window]:
    """Cover every pixel in row-major order with at least overlap pixels per seam.

    The final crop on each axis is anchored to the image boundary. Crops on
    axes shorter than tile_size retain their original extent without padding.
    """
    _check_size(width, height)
    if type(tile_size) is not int or tile_size <= 0:
        raise ValueError("tile_size must be a positive integer")
    if type(overlap) is not int or not 0 <= overlap < tile_size:
        raise ValueError("overlap must be an integer in [0, tile_size)")

    def starts(length: int) -> list[int]:
        last = max(0, length - tile_size)
        return [*range(0, last, tile_size - overlap), last]

    xs, ys = starts(width), starts(height)
    return [(x, y, min(x + tile_size, width), min(y + tile_size, height)) for y in ys for x in xs]


@dataclass(frozen=True)
class GridPlanner:
    tile_size: int
    overlap: int

    def __call__(self, image: Image) -> list[Window]:
        return grid(*image.size, self.tile_size, self.overlap)


class WholeImage:
    def __call__(self, image: Image) -> list[Window]:
        return whole(*image.size)


def project(
    prediction: Prediction, window: Window, tile_id: int, category: Category
) -> Detection | None:
    """Clip to the observed crop and translate exactly once into the source frame."""
    if prediction.head_index != category.head_index:
        raise ValueError("category does not match the detector head index")
    if not 0 <= prediction.score <= 1 or not all(map(math.isfinite, prediction.xyxy)):
        return None
    x, y, right, bottom = window
    left, top, r, b = prediction.xyxy
    box = (max(x, x + left), max(y, y + top), min(right, x + r), min(bottom, y + b))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return Detection(category.category_id, category.name, prediction.score, box, tile_id, window)


def iou(a: Box, b: Box) -> float:
    """Intersection over union for xyxy boxes, including zero-area inputs."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    intersection = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def nms(detections: Iterable[Detection], iou_threshold: float) -> list[Detection]:
    """Greedily suppress same-category boxes with IoU strictly above threshold.

    Geometry and provenance break score ties independently of batch order.
    """
    if not 0 <= iou_threshold <= 1:
        raise ValueError("iou_threshold must be in [0, 1]")
    ordered = sorted(detections, key=lambda d: (-d.score, d.category_id, d.xyxy, d.tile_id, d.window))
    kept: list[Detection] = []
    # Spatial bins bound the work on dense low-threshold 8K predictions.
    # Boxes share a bin whenever they overlap. Exact IoU decides suppression.
    extent = max((max(d.xyxy[2:]) for d in ordered), default=0)
    side = max(128, math.ceil(extent / 32))
    bins: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for det in ordered:
        x1, y1, x2, y2 = det.xyxy
        cells = [
            (det.category_id, x, y)
            for x in range(math.floor(x1 / side), math.ceil(x2 / side))
            for y in range(math.floor(y1 / side), math.ceil(y2 / side))
        ]
        neighbors = {idx for cell in cells for idx in bins[cell]}
        if any(iou(det.xyxy, kept[idx].xyxy) > iou_threshold for idx in neighbors):
            continue
        for cell in cells:
            bins[cell].append(len(kept))
        kept.append(det)
    return kept
