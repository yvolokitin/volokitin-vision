"""Portable VV Field v0.4.0, v0.5.0 and v0.6.0 checkpoints, full-image inference and detail crops."""

from __future__ import annotations

import platform
import sys

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from ....tiling import grid, nms
from ... import Category, Prediction
from ..net import load_state
from .learn import decode
from .model import FieldNet

VERSION = "0.4.0"
FORMAT = "vv-field-" + VERSION
# All of these releases share the v0.4.0 checkpoint schema, so the file content
# says nothing about the release. Only the exact bytes identify one.
V040_WEIGHTS = "04769bcb49dfffccb0081fcc6a8f95f6abd0e635fd5ff35c2c791886eb8b0ec8"
V050_WEIGHTS = "86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698"
V060_WEIGHTS = "e7f576aafe66c36573584e6db442c03fce9556a310557c1a1b180e931a0aec24"
RELEASES = {V040_WEIGHTS: "0.4.0", V050_WEIGHTS: "0.5.0", V060_WEIGHTS: "0.6.0"}
# Scores of v0.6.0 run higher. Its cutoff was fixed on held-out images to match
# the false-box count of v0.5.0 at 0.25. Custom files keep the common default.
SCORE = 0.25
CUTOFFS = {V060_WEIGHTS: 0.283}
# Fine-tuned, re-saved or modified weights in the same format.
CUSTOM = "custom"
SIDE = 640
OVERLAP = {448: 192, 640: 256}
MARGIN = 4
VIEW_IOU = 0.55
MAX_BOXES_PER_VIEW = 100
PRE_NMS = 800


def _categories(labels):
    if not isinstance(labels, (list, tuple)) or not 1 <= len(labels) <= 512:
        raise ValueError("Expected 1 to 512 VV Field categories")
    categories, ids, names = [], set(), set()
    for i, label in enumerate(labels):
        if not isinstance(label, (list, tuple)) or len(label) != 2:
            raise ValueError("Expected a category ID and name")
        cid, name = label
        if (
            type(cid) is not int
            or cid < 0
            or cid in ids
            or not isinstance(name, str)
            or not name
            or name.strip() != name
            or name in names
        ):
            raise ValueError("Expected unique category IDs and names")
        categories.append(Category(cid, name, i))
        ids.add(cid)
        names.add(name)
    return tuple(categories)


def memory_format(device):
    """Keep channels-last except on Apple Silicon CPUs, where it is several times slower.

    Measured with torch 2.15 on arm64 macOS: one forward pass took 1.6-2.0 s
    in channels-last and 0.20-0.25 s in the contiguous layout, with the same
    boxes and classes and coordinates equal to within 0.003 px. Other
    platforms keep the released layout and their results are unchanged.
    """
    if str(device).split(":")[0] == "cpu" and sys.platform == "darwin" and platform.machine() == "arm64":
        return torch.contiguous_format
    return torch.channels_last


def prepare(image):
    """Resize the longer side to 640, padding only on the right and bottom."""
    size = tuple(max(1, round(n * SIDE / max(image.size))) for n in image.size)
    canvas = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
    canvas[: size[1], : size[0]] = np.asarray(image.resize(size, Image.Resampling.BILINEAR))
    return canvas, size


class Views:
    """Retain large objects from the overview and interior detail boxes from tiles."""

    def __init__(self, detail, overlap):
        if detail not in OVERLAP or overlap not in (None, OVERLAP[detail]):
            raise ValueError("Use tile size 640 with overlap 256 or 448 with overlap 192")
        self.detail = detail
        self.overlap = OVERLAP[detail]

    def __call__(self, image):
        self.bounds = (0, 0, *image.size)
        if max(image.size) <= SIDE:
            return [self.bounds]
        return [self.bounds, *grid(*image.size, self.detail, self.overlap)]

    def eligible(self, d):
        x1, y1, x2, y2 = d.xyxy
        return max(x2 - x1, y2 - y1) <= self.overlap - 2 * MARGIN and all(
            edge == boundary or abs(coord - edge) >= MARGIN
            for coord, edge, boundary in zip(d.xyxy, d.window, self.bounds, strict=True)
        )

    def merge(self, rows, threshold):
        if max(self.bounds) <= SIDE:
            return list(rows)
        return nms([r for r in rows if r.tile_id == 0 or self.eligible(r)], threshold)

    def view_stats(self):
        return dict(
            overview_tile_id=0,
            detail_size=self.detail,
            overlap=self.overlap,
            margin=MARGIN,
            max_detail_side=self.overlap - 2 * MARGIN,
        )


class FieldDetector:
    """One detection head per scale, with a single shared decoder for all modes."""

    version = CUSTOM
    architecture = FORMAT
    backend = "VV Field"
    dtype = "float32"
    default_input_size = SIDE
    default_mode = "whole"
    whole_iou = VIEW_IOU
    supported_modes = ("whole", "tiled")
    max_batch_size = 8
    default_lr = 0.0003
    supports_crowd = True

    def __init__(self, record, sha256, device):
        if (
            set(record) != {"format", "version", "categories", "state"}
            or record["format"] != FORMAT
            or record["version"] != VERSION
        ):
            raise ValueError("Expected a portable VV Field v0.4.0 checkpoint")
        self.categories = _categories(record["categories"])
        net = load_state(FieldNet(len(self.categories)), record["state"])
        self._memory_format = memory_format(device)
        self.net = net.to(device, memory_format=self._memory_format).eval().requires_grad_(False)
        self.device = device
        self.weights_sha256 = sha256
        # A published release is named only for its exact file. Anything else
        # in this format, including a re-saved release, reports "custom".
        self._vv_field_release = RELEASES.get(sha256)
        self.version = self._vv_field_release or CUSTOM
        self.default_score = CUTOFFS.get(sha256, SCORE)
        self.info = dict(
            version=self.version,
            verified_release=self._vv_field_release is not None,
            weights_sha256=sha256,
            parameters=sum(p.numel() for p in net.parameters()),
            uniform_rgb_guard=True,
        )

    def frame_stats(self):
        return dict(
            **self.info,
            field_architecture=FORMAT,
            nms_iou_per_view=VIEW_IOU,
            max_detections_per_view=MAX_BOXES_PER_VIEW,
            pre_nms_topk=PRE_NMS,
        )

    def synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def view_policy(self, mode, tile_size, overlap):
        if mode == "whole":
            # The decoder already applied class-wise NMS to this view.
            return None, lambda rows, threshold: list(rows)
        views = Views(SIDE if tile_size is None else tile_size, overlap)
        return views, views.merge

    @torch.inference_mode()
    def _decoded(self, images):
        if not 1 <= len(images) <= self.max_batch_size:
            raise ValueError("VV Field requires batches of 1 to 8 images")
        pixels, sizes = zip(*(prepare(image) for image in images), strict=True)
        # A view with exactly one color carries no object. Mid-gray views
        # otherwise fill the output with confident boxes. Test the pixels
        # before resizing, so a single changed channel keeps the normal path.
        blank = [image.getcolors(maxcolors=1) is not None for image in images]
        if all(blank):
            return [(im.width / size[0], im.height / size[1], []) for im, size in zip(images, sizes, strict=True)]
        # Keep the batch intact so the remaining views match an unguarded run.
        batch = torch.from_numpy(np.stack(pixels)).to(self.device).permute(0, 3, 1, 2)
        batch = batch.contiguous(memory_format=self._memory_format)
        decoded = decode(self.net(batch), sizes, limit=PRE_NMS).cpu()
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite VV Field prediction")
        results = []
        for image, size, rows, empty in zip(images, sizes, decoded, blank, strict=True):
            rows = rows[rows[:, 5] > 0]
            kept = batched_nms(rows[:, :4], rows[:, 5], rows[:, 4], VIEW_IOU)[:MAX_BOXES_PER_VIEW]
            found = [] if empty else rows[kept].tolist()
            results.append((image.width / size[0], image.height / size[1], found))
        return results

    def predict_batch(self, images, score, *, input_size=None):
        if input_size not in (None, SIDE):
            raise ValueError("VV Field v0.4.0, v0.5.0 and v0.6.0 checkpoints require input size 640")
        return [
            [Prediction(int(c), conf, (u * x, v * y, u * r, v * b)) for x, y, r, b, c, conf in rows]
            for u, v, rows in self._decoded(images)
        ]

    def coco_batch(self, images, image_ids):
        """Keep the original evaluation order of operations for width and height."""
        return [
            [
                dict(
                    image_id=key,
                    category_id=self.categories[int(c)].category_id,
                    bbox=[u * x, v * y, u * (r - x), v * (b - y)],
                    score=conf,
                )
                for x, y, r, b, c, conf in rows
            ]
            for key, (u, v, rows) in zip(image_ids, self._decoded(images), strict=True)
        ]

    def fit(self, dataset, output_dir, settings):
        from .train import fit

        return fit(self, dataset, output_dir, settings)
