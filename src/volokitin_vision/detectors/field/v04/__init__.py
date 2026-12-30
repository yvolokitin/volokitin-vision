"""Portable VV Field v0.4.0 and v0.5.0 checkpoints, full-image inference and detail crops."""

from __future__ import annotations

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
# The v0.5.0 release uses exactly the existing v0.4.0 checkpoint schema.
V050_WEIGHTS = "86e751d89fc54ffe83d65a54ec24b325b9c6f99ab525f95edd2bb942afe68698"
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

    version = VERSION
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
        self.net = net.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
        self.device = device
        self.weights_sha256 = sha256
        if sha256 == V050_WEIGHTS:
            self.version = self._vv_field_release = "0.5.0"
        self.info = dict(
            version=self.version,
            weights_sha256=sha256,
            parameters=sum(p.numel() for p in net.parameters()),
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
        batch = torch.from_numpy(np.stack(pixels)).to(self.device).permute(0, 3, 1, 2)
        decoded = decode(self.net(batch), sizes, limit=PRE_NMS).cpu()
        if not torch.isfinite(decoded).all():
            raise ValueError("Nonfinite VV Field prediction")
        results = []
        for image, size, rows in zip(images, sizes, decoded, strict=True):
            rows = rows[rows[:, 5] > 0]
            kept = batched_nms(rows[:, :4], rows[:, 5], rows[:, 4], VIEW_IOU)[:MAX_BOXES_PER_VIEW]
            results.append((image.width / size[0], image.height / size[1], rows[kept].tolist()))
        return results

    def predict_batch(self, images, score, *, input_size=None):
        if input_size not in (None, SIDE):
            raise ValueError(f"VV Field v{self.version} requires input size 640")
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
