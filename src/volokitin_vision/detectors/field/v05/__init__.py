"""Local inference for the separate E60 research preview.

This directory holds the E60 research model. The published VV Field v0.5.0
checkpoint is a different, smaller network and runs through ``..v04``.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from PIL import Image

from ... import Category, Prediction
from ...rfdetr.classes import COCO
from ..net import load_state
from .decode import MAX_BOXES_PER_VIEW, PRE_NMS, VIEW_IOU, Match, Strip, adjust, describe, gather, rows
from .model import FieldNet

# Named after the checkpoint format. Reports written before package 0.6.0
# carry the earlier label "0.5.0a1", which never denoted an alpha of v0.5.0.
VERSION = "e60-research-1"
FORMAT = "VV-Field-E60/research-1"
WEIGHTS_SHA256 = "0cd7d5ffaf959d3ec581487ca9e5a412fa1afcfb632720abec9bbaafa1d86b93"
BN_SHA256 = "bb8dd5d7fb328e4cf4090cd7cd6f84dfdc5a5cdbb3b060ae401d115d62916471"
PARAMETERS = 9_959_669
SIDE = 640


def prepare(rgb):
    """E60 stretches the short side by up to 1.5 before right/bottom padding."""
    longer, shorter = max(rgb.size), min(rgb.size)
    if shorter <= 0:
        raise ValueError("Expected a non-empty image")
    scale = SIDE / longer
    stretch = min(1.5, math.sqrt(longer / shorter))
    size = tuple(max(1, round(d * scale * (1 if d == longer else stretch))) for d in rgb.size)
    pixels = np.full((SIDE, SIDE, 3), 114, dtype=np.uint8)
    pixels[: size[1], : size[0]] = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR))
    return pixels, size


class FieldDetector:
    """Whole-frame COCO-80 inference with CPU proposal voting and quality scoring."""

    version = VERSION
    architecture = "vv-field-e60"
    backend = "VV Field"
    dtype = "float32"
    default_input_size = SIDE
    default_mode = "whole"
    whole_iou = VIEW_IOU
    supported_modes = ("whole",)
    max_batch_size = 8

    def __init__(self, record, sha256, device):
        if sha256 != WEIGHTS_SHA256:
            raise ValueError("E60 checkpoint SHA-256 mismatch")
        if (
            record["format"] != FORMAT
            or record["tag"] != "E60"
            or record["resolution"] != SIDE
            or record["parameters"] != PARAMETERS
            or record["bn_sha256"] != BN_SHA256
        ):
            raise ValueError("Unexpected E60 version or calibration")
        if not isinstance(record["categories"], dict) or list(record["categories"].items()) != [
            (c.category_id, c.name) for c in COCO
        ]:
            raise ValueError("Expected E60 COCO-80 labels in detection head order")
        if torch.get_default_dtype() != torch.float32:
            raise ValueError("E60 requires the default torch dtype to be float32")

        self.categories = tuple(Category(c.category_id, c.name, i) for i, c in enumerate(COCO))
        self._indices = {c.category_id: c.head_index for c in self.categories}
        self.device = device
        self.weights_sha256 = sha256
        self.net = load_state(FieldNet(len(self.categories)), record["state"])
        # These heads use learned normalization and stay on CPU, even for GPU inference.
        self.strip, self.match = Strip(275), Match(77)
        self.strip.load_state_dict(record["strip"], strict=True)
        self.match.load_state_dict(record["match"], strict=True)
        modules = (self.net, self.strip, self.match)
        for module in modules:
            module.eval().requires_grad_(False)
        count = sum(p.numel() for module in modules for p in module.parameters())
        if count != PARAMETERS:
            raise ValueError("Unexpected E60 parameter count")
        self.net.to(device, memory_format=torch.channels_last)
        self.info = dict(
            version=VERSION, weights_sha256=sha256, parameters=count,
            field_architecture=self.architecture, input_size=SIDE, uniform_rgb_guard=True,
        )

    def frame_stats(self):
        return dict(
            **self.info, nms_iou_per_view=VIEW_IOU, max_detections_per_view=MAX_BOXES_PER_VIEW,
            pre_nms_topk=PRE_NMS,
        )

    def synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def view_policy(self, mode, tile_size, overlap):
        # The decoder already performed NMS, voting and rescoring, in that order.
        return None, lambda detections, threshold: list(detections)

    @torch.inference_mode()
    def _decoded(self, images, ids):
        pixels, sizes = zip(*(prepare(image) for image in images), strict=True)
        batch = torch.from_numpy(np.stack(pixels)).to(self.device).permute(0, 3, 1, 2)
        _, pack = gather(self.net, batch, sizes)
        values = [torch.from_numpy(pack[k]) for k in ("voted", "basic", "info", "traces")]
        active = values[0][..., 5] > 0
        if not active.any():
            return []
        packed = [v[active] for v in values]
        resized = torch.from_numpy(pack["sizes"]).float()[:, None, :].expand(-1, MAX_BOXES_PER_VIEW, -1)[active]
        edges, confidence = describe(*packed, resized)
        index = active.nonzero()[:, 0]
        ratio = torch.tensor([im.size for im in images], dtype=torch.float64)[index] / resized.double()
        keys = [ids[j] for j in index.tolist()]
        voted = packed[0]
        categories = [self.categories[int(i)].category_id for i in voted[:, 4].tolist()]
        boxes, quality = adjust(voted, *self.strip(edges), resized, confidence)
        return rows(keys, categories, boxes, self.match.scores(quality), ratio)

    def coco_batch(self, images, image_ids):
        """Return full-precision COCO rows, retaining input order and empty results."""
        if not 1 <= len(images) <= self.max_batch_size:
            raise ValueError("E60 requires batches of 1 to 8 images")
        if len(images) != len(image_ids) or len(set(image_ids)) != len(images):
            raise ValueError("Expected one unique image ID per image")
        output = {key: [] for key in image_ids}
        inputs, ids = [], []
        for image, key in zip(images, image_ids, strict=True):
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            if min(rgb.size) < 1:
                raise ValueError("Expected a non-empty image")
            # Test the original pixels. Even a single changed channel keeps the normal path.
            if rgb.getcolors(maxcolors=1) is None:
                inputs.append(rgb)
                ids.append(key)
        if inputs:
            for item in self._decoded(inputs, ids):
                output[item["image_id"]].append(item)
        return [sorted(items, key=lambda row: -row["score"]) for items in output.values()]

    def predict_batch(self, images, score, *, input_size=None):
        if input_size not in (None, SIDE):
            raise ValueError("E60 requires input size 640")
        results = []
        for items in self.coco_batch(images, range(len(images))):
            predictions = []
            for item in items:
                x, y, w, h = item["bbox"]
                predictions.append(Prediction(
                    self._indices[item["category_id"]], item["score"], (x, y, x + w, y + h)
                ))
            results.append(predictions)
        return results
