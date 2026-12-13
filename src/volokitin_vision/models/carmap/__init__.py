"""Opt-in Songdo models. The historical implementation lives in the vv package."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

SELECTOR_SHA256 = "a355ecfd46962edaa782b46b7cb211e1c9a714cafe6fe47df8cfb7d9a0acb8f8"
CANDIDATE = "six_support_edge_thread"


class VVCarMap:
    """Load the original m4-selector108 CNN on CPU for the VV-Car4K profile."""

    def __init__(self, checkpoint: str | Path):
        payload = Path(checkpoint).read_bytes()
        if hashlib.sha256(payload).hexdigest() != SELECTOR_SHA256:
            raise ValueError("VV-Car4K requires the original m4-selector108 selector.pt")
        from vv.selector import load_weights

        self._network = load_weights(BytesIO(payload))

    def heatmap(self, image: Image.Image) -> np.ndarray:
        """Return relative car-centre priorities, not class probabilities."""
        from vv.selector import heatmap

        return heatmap(self._network, image.convert("RGB"))

    def detect_car4k(self, detector, image: Image.Image) -> np.ndarray:
        """Run the Pilot 04b candidate with a caller-provided RF-DETR Small COCO.

        Each row contains x1, y1, x2, y2 and the score. As in the original
        protocol the caller supplies the correctly oriented, full-sized frame.
        """
        if sorted(image.size) != [2160, 3840]:
            raise ValueError("VV-Car4K expects a 3840 × 2160 or 2160 × 3840 frame")
        labels = getattr(detector, "class_names", ())
        if len(labels) != 80 or list(labels[:3]) != ["person", "bicycle", "car"]:
            raise ValueError("Expected RF-DETR Small with COCO class names")
        from vv.inference04b import detect

        boxes, _, _, _ = detect(detector, self._network, image.convert("RGB"), CANDIDATE, 8)
        return boxes
