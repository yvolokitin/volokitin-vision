"""Connect the research checkpoint to the existing native-frame detector API."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.detectors import Category, Detection, Prediction
from volokitin_vision.inference import predict
from volokitin_vision.tiling import nms
from .detail_net import DetailNet


class DetailDetector:
    """Single-image inference with model-owned refinement and suppression."""

    backend = "vv-detail"
    version = "1"
    max_detections = 500

    def __init__(self, path, *, device="cpu", fraction=0.25):
        if not 0 <= fraction <= 1:
            raise ValueError("Invalid refinement fraction")
        self.device = str(device)
        self.model = DetailNet.load(path, map_location=self.device)
        self.fraction = fraction
        self.categories = tuple(Category(cid, name, i) for i, (cid, name) in
                                enumerate(zip(self.model.category_ids, self.model.category_names, strict=True)))
        self.dtype = str(self.model.head.weight.dtype)
        self.weights_sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        self.runtime = dict(tile_size=self.model.tile_size, fraction=fraction, nms_iou=0.5,
                            candidate_limit=self.max_detections)

    @property
    def adapter(self):
        return self

    def synchronize(self):
        if self.device.startswith("cuda"):
            torch.cuda.synchronize(self.device)
        elif self.device == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def predict_frame(self, image, score):
        side = self.model.tile_size
        self.tile_count = math.ceil(image.width / side) * math.ceil(image.height / side)
        tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1)
        pred = self.model(tensor, budget=math.ceil(self.tile_count * self.fraction))
        self.selected = pred.selected
        lookup = {c.category_id: c for c in self.categories}
        window = (0, 0, *image.size)
        candidates = [Detection(d["category_id"], lookup[d["category_id"]].name, d["score"],
                                d["xyxy"], 0, window)
                      for d in self.model.decode(pred, score, self.max_detections)]
        return [Prediction(lookup[d.category_id].head_index, d.score, d.xyxy)
                for d in nms(candidates, 0.5)]

    def predict(self, source, **options):
        result = predict(self, source, **options)
        result.stats.update(internal_tiles=self.tile_count, refined=list(self.selected),
                            refinement_fraction=self.fraction)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--score", type=float, default=0.5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    detector = DetailDetector(args.weights, device=args.device, fraction=args.fraction)
    detector.predict(args.image, score=args.score).save_json(args.output)
