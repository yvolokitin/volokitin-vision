"""Source-checkout inference with the frozen Pilot 22 head and RF-DETR Small.

python -m benchmarks.vote_adapter pack FITS/cross-42.pt head.vvpt
python -m benchmarks.vote_adapter predict INPUT --adapter votes-rf --checkpoint head.vvpt

Packing requires the matching JSON training record. Inference uses only
the exported head and published RF-DETR Small COCO weights. People only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import struct
import sys

import torch

from volokitin_vision import load_model, register_adapter
from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.tiling import grid
from . import baselines18, fusion21, transfer25, vismetric17, votes22


FORMAT = "vv-vote/1"
VIS_WEIGHTS = "1c556817f9a4ae1662a2331dd4c8c8de7a403f4de4c666f90fbb9c3762c22258"


def load_head(path):
    if path is None:
        raise ValueError("Supply the cross-view checkpoint from Pilot 22")
    path = Path(path).expanduser()
    if path.suffix == ".vvpt":
        try:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
                stream.seek(0)
                record = torch.load(stream, weights_only=True, map_location="cpu")
            if (not isinstance(record, dict) or record["format"] != FORMAT
                    or type(record["seed"]) is not int or record["seed"] not in (42, 17, 91)
                    or record["base"] != baselines18.WEIGHTS["rf"]):
                raise ValueError("Wrong detector or vote format")
            head = votes22.from_state(record["state"], True)
            return head, dict(seed=record["seed"], checkpoint=digest, cross=True)
        except (KeyError, TypeError, RuntimeError, EOFError, IndexError, struct.error, pickle.UnpicklingError) as exc:
            raise ValueError("Invalid VV vote checkpoint") from exc
    meta = json.loads(path.with_suffix(".json").read_bytes())
    if not isinstance(meta, dict) or type(meta.get("seed")) is not int or "manifest" not in meta:
        raise ValueError("Missing or invalid Pilot 22 training record")
    seed = meta["seed"]
    if path.name != f"cross-{seed}.pt" or seed not in (42, 17, 91):
        raise ValueError("Use cross-42.pt, cross-17.pt or cross-91.pt together with its JSON")
    return votes22.restore(path.parent, "cross", seed, meta["manifest"])


def pack(source, output):
    head, info = load_head(source)
    if output.suffix != ".vvpt" or source.suffix != ".pt":
        raise ValueError("Supply the raw .pt and a new .vvpt output")
    record = dict(format=FORMAT, seed=info["seed"], base=baselines18.WEIGHTS["rf"],
                  parent=info["checkpoint"], state=head.state_dict())
    with output.open("xb") as stream:
        torch.save(record, stream)


class VisDroneVotes:
    """Direct ten-class Pilot 22 inference. Supply a local H2 adapter as in pilot21.md."""

    backend = "H2-DETR-S VisDrone + VV cross-view head"
    version = "pilot22/1"
    categories = tuple(Category(i+1, name, i) for i, name in enumerate(vismetric17.CLASSES))
    max_detections = 500
    fixed_inference = (4, .5)

    def __init__(self, base, head):
        self.base = base
        self.head, self.meta = head
        if (base.weights_sha256 != VIS_WEIGHTS or not self.head.cross
                or self.head.training or not self.meta["cross"]):
            raise ValueError("Expected VisDrone H2-DETR-S and a trained VV vote head")
        self.device = base.device
        self.weights_sha256 = hashlib.sha256((base.weights_sha256+self.meta["checkpoint"]).encode()).hexdigest()

    def synchronize(self):
        self.base.synchronize()

    def frame_stats(self):
        return dict(h2_weights=self.base.weights_sha256, h2_version=self.base.version,
                    vote_weights=self.meta["checkpoint"], vote_seed=self.meta["seed"],
                    vote_device="cpu", h2_inputs=5, h2_input_size=640, vote_iou=.5)

    def predict_frame(self, image, score):
        rows = fusion21.proposals(self.base, image)
        rows = rows[(rows[:, 2:4] > rows[:, :2]).all(1)]
        if not len(rows) or not (rows[:, 4] > .005).any():
            return []
        refined = votes22.refine(votes22.features(rows, image.size), image.size, self.head)
        return [Prediction(int(c), float(p), (l, t, r, b))
                for l, t, r, b, p, c, _ in refined if p > score]


class VoteDetector:
    """Five 640 inputs per grid window, one shared refinement head on CPU."""

    backend = "RF-DETR Small + VV cross-view head"
    version = "pilot22/1"
    categories = (Category(1, "person", 0),)
    max_detections = 500
    fixed_inference = (4, .5)  # Common API defaults. The five views form one internal batch.

    def __init__(self, base, head, *, adaptive=False):
        self.base = base
        self.head, self.meta = head
        if (base.weights_sha256 != baselines18.WEIGHTS["rf"] or not self.head.cross
                or self.head.training or not self.meta["cross"]):
            raise ValueError("Expected RF-DETR Small COCO and a trained cross-view head")
        self.device = base.device
        self.adaptive = adaptive
        if adaptive:
            self.version = "pilot27/1"
        self.weights_sha256 = hashlib.sha256((base.weights_sha256+self.meta["checkpoint"]).encode()).hexdigest()
        self.windows = 0
        self.inputs = 0
        self.chosen = []

    def synchronize(self):
        self.base.synchronize()

    def frame_stats(self):
        return dict(rf_weights=self.base.weights_sha256, vote_weights=self.meta["checkpoint"],
                    vote_seed=self.meta["seed"], vote_device="cpu", vote_windows=self.windows,
                    rf_inputs=self.inputs, rf_max_batch=4 if self.adaptive else 5,
                    rf_input_size=640, vote_iou=.5, extra_windows=self.chosen)

    def predict_frame(self, image, score):
        regions = grid(*image.size, 1024, 192)
        self.windows = len(regions)
        if self.adaptive:
            from .budget27 import online
            result, self.chosen, self.inputs = online(image, self.base, self.head, 4)
        else:
            self.chosen = list(range(self.windows))
            self.inputs = 5*self.windows
            rows = (transfer25.propose(image.crop(window), self.base, "rf") for window in regions)
            result = transfer25.resolve(rows, regions, {"cross": (self.head, self.meta)}, only_head=True)["cross"]
        return [Prediction(0, d.score, d.xyxy) for d in result if d.score > score]


def create(*, device, weights, checkpoint, adaptive=False):
    if weights is not None:
        raise ValueError("Supply --checkpoint for VV and use the RF-DETR cache for the base")
    if checkpoint is None or Path(checkpoint).suffix != ".vvpt":
        raise ValueError("Use the pack command to create a standalone .vvpt head")
    head = load_head(checkpoint)
    return VoteDetector(load_model(device=device).adapter, head, adaptive=adaptive)


if __name__ == "__main__":
    from volokitin_vision.cli import main
    from functools import partial

    torch.set_num_threads(2)
    if sys.argv[1:2] == ["pack"]:
        parser = argparse.ArgumentParser(description="Export a VV vote head")
        parser.add_argument("source", type=Path)
        parser.add_argument("output", type=Path)
        args = parser.parse_args(sys.argv[2:])
        pack(args.source, args.output)
    else:
        register_adapter("votes-rf", create)
        register_adapter("votes-budget", partial(create, adaptive=True))
        main()
