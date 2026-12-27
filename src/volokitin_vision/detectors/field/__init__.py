"""VV Field full-resolution adapter. Inference and fine-tuning are entirely local."""

from __future__ import annotations

import hashlib
import io
import pickle
from pathlib import Path

import torch

from .. import Category, Prediction
from .decode import checked, infer
from .net import build, validate_record

DEFAULT = {"views": [(1.0, 0)], "quality": 1.0, "iou": 0.45, "vote": 0.0, "power": 0.0}
VIS_NAMES = (
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
)


def metadata(record):
    names = record["names"]
    ids = record.get("category_ids", list(range(1, len(names) + 1)))
    person = record.get("person", False)
    if type(person) is not bool or (person and tuple(names) != VIS_NAMES):
        raise ValueError("Unexpected category merge")
    if (
        not isinstance(ids, (tuple, list))
        or len(ids) != len(names)
        or any(type(i) is not int or i < 0 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Expected one distinct nonnegative ID per class")
    categories = tuple(
        Category(i, n, k) for k, (i, n) in enumerate(zip(ids, names, strict=True))
    )
    return (Category(1, "person", 0),) if person else categories


def _read_checkpoint(path):
    """Hash the same snapshot used for decoding, including during an atomic replacement."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Expected a local VV Field checkpoint: {path}")
    with path.open("rb") as stream:
        blob = stream.read(160 * 2**20 + 1)
    if not 1 <= len(blob) <= 160 * 2**20:
        raise ValueError("Expected a VV Field checkpoint of at most 160 MiB")
    record = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    return record, hashlib.sha256(blob).hexdigest()


class Detector:
    backend = "VV Field"
    version = "1"
    dtype = "float32"
    fixed_inference = (4, 0.5)
    max_detections = 500

    def __init__(self, path, device, *, snapshot=None):
        self.device = device
        try:
            record, self.weights_sha256 = _read_checkpoint(path) if snapshot is None else snapshot
            validate_record(record)
            self.categories = metadata(record)
            self.recipe = checked(record.get("recipe", DEFAULT))
            self.person = record.get("person", False)
            self.architecture = record["format"]
            self.step = record["step"]
            self.net = (
                build(record).eval().to(device, memory_format=torch.channels_last)
            )
        except (
            pickle.UnpicklingError,
            RuntimeError,
            ValueError,
            TypeError,
            EOFError,
            KeyError,
            IndexError,
        ) as exc:
            raise ValueError(f"Cannot restore VV Field from {path}: {exc}") from exc

    def synchronize(self):
        if self.device == "mps":
            torch.mps.synchronize()
        if self.device == "cuda":
            torch.cuda.synchronize()

    def frame_stats(self):
        return {
            "field_architecture": self.architecture,
            "field_step": self.step,
            "field_person": self.person,
            "field_recipe": self.recipe,
        }

    def predict_frame(self, image, score):
        out = infer(self.net, image, self.recipe, person=self.person)
        w, h = image.size
        return [
            Prediction(int(k), s, (max(0.0, x), max(0.0, y), min(w, r), min(h, b)))
            for x, y, r, b, k, s in out.tolist()
            if s > score and x < r and y < b
        ]

    def optimize_cpu(self):
        """Create a separate inference-only predictor for a single native R50 view."""
        from .grouped import GroupedCPU

        return GroupedCPU(self)

    def fit(self, dataset, output_dir, settings):
        from .train import fit

        return fit(self, dataset, output_dir, settings)


def create(*, device="auto", weights=None, checkpoint=None):
    from ..device import resolve_device

    if (weights is None) == (checkpoint is None):
        raise ValueError("VV Field requires one trusted local --checkpoint or --weights file")
    device = resolve_device(device)
    path = Path(weights if checkpoint is None else checkpoint).expanduser()
    try:
        record, sha256 = _read_checkpoint(path)
        if not isinstance(record, dict):
            raise ValueError("Invalid VV Field checkpoint")
        if record.get("format") == "vv-field-0.4.0":
            from .v04 import FieldDetector

            with torch.random.fork_rng(devices=[]):
                return FieldDetector(record, sha256, device)
        if record.get("format") == "VV-Field-E60/research-1":
            from .v05 import FieldDetector as E60Detector

            with torch.random.fork_rng(devices=[]):
                return E60Detector(record, sha256, device)
    except (pickle.UnpicklingError, RuntimeError, TypeError, EOFError, KeyError,
            ValueError, IndexError) as exc:
        raise ValueError(f"Cannot restore VV Field from {path}: {exc}") from exc
    return Detector(path, device, snapshot=(record, sha256))
