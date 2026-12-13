"""Connect the research checkpoint to the existing native-frame detector API."""
from __future__ import annotations

from dataclasses import asdict
import pickle
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from . import Category, Detection, Prediction
from ..inference import predict
from ..tiling import nms
from .detail_net import DetailNet
from .device import resolve_device
from ..datasets.coco import pixel_digest, read_frame


def create(*, device, weights, checkpoint):
    if weights is not None:
        raise ValueError("DetailNet has no pretrained weights. Use --checkpoint after training.")
    device = resolve_device(device)
    if checkpoint is None:
        return DetailTrainer(device)
    return DetailDetector(Path(checkpoint).expanduser(), device=device)


class DetailTrainer:
    """Train the experimental network from scratch, one full frame per forward."""

    def __init__(self, device):
        self.device = device

    @property
    def categories(self):
        raise ValueError("Train DetailNet first, then supply its --checkpoint")

    def fit(self, dataset, output_dir, settings):
        if settings["input_size"] is not None:
            raise ValueError("DetailNet owns its input geometry")
        if not any(frame.boxes for frame in dataset.train):
            raise ValueError("DetailNet needs positive training examples")
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(settings["seed"])
            model = DetailNet(tuple(c.category_id for c in dataset.categories),
                              category_names=tuple(c.name for c in dataset.categories),
                              tile_size=settings["tile_size"]).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
        losses = []
        size = settings["batch_size"]
        for _ in range(settings["epochs"]):
            for start in range(0, len(dataset.train), size):
                group = dataset.train[start:start + size]
                optimizer.zero_grad(set_to_none=True)
                for frame in group:
                    with read_frame(frame.path) as rgb:
                        if pixel_digest(rgb) != frame.pixel_sha256:
                            raise ValueError("Training frame changed after validation")
                        pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1)
                    loss = model.loss(model(pixels), [(cid, *box) for cid, box in frame.boxes])["total"]
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite DetailNet training loss")
                    (loss / len(group)).backward()
                    losses.append(loss.detach().item())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        checkpoint = output_dir / "model.pt"
        model.save(checkpoint)
        trained = DetailDetector(checkpoint, device=self.device)
        config = {k: settings[k] for k in ("epochs", "lr", "seed", "batch_size", "tile_size", "require_groups")}
        metadata = dict(backend=trained.backend, format="vv-detail/1", settings=config,
                        categories=[asdict(c) for c in dataset.categories], device=self.device,
                        torch=str(torch.__version__), train_sha256=[f.pixel_sha256 for f in dataset.train])
        return trained, metadata, {"loss_per_frame": losses}


class DetailDetector:
    """Single-image inference with model-owned refinement and suppression."""

    backend = "vv-detail"
    version = "1"
    max_detections = 500

    def __init__(self, path, *, device="cpu", fraction=0.25):
        if not 0 <= fraction <= 1:
            raise ValueError("Invalid refinement fraction")
        self.device = str(device)
        try:
            self.model = DetailNet.load(path, map_location=self.device)
        except (pickle.UnpicklingError, EOFError, IndexError, KeyError, TypeError, AttributeError) as exc:
            raise ValueError("Invalid DetailNet checkpoint") from exc
        self.fraction = fraction
        self.categories = tuple(Category(cid, name, i) for i, (cid, name) in
                                enumerate(zip(self.model.category_ids, self.model.category_names, strict=True)))
        self.dtype = str(self.model.head.weight.dtype)
        with Path(path).open("rb") as stream:
            self.weights_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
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
        return predict(self, source, **options)

    def frame_stats(self):
        return dict(internal_tiles=self.tile_count, refined=list(self.selected),
                    refinement_fraction=self.fraction)
