"""Checkout adapter for VV Pyramid checkpoints, native inference and COCO fine-tuning."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks import search32_net as net
from benchmarks.search32_data import _sample
from tools.bundle32 import plan
from tools.night09 import sha
from volokitin_vision import register_adapter
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.detectors import Category, Prediction
from volokitin_vision.detectors.device import resolve_device

FORMAT = "vv-pyramid/1"


def initialize(categories, seed, source=None):
    """Reuse shared parameters and localization rows, remapping class rows by exact name."""
    spec = source.spec if source else plan()["models"]["p000"]
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = net.Pyramid(
            spec, [c.name for c in categories], [c.category_id for c in categories]
        )
    if source is not None:
        old = {name: i for i, name in enumerate(source.classes)}
        state = model.state_dict()
        for key, tensor in source.state_dict().items():
            if key.startswith("heads.") and key.split(".")[2] == "2":
                state[key][-5:].copy_(tensor[-5:])
                for cat in categories:
                    if cat.name in old:
                        state[key][cat.head_index].copy_(tensor[old[cat.name]])
            else:
                state[key].copy_(tensor)
    return model


def _update(model, samples, optimizer):
    pixels, target = (torch.from_numpy(np.stack(rows)) for rows in zip(*samples))
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    loss = net.objective(
        model(pixels.permute(0, 3, 1, 2).to(device)), target.to(device), model.spec
    )
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


class Trainer:
    def __init__(self, device):
        self.device = device

    @property
    def categories(self):
        raise ValueError("Train VV Pyramid or supply --checkpoint")

    def fit(self, dataset, output_dir, settings):
        if (
            settings["input_size"] is not None
            or settings["tile_size"] != 1024
            or settings["overlap"] != 192
            or settings["min_visibility"] != 0.25
            or settings["min_side"] != 1.0
        ):
            raise ValueError(
                "VV Pyramid uses its own native sampling. Omit RF tiling options"
            )
        if not any(frame.boxes for frame in dataset.train):
            raise ValueError("Training requires labeled objects")
        seed = settings["seed"]
        model = initialize(dataset.categories, seed, getattr(self, "model", None)).to(
            self.device
        )
        by_id = {cat.category_id: cat.head_index + 1 for cat in dataset.categories}
        order = list(dataset.train)
        rng = random.Random(seed)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=settings["lr"], weight_decay=0.0005
        )
        losses = []
        for _ in range(settings["epochs"]):
            batch = []
            rng.shuffle(order)
            for frame in order:
                boxes = tuple((by_id[k], box) for k, box in frame.boxes)
                labeled = SimpleNamespace(boxes=boxes, ignored=())
                with read_frame(frame.path) as rgb:
                    if pixel_digest(rgb) != frame.pixel_sha256:
                        raise ValueError("Training image changed after validation")
                    # One focused view for every labeled center and one random view.
                    for focus in [b for _, b in boxes] + [None]:
                        sample = _sample(
                            labeled,
                            rgb,
                            rng,
                            model.spec,
                            4 if focus is None else 2,
                            focus=focus,
                            classes=len(by_id),
                        )
                        batch.append(sample)
                        if len(batch) == settings["batch_size"]:
                            losses.append(_update(model, batch, optimizer))
                            batch.clear()
            if batch:
                losses.append(_update(model, batch, optimizer))
        path = output_dir / "model.pt"
        net.write_state(
            path,
            {
                "format": FORMAT,
                "spec": model.spec,
                "classes": list(model.classes),
                "class_ids": list(model.class_ids),
                "weights": model.state_dict(),
            },
        )
        trained = Detector(path, self.device)
        meta = {
            "format": FORMAT,
            "backend": trained.backend,
            "settings": settings,
            "device": self.device,
            "torch": str(torch.__version__),
            "categories": [asdict(c) for c in dataset.categories],
            "parent_sha256": getattr(self, "weights_sha256", None),
            "spec": model.spec,
            "train_sha256": [f.pixel_sha256 for f in dataset.train],
        }
        return trained, meta, {"loss": losses, "steps": len(losses)}


class Detector(Trainer):
    backend = "vv-pyramid"
    version = "1"
    max_detections = 500
    fixed_inference = (4, 0.5)

    def __init__(self, path, device, *, people=False):
        super().__init__(device)
        self.weights_sha256 = sha(path)
        self.model = net.load(path, device)
        self.people = people
        if people and self.model.classes != net.CLASSES:
            raise ValueError("pyramid-person requires a VisDrone checkpoint")
        categories = tuple(
            Category(k, name, i)
            for i, (k, name) in enumerate(
                zip(self.model.class_ids, self.model.classes, strict=True)
            )
        )
        self._categories = (Category(1, "person", 0),) if people else categories

    @property
    def categories(self):
        return self._categories

    def synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def predict_frame(self, image, score):
        by_id = {cat.category_id: cat.head_index for cat in self.categories}
        rows = net.predict(
            self.model,
            np.asarray(image),
            people=self.people,
            batch=self.fixed_inference[0],
        )
        return [
            Prediction(by_id[d.category_id], d.score, d.xyxy)
            for d in rows
            if d.score > score
        ]

    def frame_stats(self):
        return {
            "pyramid_spec": self.model.spec,
            "pyramid_core": net.CORE,
            "pyramid_halo": net.HALO,
            "pyramid_person": self.people,
            "pyramid_batch": self.fixed_inference[0],
            "pyramid_iou": self.fixed_inference[1],
            "pyramid_top_k": self.max_detections,
        }


def create(*, device, weights, checkpoint, people=False):
    selected = resolve_device(device)
    path = checkpoint or weights
    if path:
        return Detector(Path(path).expanduser(), selected, people=people)
    if people:
        raise ValueError("Supply the VisDrone --checkpoint")
    return Trainer(selected)


def main():
    from volokitin_vision.cli import main as cli

    register_adapter("pyramid", create)
    register_adapter("pyramid-person", lambda **kw: create(**kw, people=True))
    return cli()


if __name__ == "__main__":
    raise SystemExit(main())
