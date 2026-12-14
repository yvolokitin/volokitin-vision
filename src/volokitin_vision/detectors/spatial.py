"""Streaming native-resolution inference and training for VV Spatial."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from itertools import islice
import math
from pathlib import Path
import pickle
import random
import struct

import numpy as np
import torch

from . import Category, Detection, Prediction
from .device import resolve_device
from .spatial_net import CORE, HALO, STRIDE, SpatialNet, decode, encode, objective
from ..datasets.coco import pixel_digest, read_frame
from ..tiling import nms

FORMAT = "vv-spatial/1"
LIMIT = 500
SIDE = 192


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, model, categories):
    record = dict(format=FORMAT, mode=model.mode, categories=[asdict(c) for c in categories],
                  weights={k: v.cpu() for k, v in model.state_dict().items()})
    with path.open("xb") as file:
        torch.save(record, file)


def _validate_weights(model, weights):
    # load_state_dict can cast mismatched tensors and synthesize missing
    # BatchNorm counters for legacy checkpoints. Neither is valid in v1.
    expected = model.state_dict()
    if not isinstance(weights, dict) or weights.keys() != expected.keys():
        raise ValueError("Incomplete or unexpected spatial weights")
    for key, reference in expected.items():
        value = weights[key]
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.shape != reference.shape or value.dtype != reference.dtype
                or value.device.type != "cpu" or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid spatial tensor: {key}")
        if key.endswith(("running_var", "num_batches_tracked")) and (value < 0).any():
            raise ValueError(f"Invalid spatial BatchNorm state: {key}")


def restore(path):
    try:
        record = torch.load(path, weights_only=True, map_location="cpu")
        if record["format"] != FORMAT:
            raise ValueError("Wrong detector format")
        cats = tuple(Category(**c) for c in record["categories"])
        if (not cats or len({c.category_id for c in cats}) != len(cats)
                or len({c.name for c in cats}) != len(cats)
                or any(type(c.category_id) is not int or c.category_id < 0
                       or not isinstance(c.name, str) or not c.name or c.name != c.name.strip()
                       or type(c.head_index) is not int or c.head_index != i for i, c in enumerate(cats))):
            raise ValueError("Invalid spatial labels")
        with torch.random.fork_rng(devices=[]):
            model = SpatialNet(len(cats), record["mode"]).float()
        _validate_weights(model, record["weights"])
        model.load_state_dict(record["weights"], strict=True)
    except (AttributeError, KeyError, TypeError, RuntimeError, EOFError, IndexError,
            pickle.UnpicklingError, struct.error) as e:
        raise ValueError(f"Invalid VV Spatial checkpoint: {path}") from e
    return model.eval(), cats


def initialize(categories, seed, mode="detail", source=None):
    """Reuse shared layers and class rows with matching names. Never mutate the parent."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = SpatialNet(len(categories), mode).float()
    if source is not None:
        previous, old_cats = source
        if previous.mode != mode:
            raise ValueError("Incompatible spatial feature mode")
        state = model.state_dict()
        old = {c.name: c.head_index for c in old_cats}
        for key, tensor in previous.state_dict().items():
            if key.startswith("classifier.1."):
                for cat in categories:
                    if cat.name in old:
                        state[key][cat.head_index].copy_(tensor[old[cat.name]])
            else:
                state[key].copy_(tensor)
    return model


def blocks(pixels):
    h, w = pixels.shape[:2]
    side = CORE+2*HALO
    for y in range(0, h, CORE):
        for x in range(0, w, CORE):
            l, t = max(0, x-HALO), max(0, y-HALO)
            r, b = min(w, x+CORE+HALO), min(h, y+CORE+HALO)
            patch = np.full((side, side, 3), 128, np.uint8)
            a, z = l-x+HALO, t-y+HALO
            patch[z:z+b-t, a:a+r-l] = pixels[t:b, l:r]
            yield (x, y, min(w-x, CORE), min(h-y, CORE)), patch


@torch.inference_mode()
def detect(model, pixels, categories, score=0., batch=4):
    if model.training or batch < 1 or not 0 <= score <= 1 or model.classes != len(categories):
        raise ValueError("Invalid spatial evaluation settings")
    h, w = pixels.shape[:2]
    stream = enumerate(blocks(pixels))
    device = next(model.parameters()).device
    candidates = []
    while items := list(islice(stream, batch)):
        rgb = torch.from_numpy(np.stack([v for _, (_, v) in items])).permute(0, 3, 1, 2).to(device)
        sizes = [block[2:] for _, (block, _) in items]
        values = decode(model(rgb), sizes).cpu()
        for (idx, ((x, y, bw, bh), _)), entries in zip(items, values.tolist(), strict=True):
            for head, confidence, a, b, dx, dy in entries:
                if not all(map(math.isfinite, (confidence, a, b, dx, dy))):
                    raise ValueError("Nonfinite spatial detection")
                if confidence <= score:
                    continue
                category = categories[int(head)]
                cx, cy = x+a, y+b
                box = max(0., cx-dx/2), max(0., cy-dy/2), min(w, cx+dx/2), min(h, cy+dy/2)
                if box[0] < box[2] and box[1] < box[3]:
                    region = (max(0, x-HALO), max(0, y-HALO), min(w, x+bw+HALO), min(h, y+bh+HALO))
                    candidates.append(Detection(category.category_id, category.name, confidence, box, idx, region))
    return nms(candidates, .5)[:LIMIT]


def crop(pixels, boxes, ignored, rng, classes, *, positive=True, side=SIDE, focus=None):
    """Supervise original centers with unclipped sizes and a fixed context halo."""
    h, w = pixels.shape[:2]
    if positive and boxes:
        _, (l, t, r, b) = rng.choice(boxes if focus is None else focus)
        x = int((l+r)*.5)-rng.randrange(HALO+4, side-HALO-4)
        y = int((t+b)*.5)-rng.randrange(HALO+4, side-HALO-4)
    else:
        x = rng.randrange(w)-side//2
        y = rng.randrange(h)-side//2
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x+side, w), min(y+side, h)
    image = np.full((side, side, 3), 128, dtype=np.uint8)
    image[top-y:bottom-y, left-x:right-x] = pixels[top:bottom, left:right]
    flip = rng.random() < .5

    def move(rect):
        l, t, r, b = rect
        return (side+x-r, t-y, side+x-l, b-y) if flip else (l-x, t-y, r-x, b-y)

    labels = [(k, move(rect)) for k, rect in boxes]
    voids = [move(rect) for rect in ignored]
    observed = move((left, top, right, bottom))
    target = encode(labels, voids, side, classes, HALO, observed=observed)
    return image[:, ::-1] if flip else image, target


def update(model, optimizer, samples, lr):
    images, targets = (np.stack(t) for t in zip(*samples))
    device = next(model.parameters()).device
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    pixels = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
    loss = objective(model(pixels), torch.from_numpy(targets).to(device))
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite spatial loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


class Trainer:
    def __init__(self, device):
        self.device = device

    @property
    def categories(self):
        raise ValueError("Train VV Spatial or provide --checkpoint")

    def fit(self, dataset, output_dir, settings):
        if settings["input_size"] is not None:
            raise ValueError("VV Spatial operates on source pixels")
        if (settings["tile_size"], settings["overlap"], settings["min_visibility"], settings["min_side"]) != (
                1024, 192, .25, 1.):
            raise ValueError("VV Spatial owns crop geometry and supervision. Omit RF tiling options")
        if not any(frame.boxes for frame in dataset.train):
            raise ValueError("Training requires labeled objects")
        source = (self.model, self.categories) if isinstance(self, Detector) else None
        mode = source[0].mode if source else "detail"
        seed = settings["seed"]
        model = initialize(dataset.categories, seed, mode, source).to(self.device)
        by_id = {c.category_id: c.head_index for c in dataset.categories}
        rng = random.Random(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
        losses = []
        order = list(dataset.train)
        for _ in range(settings["epochs"]):
            rng.shuffle(order)
            samples = []
            for frame in order:
                with read_frame(frame.path) as rgb:
                    if pixel_digest(rgb) != frame.pixel_sha256:
                        raise ValueError("Training image changed after validation")
                    pixels = np.array(rgb)
                boxes = [(by_id[c], box) for c, box in frame.boxes]
                # Include each labeled center once plus one random crop per image.
                for k in range(len(boxes)+1):
                    pool = boxes if k == len(boxes) else [boxes[k]]
                    samples.append(crop(pixels, boxes, (), rng, len(by_id),
                                        positive=k != len(boxes), focus=pool))
                    if len(samples) == settings["batch_size"]:
                        losses.append(update(model, optimizer, samples, settings["lr"]))
                        samples = []
            if samples:
                losses.append(update(model, optimizer, samples, settings["lr"]))
        checkpoint = output_dir/"model.pt"
        save(checkpoint, model, dataset.categories)
        trained = Detector(checkpoint, self.device)
        meta = dict(format=FORMAT, backend=trained.backend, mode=mode, device=self.device,
                    torch=str(torch.__version__), categories=[asdict(c) for c in dataset.categories],
                    parent_sha256=getattr(self, "weights_sha256", None), settings=settings,
                    train_sha256=[f.pixel_sha256 for f in dataset.train])
        return trained, meta, dict(loss=losses, steps=len(losses))


class Detector(Trainer):
    backend = "vv-spatial"
    version = "1"
    max_detections = LIMIT
    fixed_inference = (4, .5)

    def __init__(self, checkpoint, device):
        super().__init__(device)
        self.model, self._categories = restore(checkpoint)
        self.model.to(device)
        self.weights_sha256 = digest(checkpoint)

    @property
    def categories(self):
        return self._categories

    def synchronize(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def predict_frame(self, image, score):
        by_id = {c.category_id: c.head_index for c in self.categories}
        rows = detect(self.model, np.asarray(image), self.categories, score)
        return [Prediction(by_id[d.category_id], d.score, d.xyxy) for d in rows]

    def frame_stats(self):
        return dict(spatial_mode=self.model.mode, spatial_core=CORE, spatial_halo=HALO,
                    spatial_stride=STRIDE, spatial_top_k=LIMIT,
                    spatial_batch=self.fixed_inference[0], spatial_iou=self.fixed_inference[1])


def create(*, device, weights, checkpoint):
    if weights is not None:
        raise ValueError("Use a VV Spatial --checkpoint for inference or fine-tuning")
    device = resolve_device(device)
    return Trainer(device) if checkpoint is None else Detector(Path(checkpoint).expanduser(), device)
