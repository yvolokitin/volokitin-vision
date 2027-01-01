"""Transfer the four VV Field v0.4.0 detection heads to a COCO data set."""

from __future__ import annotations

import copy
import math
import random
from dataclasses import asdict

import numpy as np
import torch

from ....datasets.coco import Frame, pixel_digest, read_frame
from . import FORMAT, SIDE, VERSION, prepare
from .learn import MAX_BOXES, batch, loss
from .model import FieldNet


def _example(frame: Frame, indices):
    """Match the release letterbox and exclude tiny and crowd regions from negatives."""
    if len(frame.boxes) > MAX_BOXES:
        raise ValueError(f"{frame.path} exceeds {MAX_BOXES} annotations per image")
    with read_frame(frame.path) as rgb:
        if pixel_digest(rgb) != frame.pixel_sha256:
            raise ValueError(f"Image pixels changed since validation: {frame.path}")
        pixels, (sw, sh) = prepare(rgb)
    w, h = frame.width, frame.height
    targets = np.zeros((MAX_BOXES + 1, 6), np.float32)
    targets[0, 3:5] = sw, sh
    for i, (cid, (x1, y1, x2, y2)) in enumerate(frame.boxes):
        crowd = frame.crowd and frame.crowd[i]
        ignore = crowd or min((x2 - x1) * sw / w, (y2 - y1) * sh / h) < 2
        targets[i + 1] = (
            indices[cid],
            x1 * sw / w,
            y1 * sh / h,
            x2 * sw / w,
            y2 * sh / h,
            2 if ignore else 1,
        )
    return pixels, targets


def _transfer(net: FieldNet, names, categories):
    # The release trainer loads contiguous CPU tensors before device transfer.
    model = copy.deepcopy(net).to(device="cpu", memory_format=torch.contiguous_format)
    model.eval().requires_grad_(False)
    model.names_count = len(categories)
    index = {name: i for i, name in enumerate(names)}
    for head in model.heads:
        old = head.semantic[-1]
        new = torch.nn.Conv2d(old.in_channels, len(categories), 1)
        torch.nn.init.normal_(new.weight, std=0.01)
        torch.nn.init.constant_(new.bias, -5.0)
        with torch.no_grad():
            for i, (_, name) in enumerate(categories):
                if name in index:
                    j = index[name]
                    new.weight[i].copy_(old.weight[j])
                    new.bias[i].copy_(old.bias[j])
        head.semantic[-1] = new
    # Keep BatchNorm statistics fixed, even for one-image batches.
    model.heads.requires_grad_(True)
    return model


def _epoch(model, frames, indices, size, device, optimizer=None):
    total = 0.0
    seen = set()
    for i in range(0, len(frames), size):
        parts = [_example(f, indices) for f in frames[i : i + size]]
        images, mask, rows = batch(parts, device)
        seen.update(rows[..., 1][rows[..., 3] > 0].long().unique().tolist())
        with torch.set_grad_enabled(optimizer is not None):
            value, _ = loss(model(images), mask, rows)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite loss")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.heads.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
        total += float(value.detach()) * len(parts)
    split = "train" if optimizer is not None else "valid"
    if not seen:
        raise ValueError(f"No usable objects in {split} after resizing to {SIDE}")
    if optimizer is not None and len(seen) != model.names_count:
        missing = [cid for cid, index in indices.items() if index not in seen]
        raise ValueError(
            f"No non-crowd training object assigned at {SIDE} for category IDs {missing}"
        )
    return total / len(frames)


def fit(source, dataset, output_dir, settings):
    """Train a separate model. The caller validates splits and publishes the run."""
    from .. import create

    if (
        settings["tile_size"],
        settings["overlap"],
        settings["min_side"],
        settings["min_visibility"],
    ) != (1024, 192, 1.0, 0.25):
        raise ValueError("VV Field v0.4.0, v0.5.0 and v0.6.0 checkpoints train on whole images. Omit tiling options")
    side = settings["input_size"]
    if side is not None and (type(side) is not int or side != SIDE):
        raise ValueError(f"VV Field v0.4.0, v0.5.0 and v0.6.0 checkpoints require input_size={SIDE}")
    if not 1 <= len(dataset.categories) <= 512:
        raise ValueError("Expected 1 to 512 categories")

    categories = [(c.category_id, c.name) for c in dataset.categories]
    indices = {c.category_id: c.head_index for c in dataset.categories}
    names = [c.name for c in source.categories]
    training = list(dataset.train)
    seed, size, epochs = settings["seed"], settings["batch_size"], settings["epochs"]
    # MPS supports inference. Match the CPU/CUDA trainer in the standalone release.
    device = "cpu" if source.device == "mps" else source.device
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = _transfer(source.net, names, categories).to(device)
    optimizer = torch.optim.AdamW(model.heads.parameters(), lr=settings["lr"], weight_decay=0.01)
    history = []
    for epoch in range(1, epochs + 1):
        rng.shuffle(training)
        train_loss = _epoch(model, training, indices, size, device, optimizer)
        valid_loss = _epoch(model, dataset.valid, indices, size, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss})

    path = output_dir / "model.pt"
    torch.save(
        {
            "format": FORMAT,
            "version": VERSION,
            "categories": categories,
            "state": model.cpu().state_dict(),
        },
        path,
    )
    trained = create(device=source.device, checkpoint=path)
    config = {
        "backend": source.backend,
        "architecture": FORMAT,
        # The trained file is no release: its label matches what the adapter reports.
        "version": trained.version,
        "parent_version": source.version,
        "parent_sha256": source.weights_sha256,
        "categories": [asdict(c) for c in dataset.categories],
        "copied_classes": [name for _, name in categories if name in names],
        "fixed_batch_statistics": True,
        "source_device": source.device,
        "device": device,
        "torch": str(torch.__version__),
        "settings": settings,
        "side": SIDE,
        "train_images": len(training),
        "valid_images": len(dataset.valid),
        "training_pixels": [f.pixel_sha256 for f in dataset.train],
        "validation_pixels": [f.pixel_sha256 for f in dataset.valid],
    }
    return trained, config, {"history": history, "steps": epochs * math.ceil(len(training) / size)}
