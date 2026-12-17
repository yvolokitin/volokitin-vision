"""Class transfer from a VV Field detector. Each object gets a focused view each epoch."""

from __future__ import annotations

import random
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import torch

from ...datasets.coco import pixel_digest, read_frame
from . import Detector, multi, net


def matches(source, names):
    direct = {
        i: source.names.index(n) for i, n in enumerate(names) if n in source.names
    }
    if (
        "person" in names
        and "person" not in source.names
        and "pedestrian" in source.names
    ):
        direct[names.index("person")] = source.names.index("pedestrian")
    return direct


@torch.inference_mode()
def associate(source, dataset, names, by_id, seed):
    """Estimate a prior for renamed classes from training boxes alone.

    Align a labeled object to the middle of a stride-four cell at two
    sizes. Measure classification responses near its center. When there
    is no clear winner leave the new row randomly initialized.
    """
    from PIL import Image

    rng = random.Random(seed)
    matched = matches(source, names)
    selection = {i: [] for i in range(len(names)) if i not in matched}
    if not selection:
        return matched, {}
    for frame in dataset.train:
        for category, box in frame.boxes:
            i = by_id[category] - 1
            if i in selection:
                selection[i].append((frame, box))
    selected = {}
    for i, boxes in selection.items():
        for f, b in rng.sample(boxes, min(len(boxes), 20)):
            selected.setdefault(f, []).append((i, b))
    rows = {i: [] for i in selection}
    queue = []

    def measure():
        pixels = torch.from_numpy(np.stack([v for _, v in queue])).to(
            next(source.parameters()).device
        )
        result = source(pixels.permute(0, 3, 1, 2))
        levels = result if isinstance(result, list) else [result]
        score = []
        for logits, geometry in levels:
            p = logits.sigmoid() * geometry[:, 4:5].sigmoid()
            c = p.shape[-1] // 2
            score.append(p[:, :, c - 2 : c + 2, c - 2 : c + 2].flatten(2).amax(2))
        response = torch.stack(score).amax(0).cpu().numpy()
        for (i, _), values in zip(queue, response, strict=True):
            rows[i].append(values)
        queue.clear()

    for f, items in selected.items():
        with read_frame(f.path) as rgb:
            if pixel_digest(rgb) != f.pixel_sha256:
                raise ValueError("Training pixels changed")
            for i, (l, t, r, b) in items:
                x, y = (l + r) / 2, (t + b) / 2
                for pixels in (24, 56):
                    half = max(r - l, b - t) * 128 / pixels
                    patch = rgb.transform(
                        (256, 256),
                        Image.Transform.EXTENT,
                        (x - half, y - half, x + half, y + half),
                        Image.Resampling.BILINEAR,
                        fillcolor=(114, 114, 114),
                    )
                    queue.append((i, np.asarray(patch)))
                    if len(queue) == 4:
                        measure()
    if queue:
        measure()
    log = {}
    responses = {i: np.mean(obs, axis=0) for i, obs in rows.items() if obs}
    # Never initialize a renamed class from a row already matched by name.
    reserved = set(matched.values())
    for i, means in responses.items():
        others = [val for j, val in responses.items() if i != j]
        # A frequent response shared by unrelated targets supplies little
        # evidence of a match. Center it on the other classes' responses.
        margin = means - np.mean(others, axis=0) if others else means
        winner = int(np.argmax(margin))
        if winner not in reserved and means[winner] > 0.04 and margin[winner] > 0:
            matched[i] = winner
        log[names[i]] = {
            "objects": len(rows[i]) // 2,
            "responses": means.tolist(),
            "contrast": margin.tolist(),
        }
    return matched, log


def transfer(source, names, matched=None):
    """Copy common weights and the selected classification rows."""
    model = type(source)(names)
    if matched is None:
        matched = matches(source, names)
    state = model.state_dict()
    for key, value in source.state_dict().items():
        if key.startswith("classify.1.") or ".detect.1." in key:
            for i, j in matched.items():
                state[key][i].copy_(value[j])
        else:
            state[key].copy_(value)
    return model


def update(model, samples, opt, *, compact=False, rank_mix=0.0, bf16=False):
    device = next(model.parameters()).device
    pixels, target = [
        torch.from_numpy(np.stack(arr)).to(device) for arr in zip(*samples)
    ]
    opt.zero_grad(set_to_none=True)
    if bf16:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            preds = model(pixels.permute(0, 3, 1, 2))
    else:
        preds = model(pixels.permute(0, 3, 1, 2))
    loss = (
        multi.loss(preds, target, 1.0, compact=compact, rank_mix=rank_mix)
        if isinstance(model, multi.Multi)
        else net.objective(preds, target)
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 5.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    return float(loss.detach())


def fit(source, dataset, folder, settings):
    from .sample import sample

    if (
        settings["tile_size"],
        settings["overlap"],
        settings["min_side"],
        settings["min_visibility"],
    ) != (1024, 192, 1.0, 0.25):
        raise ValueError("VV Field manages its own crops. Omit tiling options")
    side = settings["input_size"] if settings["input_size"] is not None else 384
    if type(side) is not int or not 128 <= side <= 1024 or side % 32:
        raise ValueError("Expected input_size from 128 to 1024 in steps of 32")
    if not any(f.boxes for f in dataset.train):
        raise ValueError("No training annotations")
    seed = settings["seed"]
    rng = random.Random(seed)
    names = tuple(c.name for c in dataset.categories)
    by_id = {c.category_id: c.head_index + 1 for c in dataset.categories}
    matched, probe = associate(source.net, dataset, names, by_id, seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = transfer(source.net, names, matched)
    model = model.to(source.device, memory_format=torch.channels_last).train()
    model.stem.requires_grad_(False).eval()
    # Protect the population statistics of the source detector on tiny datasets.
    fixed_stats = len(dataset.train) < 100
    if fixed_stats:
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
    encoder = multi.encoder(model) if isinstance(model, multi.Multi) else net.labels
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=settings["lr"],
        weight_decay=0.01,
        foreach=False,
    )
    losses = []
    frames = list(dataset.train)
    for _ in range(settings["epochs"]):
        rng.shuffle(frames)
        batch = []
        for f in frames:
            boxes = [(by_id[k], b) for k, b in f.boxes]
            frame = SimpleNamespace(boxes=boxes, ignored=())
            with read_frame(f.path) as rgb:
                if pixel_digest(rgb) != f.pixel_sha256:
                    raise ValueError("Training pixels changed")
                focus = list(range(len(boxes))) + [None]
                rng.shuffle(focus)
                for obj in focus:
                    batch.append(
                        sample(
                            frame,
                            side,
                            rng,
                            encoder=encoder,
                            classes=len(names),
                            image=rgb,
                            focus=None if obj is None else boxes[obj][1],
                            priority=obj,
                        )
                    )
                    if len(batch) == settings["batch_size"]:
                        losses.append(update(model, batch, opt))
                        batch.clear()
        if batch:
            losses.append(update(model, batch, opt))
    path = folder / "model.pt"
    torch.save(
        {
            "format": source.architecture,
            "step": source.step + len(losses),
            "names": names,
            "category_ids": list(by_id),
            "state": model.state_dict(),
            "recipe": source.recipe,
        },
        path,
    )
    trained = Detector(path, source.device)
    config = {
        "backend": trained.backend,
        "architecture": source.architecture,
        "initial_rows": {names[i]: source.net.names[j] for i, j in matched.items()},
        "source_names": source.net.names,
        "association": probe,
        "fixed_batch_statistics": fixed_stats,
        "parent_sha256": source.weights_sha256,
        "categories": [asdict(c) for c in dataset.categories],
        "device": source.device,
        "torch": str(torch.__version__),
        "settings": settings,
        "side": side,
        "recipe": source.recipe,
        "training_pixels": [f.pixel_sha256 for f in frames],
    }
    return trained, config, {"loss": losses, "steps": len(losses)}
