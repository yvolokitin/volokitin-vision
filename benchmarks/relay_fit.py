"""Fit a VV Relay head from local train2017 tensors. No teacher model is loaded.

Point --cache at the directory containing index.json and states.npy.
Each row packs (state, corner logits, cxcywh) for depths 3 and 4, followed
by the 80 teacher logits. Boxes and logits from depth 4 supply supervision.
The historical --assignment sampled mode matches only after subsampling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from tools.fieldnext_split import TRAIN_SHA256
from tools.night09 import encode, sha
from volokitin_vision.detectors.device import resolve_device
from volokitin_vision.export import write_json

from .query_fit import targets
from .query_source import sample, training_data
from .relay_head import RelayHead, distill, evidence

LAYOUT = (192, 132, 4, 192, 132, 4, 80)
IMAGES = 12288
SAMPLING_SEED = 1512
SEED = 5133
EPOCHS = 14
ASSIGNMENTS = ("full", "sampled")


def inputs(states, depth):
    if depth not in (3, 4):
        raise ValueError("Expected decoder depth 3 or 4")
    start = 3 * (depth - 3)
    return states.split(LAYOUT, -1)[start : start + 3]


def _cache(folder):
    index = folder / "index.json"
    path = folder / "states.npy"
    raw = index.read_bytes()
    m = json.loads(raw)
    ids = m["ids"]
    if (
        m["part"] != "train"
        or len(ids) != IMAGES
        or any(type(i) is not int for i in ids)
        or len(set(ids)) != IMAGES
        or not re.fullmatch("[0-9a-f]{64}", m["origin"])
        or sha(path) != m["sha"]
    ):
        raise ValueError("Expected intact Relay training cache")
    arr = np.load(path, mmap_mode="c", allow_pickle=False)
    if arr.shape != (IMAGES, 300, sum(LAYOUT)) or arr.dtype != np.float32:
        raise ValueError("Unexpected Relay state layout")
    provenance = {
        "index_sha256": hashlib.sha256(raw).hexdigest(),
        "cache_sha256": m["sha"],
        "origin_sha256": m["origin"],
        "ids_sha256": hashlib.sha256(encode(ids)).hexdigest(),
        "labels_sha256": TRAIN_SHA256,
    }
    return ids, torch.from_numpy(arr), provenance


def _indices(batch, rng):
    # Keep the original argsort tie ordering and random draw shape.
    order = batch[..., -80:].amax(-1).argsort(-1, descending=True)
    offsets = torch.rand(len(batch), 236, generator=rng).argsort(-1)[:, :16]
    return torch.cat([order[:, :64], order[:, 64:].gather(1, offsets)], -1)


def _gather(batch, indices):
    return batch.gather(1, indices[..., None].expand(-1, -1, batch.shape[-1]))


def prepare(data, ids, states, assignment="full"):
    """Keep 64 leaders and 16 tail queries per image with aligned targets."""
    if assignment not in ASSIGNMENTS or len(states) != len(ids) or not ids:
        raise ValueError("Invalid Relay assignment or number of images")
    keys = set(ids)
    images = {im["id"]: im for im in data["images"] if im["id"] in keys}
    annotations = defaultdict(list)
    for ann in data["annotations"]:
        if ann["image_id"] in keys:
            annotations[ann["image_id"]].append(ann)
    rows = torch.empty((len(ids), 80, sum(LAYOUT)), dtype=torch.float32)
    labels = torch.empty((len(ids), 80, 85), dtype=torch.float32)
    rng = torch.Generator().manual_seed(SAMPLING_SEED)
    for start in range(0, len(ids), 48):
        section = slice(start, start + 48)
        block, group = states[section], ids[section]
        if not torch.isfinite(block).all():
            raise ValueError("Nonfinite Relay state")
        subset = {
            "images": [images[k] for k in group],
            "annotations": [a for k in group for a in annotations[k]],
        }
        # A query omitted from SGD can still own a GT. Match the entire set
        # first so dropping that query cannot turn a duplicate into a TP.
        if assignment == "full":
            truth = targets(subset, group, block)
        indices = _indices(block, rng)
        selected = _gather(block, indices)
        rows[section] = selected
        labels[section] = (
            _gather(truth, indices)
            if assignment == "full"
            else targets(subset, group, selected)
        )
        if not torch.isfinite(labels[section]).all():
            raise ValueError("Nonfinite Relay supervision")
    return rows, labels


def _features(rows, depth):
    features = torch.empty((*rows.shape[:2], 324), dtype=rows.dtype)
    for src, dst in zip(rows.split(128), features.split(128), strict=True):
        state, corners, boxes = inputs(src, depth)
        dst.copy_(
            torch.cat([state, evidence(corners, boxes), boxes, src[..., -84:]], -1)
        )
        if not torch.isfinite(dst).all():
            raise ValueError("Nonfinite Relay features")
    return features


def train(rows, labels, depth, device):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    head = RelayHead()
    head.fit_projection(
        (inputs(block, depth)[0], block[..., -80:]) for block in rows.split(128)
    )
    feats = _features(rows, depth).to(device)
    truth = labels.to(device)
    head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, EPOCHS, eta_min=0.00008
    )
    loss = []
    for epoch in range(EPOCHS):
        values = []
        for idx in torch.randperm(len(feats), generator=gen).split(64):
            idx = idx.to(device)
            state, ctx, boxes, target_boxes, logits = feats.index_select(0, idx).split(
                (192, 44, 4, 4, 80), -1
            )
            outputs = head.decode(state, ctx, boxes)
            cost = distill(outputs, logits, target_boxes, truth.index_select(0, idx))
            optimizer.zero_grad(set_to_none=True)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 3.0, error_if_nonfinite=True
            )
            optimizer.step()
            values.append(cost.detach())
        scheduler.step()
        loss.append(torch.stack(values).mean().item())
        if not math.isfinite(loss[-1]):
            raise ValueError("Nonfinite Relay loss")
        print(depth, epoch + 1, loss[-1], flush=True)
    head.eval().cpu()
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Nonfinite Relay weights")
    return head, loss


def fit(cache, root, depth, output, *, device="cpu", assignment="full"):
    if depth not in (3, 4) or assignment not in ASSIGNMENTS:
        raise ValueError("Invalid Relay experiment")
    if device not in ("cpu", "mps", "cuda"):
        raise ValueError("Choose an explicit cpu, mps or cuda device")
    if device != "cpu":
        resolve_device(device)
    if output.exists():
        raise FileExistsError(output)
    ids, states, provenance = _cache(cache)
    data = training_data(root)
    if ids != sample(data, "train", IMAGES):
        raise ValueError("Changed train2017 sample or image order")
    rows, labels = prepare(data, ids, states, assignment)
    del data, states
    positive = int((labels[..., :80] > 0).sum())
    if not positive:
        raise ValueError("No positive Relay labels")
    print("targets", assignment, positive, flush=True)
    head, loss = train(rows, labels, depth, device)
    record = {
        **provenance,
        "seed": SEED,
        "depth": depth,
        "epochs": EPOCHS,
        "loss": loss,
        "trainable": sum(p.numel() for p in head.parameters()),
        "training": len(ids),
        "assignment": assignment,
        "sampling_seed": SAMPLING_SEED,
        "positives": positive,
        "device": device,
        "torch": str(torch.__version__),
    }
    output.mkdir(parents=True, exist_ok=False)
    file = output / "head.pt"
    with file.open("xb") as f:
        torch.save({"state": head.state_dict(), **record}, f)
    report = {**record, "sha": sha(file)}
    write_json(output / "fit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--depth", type=int, choices=(3, 4), required=True)
    parser.add_argument("--assignment", choices=ASSIGNMENTS, default="full")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    fit(**vars(args))


if __name__ == "__main__":
    main()
