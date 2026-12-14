"""Paired integer-translation training on the frozen Pilot 09 training split."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from . import detail09 as train09, detail09_net as net, phase12, scale11
from volokitin_vision.datasets.coco import _load_split

WEIGHTS = {"control": 0., "consistent": .25}
SEEDS = (42, 17, 91)
STEPS = 3000
SIDE = 160
FORMAT = "vv-shift13/1"


def shift(rng):
    """Sample a nonzero 2D stride residue, then choose its signed representatives."""
    phase = rng.randrange(1, 16)
    return tuple(v-4 if v and rng.random() < .5 else v for v in (phase % 4, phase // 4))


def crop(pixels, boxes, x, y, flip):
    """Keep box order (source identity) through translation and reflection."""
    h, w = pixels.shape[:2]
    l, t, r, b = max(0, x), max(0, y), min(w, x+SIDE), min(h, y+SIDE)
    sample = np.full((SIDE, SIDE, 3), 128, dtype=np.uint8)
    sample[t-y:b-y, l-x:r-x] = pixels[t:b, l:r]
    local = [(l-x, t-y, r-x, b-y) for l, t, r, b in boxes]
    if flip:
        sample = sample[:, ::-1]
        local = [(SIDE-r, t, SIDE-l, b) for l, t, r, b in local]
    return sample, local


def unique_cells(boxes):
    """Use only the unambiguous primary cells reserved by detail09_net.encode."""
    m, n = net.HALO//net.STRIDE, SIDE//net.STRIDE
    cells = {}
    for idx, (l, t, r, b) in enumerate(boxes):
        i, j = int((l+r)//(2*net.STRIDE)), int((t+b)//(2*net.STRIDE))
        if m <= i < n-m and m <= j < n-m:
            cells[idx] = (j, i)
    frequency = Counter(cells.values())
    return {k: v for k, v in cells.items() if frequency[v] == 1}


def links(a, b, slot):
    """Pair by source box index, independently of the order of assigned cells."""
    first, second = unique_cells(a), unique_cells(b)
    return [(slot, *cell, *second[key]) for key, cell in first.items() if key in second]


def batch(loaded, positives, rng, step, anchor):
    samples, targets, indices, shifts = [], [], [], []
    for pair in range(3):
        positive = (step+pair) % 2 == 0
        frame = rng.choice(positives) if positive else rng.randrange(len(loaded))
        pixels, boxes = loaded[frame]
        if positive:
            l, t, r, b = rng.choice(boxes)
            x = int((l+r)/2)-rng.randrange(net.HALO+8, SIDE-net.HALO-8)
            y = int((t+b)/2)-rng.randrange(net.HALO+8, SIDE-net.HALO-8)
        else:
            x = rng.randrange(pixels.shape[1])-SIDE//2
            y = rng.randrange(pixels.shape[0])-SIDE//2
        flip = rng.random() < .5
        dx, dy = shift(rng)
        a, boxes_a = crop(pixels, boxes, x, y, flip)
        b, boxes_b = crop(pixels, boxes, x-dx, y-dy, flip)
        samples.extend((a, b))
        targets.extend(net.encode(v, SIDE, anchor) for v in (boxes_a, boxes_b))
        indices.extend(links(boxes_a, boxes_b, pair*2))
        shifts.append((-dx if flip else dx, dy))
    return (np.stack(samples), np.stack(targets), np.asarray(indices, dtype=np.int64).reshape(-1, 5),
            np.asarray(shifts, dtype=np.int8))


def consistency(raw, target, paired):
    """The difference of residuals cancels both the known shift and cell-origin change."""
    if not paired.numel():
        return raw.sum()*0
    slot, y1, x1, y2, x2 = paired.unbind(1)

    def errors(s, y, x):
        out = raw[s, :, y, x]
        residual = net.geometry(out[:, 1:])-target[s, 1:, y, x]
        return torch.cat((residual, out[:, :1].sigmoid()), dim=1)

    return F.smooth_l1_loss(errors(slot, y1, x1), errors(slot+1, y2, x2),
                            beta=.25, reduction="sum") / len(paired)


def train(frames, seed, method, folder, steps=STEPS):
    if (steps < 1 or method not in WEIGHTS or seed not in SEEDS or net.STRIDE != 4
            or net.HALO != 32 or train09.SIDE != SIDE or train09.BATCH != 6):
        raise ValueError("Invalid training configuration")
    positives = [i for i, f in enumerate(frames) if f.boxes]
    loaded = [(train09._pixels(f), [box for _, box in f.boxes]) for f in frames]
    anchor = net.training_anchor(frames)
    rng = random.Random(seed)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = net.CenterNet09("detail", anchor)
    initial = scale11.state_hash(model)
    batches = hashlib.sha256()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history, counts = [], Counter()
    paired_count = 0
    for step in range(steps):
        rgb, truth, pairs, moves = batch(loaded, positives, rng, step, anchor)
        for array in (rgb, truth, pairs, moves):
            batches.update(array.nbytes.to_bytes(8, "little"))
            batches.update(array)
        counts.update(int((y % 4)*4 + x % 4) for x, y in moves)
        paired_count += len(pairs)
        target = torch.from_numpy(truth)
        lr = .002*(.1+.9*.5*(1+math.cos(math.pi*step/steps)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        raw = model(torch.from_numpy(rgb).permute(0, 3, 1, 2))
        detection = net.objective(raw, target)
        penalty = consistency(raw, target, torch.from_numpy(pairs))
        loss = detection+WEIGHTS[method]*penalty
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step == 0 or (step+1) % 100 == 0 or step+1 == steps:
            history.append(dict(step=step+1, loss=loss.item(), detection=detection.item(),
                                consistency=penalty.item(), learning_rate=lr))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    spec = dict(format=FORMAT, seed=seed, method=method, weight=WEIGHTS[method], steps=steps,
                anchor=anchor, initial_sha256=initial, final_sha256=scale11.state_hash(model),
                train_sha256=train09._identity(frames), batches_sha256=batches.hexdigest(),
                paired_count=paired_count, phase_counts=[counts[i] for i in range(16)])
    path = folder/"model.pt"
    with path.open("xb") as stream:
        torch.save(dict(spec=spec, weights=model.state_dict()), stream)
    report = dict(**spec, history=history, torch=str(torch.__version__), checkpoint_sha256=phase12.sha(path),
                  parameters=sum(p.numel() for p in model.parameters()))
    train09._write(folder/"report.json", report)
    return report


def restore(folder, train_frames):
    """Bind the saved weights to their arm, sampler, source split and training report."""
    report = json.loads((folder/"report.json").read_bytes())
    path = folder/"model.pt"
    if phase12.sha(path) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest changed")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    spec = payload["spec"]
    if (spec["format"] != FORMAT or spec["method"] not in WEIGHTS or spec["seed"] not in SEEDS
            or spec["weight"] != WEIGHTS[spec["method"]] or spec["steps"] != STEPS
            or spec["train_sha256"] != scale11.TRAIN or spec["train_sha256"] != train09._identity(train_frames)
            or tuple(spec["anchor"]) != net.training_anchor(train_frames)
            or any(report.get(k) != v for k, v in json.loads(json.dumps(spec)).items())):
        raise ValueError("Incompatible checkpoint metadata or training data")
    model = net.CenterNet09("detail", tuple(spec["anchor"]))
    model.load_state_dict(payload["weights"], strict=True)
    if scale11.state_hash(model) != spec["final_sha256"]:
        raise ValueError("Restored tensors changed")
    return model.eval(), report


def run(dataset, seed, method, folder):
    categories, frames = _load_split((dataset/"train").resolve(strict=True))
    if ([(c.category_id, c.name) for c in categories] != [(1, "person")]
            or train09._identity(frames) != scale11.TRAIN):
        raise ValueError("Expected Pilot 09 training data")
    train(frames, seed, method, folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--method", choices=WEIGHTS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    phase12.new_folder(args.output, run, args.dataset, args.seed, args.method)


if __name__ == "__main__":
    main()
