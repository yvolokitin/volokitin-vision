"""Short CPU fit on native-resolution crops. No full-frame accuracy claim."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from volokitin_vision.datasets import load_dataset
from volokitin_vision.datasets.coco import read_frame
from volokitin_vision.tiling import iou
from .detail_net import DetailNet


def crops(frames, seed, side=192):
    """Sample up to two jittered small-object crops and one random control per frame."""
    rng = random.Random(seed)
    samples, skipped = [], 0
    for frame in frames:
        if min(frame.width, frame.height) < side:
            raise ValueError("Source smaller than the crop")
        anchors = [b for _, b in frame.boxes if (b[2]-b[0])*(b[3]-b[1]) < 1024]
        origins = [(rng.randrange(frame.width-side+1), rng.randrange(frame.height-side+1))]
        for box in rng.sample(anchors, min(2, len(anchors))):
            def start(a, b, size):
                return min(max(0, int((a+b)/2) - rng.randint(32, side-32)), size-side)

            origins.append((start(box[0], box[2], frame.width), start(box[1], box[3], frame.height)))
        with read_frame(frame.path) as rgb:
            for x, y in dict.fromkeys(origins):
                boxes, cells = [], set()
                for cat, (l, t, r, b) in frame.boxes:
                    l, t, r, b = max(l-x, 0), max(t-y, 0), min(r-x, side), min(b-y, side)
                    if r <= l or b <= t:
                        continue
                    cells.add((cat, int((l+r)//16), int((t+b)//16)))
                    boxes.append((cat, l, t, r, b))
                if len(cells) != len(boxes):
                    skipped += 1
                    continue
                image = torch.from_numpy(np.array(rgb.crop((x, y, x+side, y+side)))).permute(2, 0, 1)
                samples.append((image, boxes, [frame.image_id, x, y]))
    if not any(boxes for _, boxes, _ in samples):
        raise ValueError("No positive examples for the crop smoke test")
    return samples, skipped


@torch.inference_mode()
def probe(model, samples):
    """Top candidate among positives and false alerts on sampled negative controls."""
    model.eval()
    correct = positives = false_alerts = 0
    digest = hashlib.sha256()
    for image, truth, _ in samples:
        pred = model(image)
        out = model.decode(pred, threshold=0, limit=1)
        digest.update(json.dumps([pred.selected, out], sort_keys=True).encode())
        if truth:
            positives += 1
            if out and any(c == out[0]["category_id"] and iou(box, out[0]["xyxy"]) >= 0.5
                           for c, *box in truth):
                correct += 1
        elif out and out[0]["score"] > 0.5:
            false_alerts += 1
    return dict(pos_crops=positives, top1_iou50=correct, negative_crops=len(samples)-positives,
                negative_score_gt_half=false_alerts, sha256=digest.hexdigest())


def experiment(dataset, output, epochs=4, seed=17, hard_negatives=0):
    if epochs <= 0:
        raise ValueError("Set a positive epoch count")
    data = load_dataset(dataset)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    train, s1 = crops(data.train, seed)
    valid, s2 = crops(data.valid, seed+1)
    output.mkdir(parents=True, exist_ok=False)
    model = DetailNet(tuple(c.category_id for c in data.categories), tile_size=96, width=16,
                      category_names=tuple(c.name for c in data.categories))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    before = probe(model, valid)
    original = {k: v.detach().clone() for k, v in model.named_parameters()}
    history = []
    for _ in range(epochs):
        model.train()
        order = list(range(len(train)))
        rng.shuffle(order)
        values = []
        for i in order:
            image, truth, _ = train[i]
            optimizer.zero_grad(set_to_none=True)
            losses = model.loss(model(image), truth, hard_negatives=hard_negatives)
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            values.append({key: value.item() for key, value in losses.items()})
        history.append({key: sum(v[key] for v in values)/len(values) for key in values[0]})
    after = probe(model, valid)
    delta = {k: (v.detach()-original[k]).abs().max().item() for k, v in model.named_parameters()}
    model.save(output / "detail.pt")
    if probe(DetailNet.load(output / "detail.pt"), valid) != after:
        raise ValueError("Candidate round trip failed")
    report = dict(seed=seed, epochs=epochs, hard_negatives=hard_negatives,
                  torch=torch.__version__, parameters=sum(p.numel() for p in model.parameters()),
                  steps=epochs*len(train), classes={c.category_id: c.name for c in data.categories},
                  train_origins=[s[2] for s in train], valid_origins=[s[2] for s in valid],
                  collision_skips=[s1, s2], before=before, after=after, history=history, max_abs_updates=delta)
    (output / "detail.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--hard-negatives", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = experiment(**vars(args))
    print(result["steps"], result["before"], result["after"])
