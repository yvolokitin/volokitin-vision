"""Controlled adaptation on fixed draws of native UAVid and SeaDronesSee training frames."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image

from volokitin_vision.datasets.coco import _load_split
from volokitin_vision.detectors import Category
from . import vision17

PERSON = (Category(1, "person", 0),)
SEEDS = (42, 17, 91)


def draw(frames, seed, size):
    """Nested draws, starting with positives in two groups. Never read validation labels."""
    if size > len(frames) or size not in (2, 10, 50):
        raise ValueError("Invalid training draw")
    groups = defaultdict(list)
    for f in frames:
        groups[dict(f.groups)["group_id"]].append(f)
    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    result = []
    for key in keys:
        rng.shuffle(groups[key])
        positive = next((f for f in groups[key] if f.boxes), None)
        if positive is not None and len(result) < 2:
            result.append(positive)
            groups[key].remove(positive)
    if len(result) < 2:
        raise ValueError("Need two distinct groups with positive examples")
    while len(result) < size:
        rng.shuffle(keys)
        for key in keys:
            if groups[key] and len(result) < size:
                result.append(groups[key].pop())
    return tuple(result)


def target_data(root, task, seed, size):
    from . import detail09
    categories, frames = _load_split(root/task/"train")
    if categories != PERSON or task not in ("uav", "sea"):
        raise ValueError("Expected Pilot 09 person training data")
    if task == "sea":
        frames = draw(frames, seed, size)
    elif size != 5 or len(frames) != size:
        raise ValueError("Expected the five UAVid training frames")
    info = dict(image_ids=[f.image_id for f in frames], groups=[dict(f.groups)["group_id"] for f in frames],
                source_sha256=detail09._identity(frames), objects=sum(len(f.boxes) for f in frames))
    return [(detail09._pixels(f), [(0, box) for _, box in f.boxes], []) for f in frames], info


def coco_data(root):
    """Use a reproducible person subset of COCO train2017, with crowd regions masked."""
    path = root/"annotations/vv19_person_train256.json"
    values = json.loads(path.read_bytes())
    objects, crowds = defaultdict(list), defaultdict(list)
    for a in values["annotations"]:
        x, y, w, h = a["bbox"]
        if a["category_id"] != 1 or min(w, h) <= 0:
            raise ValueError("Invalid person annotation")
        box = (x, y, x+w, y+h)
        if a["iscrowd"]:
            crowds[a["image_id"]].append(box)
        else:
            objects[a["image_id"]].append((0, box))
    samples = []
    digest = hashlib.sha256(path.read_bytes())
    ids = []
    for f in values["images"]:
        index = f["id"]
        name = f"{index:012d}.jpg"
        if f["file_name"] != name or not objects[index]:
            raise ValueError("Unexpected COCO training image")
        with Image.open(root/"train2017"/name) as image:
            if image.size != (f["width"], f["height"]):
                raise ValueError("Changed dimensions")
            rgb = np.array(image.convert("RGB"))
        digest.update(rgb)
        samples.append((rgb, objects[index], crowds[index]))
        ids.append(index)
    if len(ids) != 256 or len(set(ids)) != 256 or set(ids) != objects.keys():
        raise ValueError("Expected 256 distinct COCO training images")
    return samples, dict(image_ids=ids, source_sha256=digest.hexdigest(),
                         objects=sum(map(len, objects.values())), crowds=sum(map(len, crowds.values())))


def prepare_coco(root, path):
    with (root/"annotations/instances_train2017.json").open() as f:
        source = json.load(f)
    eligible = {a["image_id"] for a in source["annotations"] if a["category_id"] == 1
                and not a["iscrowd"] and a["area"] > 0 and min(a["bbox"][2:]) > 0}
    keys = sorted(eligible, key=lambda i: hashlib.sha256(f"vv19:{i}".encode()).hexdigest())[:256]
    selected = set(keys)
    lookup = {f["id"]: f for f in source["images"]}
    data = dict(info=source["info"], licenses=source["licenses"], images=[lookup[k] for k in keys],
                categories=[c for c in source["categories"] if c["id"] == 1],
                annotations=[a for a in source["annotations"] if a["image_id"] in selected and a["category_id"] == 1])
    with path.open("x") as stream:
        print(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False), file=stream)


def parent_info(path, seed):
    from volokitin_vision.detectors import spatial
    if path is None:
        return None, "scratch", None
    spec = json.loads((path.parent/"report.json").read_bytes())
    if (spec["seed"] != seed or spec["mode"] != "detail" or spec["checkpoint_sha256"] != spatial.digest(path)):
        raise ValueError("Parent model or seed mismatch")
    model, categories = spatial.restore(path)
    if categories == PERSON and spec.get("task") == "coco" and spec["frames"] == 256 and spec["steps"] == 1200:
        origin = "coco"
    elif categories == vision17.CATEGORIES and spec["frames"] == 6471 and spec["steps"] == 6471:
        origin = "vis"
    else:
        raise ValueError("Parent is not a full experiment checkpoint")
    return (model, categories), origin, spec["checkpoint_sha256"]


def train(root, task, size, seed, output, parent=None):
    import torch
    from volokitin_vision.detectors import spatial
    source, origin, parent_hash = parent_info(parent, seed)
    if task == "coco":
        if source is not None or size != 256:
            raise ValueError("Expected COCO pretraining from scratch")
        images, info = coco_data(root)
        steps, batch = 1200, 8
    else:
        images, info = target_data(root, task, seed, size)
        steps, batch = 1000, 6
    model = spatial.initialize(PERSON, seed, "detail", source)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    rng = random.Random(seed)
    positives = [i for i, (_, boxes, _) in enumerate(images) if boxes]
    history = []
    batches = hashlib.sha256()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    for step in range(steps):
        samples = []
        for i in range(batch):
            positive = i % 2 == 0
            idx = rng.choice(positives) if positive else rng.randrange(len(images))
            rgb, target = spatial.crop(*images[idx], rng, 1, positive=positive)
            samples.append((rgb, target))
            batches.update(np.ascontiguousarray(rgb))
            batches.update(target)
        lr = .002*(.1+.9*.5*(1+math.cos(math.pi*step/steps)))
        value = spatial.update(model, optimizer, samples, lr)
        if step == 0 or (step+1) % 100 == 0:
            history.append(dict(step=step+1, loss=value, lr=lr, seconds=time.perf_counter()-start))
            print(json.dumps(history[-1], allow_nan=False), flush=True)
    checkpoint = output/"model.pt"
    spatial.save(checkpoint, model, PERSON)
    metadata = dict(checkpoint_sha256=spatial.digest(checkpoint), mode="detail", task=task, seed=seed, steps=steps,
                    origin=origin, parent_sha256=parent_hash, batch=batch, device="cpu", frames=len(images),
                    parameters=sum(p.numel() for p in model.parameters()), torch=str(torch.__version__),
                    batches_sha256=batches.hexdigest(), history=history, seconds=time.perf_counter()-start, **info)
    vision17.write(output/"report.json", metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--task", choices=("coco", "uav", "sea"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--parent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    train(**vars(args))
