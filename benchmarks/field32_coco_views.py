"""Select COCO inference settings with an early checkpoint on unused train2017 images.

The 80-class continuation may later fit these images. Validation is never read
during selection. Hold the resulting settings fixed for the full checkpoint.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
from pathlib import Path

import torch
from PIL import Image

from volokitin_vision.detectors.field import Detector, decode
from volokitin_vision.detectors.field.net import digest

from .field32_all import WARMUP_SHA256
from .field32_coco import score
from .field32_person import DEMO_IDS

SCALES = (0.55, 0.75, 1.0, 1.35)


def plans():
    """Evaluate every 1–3 scale combination, mirror flag and valid consensus mode."""
    for size in range(1, 4):
        for scales in itertools.combinations(SCALES, size):
            for mirror in (False, True):
                views = [[s, flip] for s in scales for flip in range(1 + mirror)]
                recipe = {
                    "views": views,
                    "iou": 0.52,
                    "quality": 1.0,
                    "vote": 0.6,
                    "power": 3.0,
                }
                yield decode.checked(recipe)
                if len(views) > 1:
                    yield decode.checked({**recipe, "consensus": "soft-v1"})


def select(labels, folder, warm, count):
    if digest(warm) != WARMUP_SHA256:
        raise ValueError("Unexpected warm-up source list")
    copied = json.loads(warm.read_bytes())
    used = set(copied.values())

    def order(i):
        return hashlib.sha256(f"field-coco-views/{i}".encode()).digest()

    chosen = {}
    for i in sorted(labels.imgs, key=order):
        name = labels.imgs[i]["file_name"]
        if name != f"{i:012d}.jpg":
            raise ValueError("Unexpected COCO filename")
        if i in DEMO_IDS or name in copied:
            continue
        sha = digest(folder / name)
        if sha not in used:
            chosen[i] = sha
            used.add(sha)
        if len(chosen) == count:
            return chosen
    raise ValueError("Not enough distinct train images")


def panel(root, folder, subset):
    from pycocotools.coco import COCO

    labels = COCO(str(root / "annotations/instances_train2017.json"))
    if len(labels.imgs) != 118287 or len(labels.cats) != 80:
        raise ValueError("Expected complete train2017 labels")
    items = select(labels, folder, subset, 512)
    data = {
        "images": [labels.imgs[i] for i in items],
        "annotations": [r for r in labels.anns.values() if r["image_id"] in items],
        "categories": list(labels.cats.values()),
    }
    small = COCO()
    small.dataset = data
    small.createIndex()
    return small, items


def record(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def run(args):
    labels, images = panel(args.root, args.coco, args.subset)
    net = Detector(args.checkpoint, args.device)
    ids = [c.category_id for c in net.categories]
    expected = sorted((i, c["name"]) for i, c in labels.cats.items())
    if [(c.category_id, c.name) for c in net.categories] != expected:
        raise ValueError("Wrong detector vocabulary")
    if net.step != 44000:
        raise ValueError(
            "Use the early 12,000-step continuation of the 32,000-step R50"
        )
    candidates = list(plans())
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    plan = {
        "images": images,
        "subset_sha256": digest(args.subset),
        "source_sha256": net.weights_sha256,
        "candidates": candidates,
    }
    record(folder / "plan.json", plan)
    cache = {}
    views = list(itertools.product(SCALES, range(2)))
    for i, k in enumerate(images, 1):
        with Image.open(args.coco / labels.imgs[k]["file_name"]) as im:
            rgb = im.convert("RGB")
        by_view = {(s, f): decode.proposals(net.net, rgb, s, flip=f) for s, f in views}
        cache[k] = (rgb.size, by_view)
        if i % 32 == 0:
            print("predict", i, len(images), flush=True)
    table = []
    for index, recipe in enumerate(candidates):
        det = []
        for k, (size, saved) in cache.items():
            arrays = [saved[tuple(view)] for view in recipe["views"]]
            proposals = decode.combine(arrays, size, recipe)
            for x, y, r, b, category, s in proposals[:100].tolist():
                if s > 0:
                    det.append(
                        {
                            "image_id": k,
                            "category_id": ids[int(category)],
                            "score": s,
                            "bbox": [x, y, r - x, b - y],
                        }
                    )
        with contextlib.redirect_stdout(io.StringIO()):
            stats = score(labels, det, None)
        entry = {"index": index, "recipe": recipe, "metrics": stats}
        table.append(entry)
        record(folder / f"candidate-{index:02}.json", entry)
        print(index, len(candidates), round(stats["AP"], 4), flush=True)

    def best(rows):
        return max(rows, key=lambda r: r["metrics"]["AP"])

    single = best(row for row in table if len(row["recipe"]["views"]) == 1)
    overall = best(table)
    record(
        folder / "chosen.json",
        {
            "plan_sha256": digest(folder / "plan.json"),
            "single": single,
            "overall": overall,
        },
    )
    print(single, overall, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "coco", "checkpoint", "subset", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    torch.set_num_threads(2)
    run(parser.parse_args())
