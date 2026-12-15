"""Cache one native forward per COCO image, before class-wise suppression."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors.field.decode import proposals
from volokitin_vision.detectors.field.net import digest

from .field32_person import DEMO_IDS

LIMIT = 800
SEED = 5101


def select(data, split, count):
    images = sorted(data["images"], key=lambda f: f["id"])
    if split == "train2017":
        images = [im for im in images if im["id"] not in DEMO_IDS]
        if not 0 < count <= len(images):
            raise ValueError("Invalid training sample size")
        images = random.Random(SEED).sample(images, count)
    elif split != "val2017" or len(images) != 5000:
        raise ValueError("Expected complete val2017")
    if len({im["id"] for im in images}) != len(images):
        raise ValueError("Duplicate image IDs")
    return images


def run(args):
    model = load_model("field", checkpoint=args.checkpoint, device=args.device)
    adapter = model.adapter
    cats = [(c.category_id, c.name) for c in model.categories]
    if (
        len(cats) != 80
        or adapter.recipe["views"] != [[1.0, 0]]
        or adapter.recipe["quality"] != 1.0
    ):
        raise ValueError(
            "Expected a single native COCO-80 Field checkpoint with quality=1"
        )
    for split in ("train2017", "val2017"):
        labels = args.root / "annotations" / f"instances_{split}.json"
        data = json.loads(labels.read_bytes())
        if sorted((c["id"], c["name"]) for c in data["categories"]) != cats:
            raise ValueError("COCO vocabulary mismatch")
        images = select(data, split, args.train_images)
        del data
        folder = args.output / split
        folder.mkdir(parents=True, exist_ok=False)
        out = folder / "proposals.npy"
        cache = np.lib.format.open_memmap(
            out, "w+", np.float32, (len(images), LIMIT, 7)
        )
        records = []
        start = time.monotonic()
        for i, frame in enumerate(images):
            key = frame["id"]
            name = f"{key:012d}.jpg"
            if frame["file_name"] != name:
                raise ValueError("Unexpected COCO filename")
            src = (args.train if split == "train2017" else args.root / split) / name
            with Image.open(src) as raw:
                image = raw.convert("RGB")
            if image.size != (frame["width"], frame["height"]) or max(image.size) > 640:
                raise ValueError(f"Unexpected image size in {name}")
            det = proposals(adapter.net, image, limit=LIMIT)
            cache[i, : len(det)] = det
            records.append([key, *image.size, len(det)])
            if (i + 1) % 256 == 0:
                print(
                    split,
                    i + 1,
                    len(images),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
        cache.flush()
        del cache
        report = {
            "split": split,
            "seed": SEED,
            "images": records,
            "categories": cats,
            "checkpoint_sha256": adapter.weights_sha256,
            "parameters": sum(p.numel() for p in adapter.net.parameters()),
            "labels_sha256": digest(labels),
            "recipe": adapter.recipe,
            "proposals_sha256": digest(out),
            "device": adapter.device,
        }
        (folder / "manifest.json").write_text(json.dumps(report, indent=2))
        print(
            "Done", split, len(images), round(time.monotonic() - start, 1), flush=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "train", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--train-images", type=int, default=8192)
    parser.add_argument("--device", default="mps", choices=["cpu", "mps", "cuda"])
    run(parser.parse_args())
