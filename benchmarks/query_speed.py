"""Paired VV Query and D-FINE-S latency from decoded RGB to CPU COCO detections."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import query_bundle as bundle
from . import query_source as source
from .field32_bootstrap import VAL_SHA, require
from .field32_speed import summarize

PANEL = 128
WARMUP = 8
ORDERS = (("query", "control"), ("control", "query"))


def decode(root):
    """Keep the original COCO pixel orientation and finish JPEG decoding upfront."""
    labels = root / "annotations/instances_val2017.json"
    require(sha(labels) == VAL_SHA, "Expected original COCO val2017 labels")
    data = json.loads(labels.read_bytes())
    images = sorted(data["images"], key=lambda im: im["id"])
    require(
        len(images) == 5000
        and sorted(c["id"] for c in data["categories"]) == source.IDS,
        "Expected all COCO val2017 images and classes",
    )
    del data
    panel = []
    for row in images[:PANEL]:
        name = f"{row['id']:012d}.jpg"
        require(row["file_name"] == name, "Unexpected COCO filename")
        payload = (root / "val2017" / name).read_bytes()
        with Image.open(io.BytesIO(payload)) as image:
            require(
                image.format == "JPEG" and image.size == (row["width"], row["height"]),
                "Unexpected COCO image format or dimensions",
            )
            frame = image.convert("RGB")
        panel.append((row["id"], frame, hashlib.sha256(payload).hexdigest()))
    return panel


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def predict(detector, role, key, rgb, side, device):
    image = rgb.resize((side, side), Image.Resampling.BILINEAR)
    values = source.pixel_values([np.asarray(image)], device)
    if role == "control":
        out = detector(values)
        scores = out.intermediate_logits[:, -1]
        boxes = out.intermediate_reference_points[:, -1]
    else:
        scores, boxes = detector(values)
    return source.detections(key, rgb.size, scores[0].cpu(), boxes[0].cpu())


@torch.inference_mode()
def measure(query, control, panel, device):
    """Compare batch-one requests in both orders for every predecoded image."""
    require(
        len(panel) == PANEL
        and all(a[0] < b[0] for a, b in pairwise(panel))
        and not query.training
        and not control.training,
        "Expected two evaluation models and the ordered RGB panel",
    )
    models = {"query": query, "control": control}
    for i in range(WARMUP):
        key, frame, _ = panel[i % len(panel)]
        for role in ORDERS[i % 2]:
            predict(models[role], role, key, frame, query.side, device)
            synchronize(device)

    samples = []
    for repeat, order in enumerate(ORDERS):
        for key, frame, digest in panel:
            for position, role in enumerate(order):
                detector = models[role]
                synchronize(device)
                start = time.perf_counter_ns()
                rows = predict(detector, role, key, frame, query.side, device)
                synchronize(device)
                elapsed = (time.perf_counter_ns() - start) * 1e-9
                require(len(rows) == 100, "Expected 100 ranked COCO detections")
                samples.append(
                    {
                        "model": role,
                        "repeat": repeat,
                        "position": position,
                        "image_id": key,
                        "jpeg_sha256": digest,
                        "width": frame.width,
                        "height": frame.height,
                        "count": len(rows),
                        "seconds": elapsed,
                    }
                )
                del rows
    return samples


def run(root, origin, checkpoint, output, device):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new speed output directory")
    import transformers

    digest = sha(checkpoint)
    panel = decode(root)
    query = bundle.load(checkpoint, device)
    control = source.load_source(origin, device)
    samples = measure(query, control, panel, device)
    require(
        sha(checkpoint) == digest
        and sha(origin / "model.safetensors") == source.WEIGHTS
        and sha(origin / "config.json") == source.CONFIG,
        "Model files changed during the benchmark",
    )
    summary = {
        "format": "vv-query-speed/1",
        "device": device,
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "transformers": transformers.__version__,
        "labels_sha256": VAL_SHA,
        "checkpoint_sha256": digest,
        "source_sha256": source.WEIGHTS,
        "source_config_sha256": source.CONFIG,
        "source_revision": source.REVISION,
        "images": PANEL,
        "batch": 1,
        "side": query.side,
        "maxDets": 100,
        "warmup_per_model": WARMUP,
        "order_per_image": ORDERS,
        "scope": "Decoded RGB, bilinear square resize, tensor transfer, model, CPU top 100 COCO rows. No file I/O or JSON encoding.",
    }
    for role, name, model in (
        ("query", f"VV Query {query.kind}", query),
        ("control", "D-FINE-S Objects365+COCO", control),
    ):
        times = [s["seconds"] for s in samples if s["model"] == role]
        require(len(times) == PANEL * len(ORDERS), "Missing timing samples")
        summary[role] = {
            "name": name,
            "parameters": sum(p.numel() for p in model.parameters()),
            **summarize(times),
        }
    output.mkdir(parents=True, exist_ok=False)
    stream = output / "samples.jsonl"
    with stream.open("x", encoding="utf-8") as f:
        for row in samples:
            print(json.dumps(row, allow_nan=False), file=f)
    summary["samples_sha256"] = sha(stream)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "origin", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
