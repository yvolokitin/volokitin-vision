"""Evaluate people on Pilot 31 frames using an exported COCO-80 VV Field model.

The public native path applies its full multiclass frame budget before person
selection. Pilot 31 AP and the exclusive 0.25 operating point are both computed
from the saved, replayable predictions. Timings exclude image decoding.
"""

import argparse
import json
from pathlib import Path

from volokitin_vision import load_model
from volokitin_vision.detectors.rfdetr.classes import COCO
from volokitin_vision.export import write_json

from . import evidence31
from .transfer09 import sha


def manifest(model):
    adapter = model.adapter
    expected = [(i, c.category_id, c.name) for i, c in enumerate(COCO)]
    labels = [(c.head_index, c.category_id, c.name) for c in model.categories]
    if adapter.person or labels != expected:
        raise ValueError("Expected the complete COCO-80 Field vocabulary")
    if adapter.dtype != "float32" or adapter.max_detections != evidence31.LIMIT:
        raise ValueError("Expected FP32 Field with the native 500-detection budget")
    return {
        "sha256": adapter.weights_sha256,
        "step": adapter.step,
        "device": adapter.device,
        "mode": "fast" if len(adapter.recipe["views"]) == 1 else "quality",
        "recipe": adapter.recipe,
        "parameters": sum(p.numel() for p in adapter.net.parameters()),
        "task": "native",
        "dtype": adapter.dtype,
        "vocabulary": "COCO-80",
        "category_id": 1,
        "category": "person",
        "max_detections_before_filter": adapter.max_detections,
    }


def native(model, datasets, folder):
    predictions, timings = {}, {}
    for domain, data in datasets.items():
        dest = predictions[domain] = {}
        seconds = timings[domain] = []
        for frame in data.valid:
            result = model.predict(frame.path, mode="native", score=0.0)
            stats = result.stats
            if (
                (result.width, result.height) != (frame.width, frame.height)
                or stats["calls"] != 1
                or any(stats["dropped"].values())
                or len(result.detections) > evidence31.LIMIT
            ):
                raise ValueError(
                    f"Unexpected native output for {domain}/{frame.image_id}"
                )
            # COCO head 1 is bicycle. Never use VisDrone's two-head person merge.
            boxes = dest[frame.image_id] = [
                d for d in result.detections if (d.category_id, d.name) == (1, "person")
            ]
            seconds.append(stats["timings_ms"]["total"] / 1000)
            print(domain, frame.image_id, len(boxes), round(seconds[-1], 3), flush=True)

    raw = evidence31.pack(datasets, predictions)
    path = folder / "predictions.bin"
    with path.open("xb") as stream:
        stream.write(raw)
    scores = evidence31.summarize(datasets, raw)
    print(json.dumps(scores, allow_nan=False), flush=True)
    return {"seconds": timings, "native": scores, "predictions_sha256": sha(path)}


def run(args):
    model = load_model("field", checkpoint=args.checkpoint, device=args.device)
    plan = manifest(model)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "plan.json", plan)
    results = native(model, evidence31.cohorts(args.data), args.output)
    if sha(args.checkpoint) != plan["sha256"]:
        raise ValueError("Field checkpoint changed during evaluation")
    write_json(args.output / "report.json", {**plan, **results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--device", choices=("cpu", "mps", "cuda", "auto"), default="mps"
    )
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
