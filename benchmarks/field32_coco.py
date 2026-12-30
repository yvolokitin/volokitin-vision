"""COCO val2017 on 80 classes or an explicitly marked person-only evaluation."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors.field.net import digest


def score(labels, data, category=1, *, breakdown=None):
    from pycocotools.cocoeval import COCOeval

    if not data:
        raise ValueError("Detector produced no COCO records")
    evaluator = COCOeval(labels, labels.loadRes(data), "bbox")
    if category is not None:
        evaluator.params.catIds = [category]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    if breakdown is not None:
        # precision is indexed by IoU, recall, category, area and maxDets.
        precision = evaluator.eval["precision"][:, :, :, 0, -1]
        for i, cid in enumerate(evaluator.params.catIds):
            valid = precision[:, :, i]
            valid = valid[valid > -1]
            breakdown.append(
                {
                    "category_id": int(cid),
                    "name": labels.cats[cid]["name"],
                    "ap": float(valid.mean()) * 100 if valid.size else None,
                }
            )
    keys = (
        "AP",
        "AP50",
        "AP75",
        "AP_S",
        "AP_M",
        "AP_L",
        "AR1",
        "AR10",
        "AR100",
        "AR_S",
        "AR_M",
        "AR_L",
    )
    return {
        name: 100 * float(metric)
        for name, metric in zip(keys, evaluator.stats, strict=True)
    }


def run(args):
    from pycocotools.coco import COCO

    labels = args.root / "annotations" / "instances_val2017.json"
    coco = COCO(str(labels))
    if len(coco.imgs) != 5000 or coco.cats[1]["name"] != "person":
        raise ValueError("Expected COCO val2017 with all 5000 images")
    model = load_model("field", checkpoint=args.checkpoint, device=args.device)
    if not callable(getattr(model.adapter, "predict_frame", None)):
        raise ValueError(
            "For VV Field v0.4.0 and v0.5.0 use volokitin-vision evaluate-coco "
            "--checkpoint field.pt --root /path/to/coco --output evaluation"
        )
    labels_by_head = [(c.category_id, c.name) for c in model.categories]
    expected = sorted((k, r["name"]) for k, r in coco.cats.items())
    if labels_by_head == [(1, "person")]:
        category = 1
    elif labels_by_head == expected and len(expected) == 80:
        category = None
    else:
        raise ValueError("Expected person or full 80-class COCO vocabulary")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "checkpoint_sha256": digest(args.checkpoint),
        "labels_sha256": digest(labels),
        "frames": len(coco.imgs),
        "category": "person" if category else "COCO-80",
        "maxDets": 100,
        "device": args.device,
        "recipe": model.adapter.recipe,
    }
    (args.output / "plan.json").write_text(json.dumps(manifest, indent=2))
    predictions = []
    t = time.monotonic()
    with (args.output / "predictions.jsonl").open("x") as out:
        for i, k in enumerate(sorted(coco.imgs), 1):
            item = coco.imgs[k]
            if item["file_name"] != f"{k:012d}.jpg":
                raise ValueError("Unexpected COCO filename")
            with Image.open(args.root / "val2017" / item["file_name"]) as im:
                image = im.convert("RGB")
            if image.size != (item["width"], item["height"]):
                raise ValueError("Unexpected COCO image size")
            # Raw JPEG orientation, as used in COCO annotations. No EXIF transform.
            items = model.adapter.predict_frame(image, 0.0)[:100]
            rows = []
            for det in items:
                x, y, r, b = det.xyxy
                rows.append(
                    {
                        "image_id": k,
                        "category_id": labels_by_head[det.head_index][0],
                        "bbox": [x, y, r - x, b - y],
                        "score": det.score,
                    }
                )
            predictions.extend(rows)
            print(json.dumps({"id": k, "rows": rows}, allow_nan=False), file=out)
            if i % 100 == 0:
                print(
                    manifest["category"], i, round(time.monotonic() - t, 1), flush=True
                )
    if getattr(args, "per_category", False):
        manifest["by_category"] = []
        stats = score(coco, predictions, category, breakdown=manifest["by_category"])
    else:
        stats = score(coco, predictions, category)
    manifest["metrics"] = stats
    manifest["predictions_sha256"] = digest(args.output / "predictions.jsonl")
    (args.output / "report.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False)
    )
    print(stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "output", "checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--per-category", action="store_true")
    torch.set_num_threads(2)
    run(parser.parse_args())
