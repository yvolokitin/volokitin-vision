"""Reproduce the VV Field single-view evaluation on the original COCO val2017 JPEGs."""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from . import FieldDetector

LABELS = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
METRICS = "AP AP50 AP75 AP_S AP_M AP_L AR1 AR10 AR100 AR_S AR_M AR_L".split()


def evaluate(adapter, root, output, batch_size=8):
    """Write the full prediction stream and report together in a fresh directory."""
    from ..v05 import FieldDetector as E60Detector

    if not isinstance(adapter, (FieldDetector, E60Detector)):
        raise ValueError("evaluate-coco requires a VV Field v0.4.0, v0.5.0 or E60 checkpoint")
    if type(batch_size) is not int or not 1 <= batch_size <= adapter.max_batch_size:
        raise ValueError("Expected a batch size of 1 to 8")
    target = Path(output).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Expected a new evaluation directory: {target}")
    root = Path(root).expanduser()
    labels = root / "annotations/instances_val2017.json"
    with labels.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != LABELS:
            raise ValueError("Expected the original instances_val2017.json")
    from pycocotools.coco import COCO

    with redirect_stdout(sys.stderr):
        gt = COCO(str(labels))
    if [(c.category_id, c.name) for c in adapter.categories] != sorted(
        (k, c["name"]) for k, c in gt.cats.items()
    ):
        raise ValueError("Evaluation requires the COCO-80 label set")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "evaluation"
        stage.mkdir()
        report = _measure(adapter, gt, root / "val2017", batch_size, stage)
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Evaluation directory appeared during evaluation: {target}")
        stage.rename(target)
    return report["metrics"]


def _measure(adapter, gt, images_dir, batch_size, stage):
    from pycocotools.cocoeval import COCOeval

    def load(key):
        item = gt.imgs[key]
        # The official annotations use the raw JPEG orientation.
        with Image.open(images_dir / item["file_name"]) as im:
            if im.size != (item["width"], item["height"]):
                raise ValueError(f"Wrong COCO dimensions for image {key}")
            return im.convert("RGB")

    ids = sorted(gt.imgs)
    digest = hashlib.sha256()
    rows = []
    with ThreadPoolExecutor(3) as pool, (stage / "predictions.jsonl").open("xb") as stream:
        for i in range(0, len(ids), batch_size):
            keys = ids[i : i + batch_size]
            results = adapter.coco_batch(list(pool.map(load, keys)), keys)
            for key, boxes in zip(keys, results, strict=True):
                rows.extend(boxes)
                line = (json.dumps({"id": key, "rows": boxes}, allow_nan=False) + "\n").encode()
                stream.write(line)
                digest.update(line)
            if i % 256 == 0:
                print(i, len(ids), file=sys.stderr, flush=True)

    with redirect_stdout(sys.stderr):
        if rows:
            detections = gt.loadRes(rows)
        else:
            detections = type(gt)()
            detections.dataset = {**gt.dataset, "annotations": []}
            detections.createIndex()
        ev = COCOeval(gt, detections, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    per_class = []
    for i, cid in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, i, 0, -1]
        per_class.append(
            {
                "category_id": int(cid),
                "name": gt.cats[cid]["name"],
                "ap": float(p[p >= 0].mean()) * 100,
            }
        )
    return {
        **adapter.info,
        "metrics": {k: float(v) * 100 for k, v in zip(METRICS, ev.stats, strict=True)},
        "labels_sha256": LABELS,
        "predictions_sha256": digest.hexdigest(),
        "frames": len(ids),
        "device": adapter.device,
        "batch_size": batch_size,
        "torch": str(torch.__version__),
        "by_category": per_class,
        "category": "COCO-80",
        "maxDets": 100,
        "detections": len(rows),
    }
