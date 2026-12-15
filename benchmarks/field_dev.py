"""Screen VV Field checkpoints on a fixed subset of COCO train2017.

Parent pretraining used train2017. Only the continuation runs can treat these
images as held out. The 512 development images were already used in a batch
normalization probe. Keep the larger reserve for a preselected candidate.

Use prepare(root) once and evaluate(dataset, train, checkpoint, output) for
each candidate. The training JPEG directory can live outside the label root.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from tools import fieldnext_split as protocol
from tools.night09 import encode, sha
from volokitin_vision import load_model
from volokitin_vision.detectors.device import resolve_device
from volokitin_vision.detectors.rfdetr.classes import COCO
from volokitin_vision.export import write_json

SPLITS = {
    "dev": "da194d3c99f483610a656d0fdeb69a93bc756abfc92b81a973e6ecad3e269312",
    "reserve": "c3b107aa28f6470faea6c6ab8139ca72c6f5a8792c6aa78dbc760b0bc53180ba",
}
DEVICES = ("cpu", "cuda", "mps")
VOCAB = [(c.category_id, c.name) for c in COCO]


def _check_ids(split, ids):
    digest = hashlib.sha256(encode(ids)).hexdigest()
    if digest != SPLITS.get(split):
        raise ValueError(f"Unexpected image IDs for {split}")
    return digest


def partition(data):
    """Recreate the earlier probe using only image IDs, before looking at GT."""
    from .field51_cache import select

    pool = set(protocol.holdout_ids(data))
    post = {im["id"] for im in select(data, "train2017", 8192)}
    # field_distill.batches, seed 5119, first 2000 batches of four images.
    order = sorted({im["id"] for im in data["images"]} - protocol.DEMO_IDS)
    random.Random(5119 * 10_000_000).shuffle(order)
    eligible = pool - post - set(order[:8000])
    probe = random.Random(5144).sample(sorted(eligible), 512)
    result = {"dev": sorted(probe), "reserve": sorted(eligible - set(probe))}
    for split, ids in result.items():
        _check_ids(split, ids)
    return result


@dataclass(frozen=True)
class Dataset:
    split: str
    ids: tuple[int, ...]
    gt: object


def prepare(root, split="dev"):
    """Load the selected boxes only. Discard polygon masks as JSON is parsed."""
    if split not in SPLITS:
        raise ValueError("Expected dev or reserve")
    from pycocotools.coco import COCO as GroundTruth

    path = Path(root) / "annotations/instances_train2017.json"
    if sha(path) != protocol.TRAIN_SHA256:
        raise ValueError("Expected original COCO train2017 annotations")

    # The pinned COCO file lists images first. Select the split once, then
    # discard unrelated annotations during parsing, before building the index.
    images = []
    keys = None

    def bbox_only(row):
        nonlocal keys
        if "file_name" in row:
            images.append(row)
        elif "image_id" in row:
            if keys is None:
                keys = set(partition({"images": images})[split])
            if row["image_id"] not in keys:
                return None
            row.pop("segmentation", None)
        return row

    with path.open(encoding="utf-8") as f:
        data = json.load(f, object_hook=bbox_only)
    if not keys or sha(path) != protocol.TRAIN_SHA256:
        raise ValueError("Missing or changed training annotations")
    ids = tuple(sorted(keys))
    gt = GroundTruth()
    gt.dataset = {
        "categories": data["categories"],
        "images": [im for im in data["images"] if im["id"] in keys],
        "annotations": [a for a in data["annotations"] if a is not None],
    }
    images.clear()
    del data
    with redirect_stdout(io.StringIO()):
        gt.createIndex()
    dataset = Dataset(split, ids, gt)
    describe(dataset)
    return dataset


def describe(dataset):
    gt = dataset.gt
    digest = _check_ids(dataset.split, dataset.ids)
    if (
        tuple(sorted(gt.imgs)) != dataset.ids
        or sorted((i, c["name"]) for i, c in gt.cats.items()) != VOCAB
    ):
        raise ValueError("Expected exact COCO images and all 80 categories")
    counts = Counter(
        ann["category_id"] for ann in gt.anns.values() if not ann["iscrowd"]
    )
    missing = [name for cid, name in VOCAB if not counts[cid]]
    return {
        "dataset": "COCO train2017",
        "split": dataset.split,
        "purpose": "Continuation selection only. Parent trained on train2017.",
        "labels_sha256": protocol.TRAIN_SHA256,
        "holdout_sha256": protocol.SELECTION_SHA256,
        "selection_sha256": digest,
        "category": "COCO-80",
        "frames": len(dataset.ids),
        "noncrowd": counts.total(),
        "evaluated_classes": len(VOCAB) - len(missing),
        "missing_categories": missing,
    }


def _load(path, device, expected):
    if device not in DEVICES:
        raise ValueError("Choose an explicit cpu, cuda or mps device")
    if device != "cpu":
        resolve_device(device)
    digest = sha(path)
    if expected is not None and digest != expected:
        raise ValueError("Checkpoint SHA-256 mismatch")
    if path.suffix == ".zip":
        from .field_candidate import load

        model = load(path, device)
        adapter = model.parent
        meta = model.meta
        params = model.params
        predict = model.predict_frame
    elif path.suffix == ".pt":
        adapter = load_model("field", device=device, checkpoint=path).adapter
        if adapter.weights_sha256 != digest:
            raise ValueError("Changed Field weights")
        meta = None
        params = sum(p.numel() for p in adapter.net.parameters())

        def predict(image):
            return [
                (*d.xyxy, d.head_index, d.score)
                for d in adapter.predict_frame(image, 0.0)[:100]
            ]
    else:
        raise ValueError("Expected a VV Field .pt or field_candidate .zip")
    if (
        sha(path) != digest
        or adapter.device != device
        or adapter.net.training
        or any(p.device.type != device for p in adapter.net.parameters())
        or [(c.category_id, c.name) for c in adapter.categories] != VOCAB
    ):
        raise ValueError("Unexpected checkpoint, inference device or COCO vocabulary")
    return predict, {
        "checkpoint_sha256": digest,
        "candidate": meta,
        "device": device,
        "head_device": "cpu" if meta else None,
        "recipe": adapter.recipe,
        "parameters": params,
    }


def _rows(key, image, detections):
    rows = []
    last = 1.0
    for detection in detections[:100]:
        x, y, r, b, cls, score = map(float, detection)
        if not (
            0 <= x < r <= image.width
            and 0 <= y < b <= image.height
            and 0 < score <= last
            and cls.is_integer()
            and 0 <= cls < len(VOCAB)
        ):
            raise ValueError(f"Invalid or unsorted detection at image {key}")
        last = score
        rows.append(
            {
                "image_id": key,
                "category_id": VOCAB[int(cls)][0],
                "bbox": [x, y, r - x, b - y],
                "score": score,
            }
        )
    return rows


def _score(gt, predictions):
    from pycocotools.coco import COCO as GroundTruth
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(io.StringIO()):
        if predictions:
            detections = gt.loadRes(predictions)
        else:
            # loadRes assumes at least one row. A model with no detections has
            # zero AP on represented classes and no AP on absent classes.
            detections = GroundTruth()
            detections.dataset = {**gt.dataset, "annotations": []}
            detections.createIndex()
        evaluator = COCOeval(gt, detections, "bbox")
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    categories = []
    for i, cid in enumerate(evaluator.params.catIds):
        values = precision[:, :, i]
        valid = values[values >= 0]
        categories.append(
            {
                "category_id": int(cid),
                "name": gt.cats[cid]["name"],
                "ap": float(valid.mean()) * 100 if valid.size else None,
            }
        )
    keys = [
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
    ]
    metrics = {
        k: float(v) * 100 if v >= 0 else None
        for k, v in zip(keys, evaluator.stats, strict=True)
    }
    return metrics, categories


def evaluate(dataset, train, checkpoint, output, *, device="cpu", expected_sha256=None):
    """Evaluate every image once, preserving raw JPEG coordinates and empty frames."""
    train, checkpoint, output = map(Path, (train, checkpoint, output))
    report = describe(dataset)
    predict, info = _load(checkpoint, device, expected_sha256)
    output.mkdir(parents=True, exist_ok=False)
    stream = output / "predictions.jsonl"
    predictions = []
    with stream.open("x", encoding="utf-8") as f:
        for key in dataset.ids:
            item = dataset.gt.imgs[key]
            name = f"{key:012d}.jpg"
            if item["file_name"] != name:
                raise ValueError("Unexpected training image name")
            with Image.open(train / name) as im:
                if im.size != (item["width"], item["height"]):
                    raise ValueError(f"Incorrect image size at {key}")
                image = im.convert("RGB")
            rows = _rows(key, image, predict(image))
            print(json.dumps({"id": key, "rows": rows}, allow_nan=False), file=f)
            predictions.extend(rows)
    metrics, classes = _score(dataset.gt, predictions)
    if (
        len(classes) != 80
        or [c["name"] for c in classes if c["ap"] is None]
        != report["missing_categories"]
        or sha(checkpoint) != info["checkpoint_sha256"]
    ):
        raise ValueError("Unexpected category coverage or checkpoint changed")
    report.update(
        **info,
        maxDets=100,
        predictions_sha256=sha(stream),
        metrics=metrics,
        by_category=classes,
    )
    write_json(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=tuple(SPLITS), default="dev")
    parser.add_argument("--describe", action="store_true")
    for name in ("train", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    if not args.describe and not (args.train and args.checkpoint and args.output):
        parser.error("Evaluation requires --train, --checkpoint and --output")
    dataset = prepare(args.root, args.split)
    if args.describe:
        result = describe(dataset)
    else:
        import torch

        torch.set_num_threads(2)
        result = evaluate(
            dataset,
            args.train,
            args.checkpoint,
            args.output,
            device=args.device,
            expected_sha256=args.expected_sha256,
        )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
