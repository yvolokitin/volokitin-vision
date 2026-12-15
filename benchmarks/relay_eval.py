"""Score a local research-only VV Relay bundle on all 5,000 COCO validation images.

The operator supplies the locally trusted inference implementation on the
Python import path. No external networks, modules or weights are fetched here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import query_source as source
from .field32_bootstrap import VAL_SHA, predictions, require
from .field32_coco import score

PARAMS = {"R3": 9_363_659, "R4": 10_013_359}


def labels(root):
    from pycocotools.coco import COCO

    path = root / "annotations/instances_val2017.json"
    require(sha(path) == VAL_SHA, "Expected original COCO validation labels")
    gt = COCO(str(path))
    require(
        len(gt.imgs) == 5000 and sorted(gt.cats) == source.IDS, "Unexpected COCO split"
    )
    return gt


@torch.inference_mode()
def evaluate(implementation, root, output, variant, device="cpu", batch=6):
    require(variant in PARAMS and 0 < batch <= 32, "Invalid variant or batch size")
    gt = labels(root)
    detector = implementation.open_detector(variant, device)
    count = sum(p.numel() for p in detector.parameters())
    require(not detector.training and count == PARAMS[variant], "Wrong detector")
    checkpoint = Path(implementation.__file__).parent / f"VV-Relay-{variant}.pt"
    digest = sha(checkpoint)
    require(digest == implementation.HASHES[variant], "Changed checkpoint")
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "name": variant,
        "labels_sha256": VAL_SHA,
        "category": "COCO-80",
        "frames": 5000,
        "maxDets": 100,
        "device": device,
        "torch": str(torch.__version__),
        "batch": batch,
        "source_sha256": implementation.SOURCE,
        "checkpoint_sha256": digest,
        "parameters": count,
        "recipe": {
            "side": 640,
            "views": 1,
            "flip": False,
            "resize": "PIL bilinear square",
            "clip": True,
            "queries": 300,
        },
    }
    write_json(output / "plan.json", plan)
    path = output / "predictions.jsonl"
    images = 0
    done = 0

    def track(module, ins, out):
        nonlocal images
        images += len(ins[0])

    hook = detector.core.backbone.register_forward_hook(track)
    try:
        with path.open("x") as stream:
            for keys, sizes, arrays in source.batches(
                sorted(gt.imgs), root / "val2017", 640, batch
            ):
                logits, boxes = detector(implementation.norm(arrays, device))
                done += len(keys)
                require(
                    images == done
                    and logits.shape == (len(keys), 300, 80)
                    and boxes.shape == (len(keys), 300, 4),
                    "Expected one pass, 300 queries and 80 classes",
                )
                for k, sz, z, b in zip(
                    keys, sizes, logits.cpu(), boxes.cpu(), strict=True
                ):
                    img = gt.imgs[k]
                    require(
                        sz == (img["width"], img["height"])
                        and img["file_name"] == f"{k:012d}.jpg",
                        "Unexpected frame",
                    )
                    rows = source.detections(k, sz, z, b)
                    require(len(rows) == 100, "Incomplete ranking")
                    print(
                        json.dumps({"id": k, "rows": rows}, allow_nan=False),
                        file=stream,
                    )
                if done % 300 == 0 or done == len(gt.imgs):
                    print(variant, done, flush=True)
    finally:
        hook.remove()
    require(
        images == 5000 and sha(checkpoint) == digest,
        "Incomplete evaluation or changed checkpoint",
    )
    write_json(
        output / "stream.json",
        {**plan, "forward_images": images, "predictions_sha256": sha(path)},
    )


def rescore(root, output):
    gt = labels(root)
    meta = json.loads((output / "stream.json").read_bytes())
    require(
        meta["frames"] == meta["forward_images"] == 5000
        and meta["labels_sha256"] == VAL_SHA
        and meta["category"] == "COCO-80"
        and meta["maxDets"] == 100
        and meta["recipe"]["views"] == 1,
        "Unexpected protocol",
    )
    rows = predictions(output / "predictions.jsonl", gt, meta["predictions_sha256"])
    require(len(rows) == 500000, "Incomplete ranking")
    cats = []
    metrics = score(gt, rows, category=None, breakdown=cats)
    require(len(cats) == 80, "Missing classes")
    report = {**meta, "metrics": metrics, "by_category": cats}
    path = output / "report.json"
    if path.exists():
        require(
            json.loads(path.read_bytes()) == report,
            "Stored report disagrees with COCOeval",
        )
    else:
        write_json(path, report)
    print(meta["name"], metrics, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch", type=int, default=6)
    parser.add_argument("--variant", choices=PARAMS)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--score-only", action="store_true")
    modes.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if not args.score_only:
        if not args.variant:
            parser.error("--variant is required for inference")
        import vv_relay_local

        evaluate(
            vv_relay_local,
            args.root,
            args.output,
            args.variant,
            args.device,
            args.batch,
        )
    if not args.predict_only:
        rescore(args.root, args.output)


if __name__ == "__main__":
    main()
