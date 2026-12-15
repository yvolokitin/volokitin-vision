"""Export, score and run a VV Query detector initialized from D-FINE-S."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import query_bundle as bundle
from . import query_source as source
from .field32_bootstrap import VAL_SHA, require
from .field32_coco import score
from .query_fit import restore


def export(args):
    chosen = json.loads((args.fit / "choice.json").read_bytes())
    file = args.fit / (chosen["primary"] + ".pt")
    require(sha(file) == chosen["sha256"], "Selected head changed")
    head, saved = restore(file)
    require(
        saved["kind"] == chosen["primary"] and saved["side"] == chosen["side"],
        "Conflicting head",
    )
    require(not args.checkpoint.exists(), "Use a new checkpoint path")
    bundle.export(args.origin, head, saved["side"], args.checkpoint)
    print("Saved", args.checkpoint, sha(args.checkpoint))


@torch.inference_mode()
def predict(args):
    model = bundle.load(args.checkpoint, args.device)
    size, arr = source.read_image(args.image, model.side)
    z, b = model(source.pixel_values([arr], args.device))
    rows = source.detections(args.image_id, size, z[0].cpu(), b[0].cpu())
    print(json.dumps([r for r in rows if r["score"] >= args.score], allow_nan=False))


@torch.inference_mode()
def evaluate(args):
    import transformers
    from pycocotools.coco import COCO

    labels = args.root / "annotations/instances_val2017.json"
    require(
        sha(labels) == VAL_SHA and 0 < args.batch <= 32,
        "Expected COCO validation and a positive batch",
    )
    gt = COCO(str(labels))
    ids = sorted(gt.imgs)
    require(
        len(ids) == 5000 and sorted(gt.cats) == source.IDS, "Unexpected evaluation set"
    )
    model = bundle.load(args.checkpoint, args.device)
    detector = source.load_source(args.origin, args.device) if args.control else model
    name = "D-FINE-S Objects365+COCO" if args.control else "VV Query " + model.kind
    args.output.mkdir(parents=True, exist_ok=False)
    plan = {
        "name": name,
        "labels_sha256": VAL_SHA,
        "frames": 5000,
        "category": "COCO-80",
        "maxDets": 100,
        "device": args.device,
        "batch": args.batch,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "initialization": source.ORIGIN,
        "source_revision": source.REVISION,
        "checkpoint_sha256": source.WEIGHTS if args.control else sha(args.checkpoint),
        "parameters": sum(p.numel() for p in detector.parameters()),
        "recipe": {
            "side": model.side,
            "views": 1,
            "flip": False,
            "resize": "bilinear square",
            "clip": True,
            "queries": 300,
        },
    }
    write_json(args.output / "plan.json", plan)
    count = 0

    def track(module, ins, out):
        nonlocal count
        count += len(ins[0])

    hook = (detector if args.control else model.core).register_forward_hook(track)
    stream = args.output / "predictions.jsonl"
    pred = []
    try:
        with stream.open("x") as out:
            done = 0
            for keys, sizes, arrays in source.batches(
                ids, args.root / "val2017", model.side, args.batch
            ):
                values = source.pixel_values(arrays, args.device)
                if args.control:
                    feats = detector(values)
                    scores, boxes = (
                        feats.intermediate_logits[:, -1],
                        feats.intermediate_reference_points[:, -1],
                    )
                else:
                    scores, boxes = detector(values)
                done += len(keys)
                require(count == done, "Expected exactly one image pass")
                for k, sz, s, b in zip(
                    keys, sizes, scores.cpu(), boxes.cpu(), strict=True
                ):
                    data = gt.imgs[k]
                    require(
                        sz == (data["width"], data["height"])
                        and data["file_name"] == f"{k:012d}.jpg",
                        "Changed COCO frame",
                    )
                    d = source.detections(k, sz, s, b)
                    print(json.dumps({"id": k, "rows": d}, allow_nan=False), file=out)
                    pred.extend(d)
                if done % 400 == 0 or done == len(ids):
                    print(name, done, len(ids), flush=True)
    finally:
        hook.remove()
    require(count == 5000, "Incomplete COCO evaluation")
    classes = []
    measured = score(gt, pred, category=None, breakdown=classes)
    require(len(classes) == 80, "Missing categories")
    report = {
        **plan,
        "forward_images": count,
        "metrics": measured,
        "by_category": classes,
        "predictions_sha256": sha(stream),
    }
    write_json(args.output / "report.json", report)
    print(name, measured, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    for fn in (export, predict, evaluate):
        sub = subs.add_parser(fn.__name__)
        sub.set_defaults(fn=fn)
        sub.add_argument("--checkpoint", type=Path, required=True)
        if fn != export:
            sub.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
        if fn == export:
            sub.add_argument("--fit", type=Path, required=True)
            sub.add_argument("--origin", type=Path, required=True)
        elif fn == evaluate:
            sub.add_argument("--root", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--batch", type=int, default=4)
            sub.add_argument("--origin", type=Path)
            sub.add_argument("--control", action="store_true")
        else:
            sub.add_argument("--image", type=Path, required=True)
            sub.add_argument("--image-id", type=int, default=1)
            sub.add_argument("--score", type=float, default=0.25)
    args = parser.parse_args()
    if getattr(args, "control", False) and not args.origin:
        parser.error("--control requires --origin")
    if not 0 <= getattr(args, "score", 0) <= 1:
        parser.error("Expected --score in [0,1]")
    torch.set_num_threads(2)
    args.fn(args)


if __name__ == "__main__":
    main()
