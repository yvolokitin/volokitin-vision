"""Frozen Pilot 22 heads on COCO val2017 person. See coco26.md for the fixed protocol."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, redirect_stdout
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from . import fusion21, votes22
from .transfer09 import sha
from .vision17 import write

PLAN = "f8992e89e8fe55d66d989cb6906fd1269f27bb8d8e8d6dc58dc0ea3c66191b6e"
ANNOTATIONS = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
IMAGES = "9901ed491db603e24952ef40c3eb571d7b1960dac57cead15b30caeb366509c8"
H2 = "9cda6c62f2244d9839bdb33f6689d00e4fcb17eb8e81b5baa2d0880a00febe00"
H2_VERSION = "decdc730f7b0a711d5f36fcd1bb0b4713b73b694"
HEADS = {
    "single-42": "4440c24eee6de160cc2f12768b53512b5c35e103a1d046a16898ca4dc085b645",
    "cross-42": "820ec38dd9bd9d2297952b3e2ee13bd1d2886b787f090653e45542b7cc883c5a",
}
METHODS = ("whole", "nms", "weighted", *HEADS)


def sources():
    return {f.name: sha(f) for f in map(Path, (__file__, fusion21.__file__, votes22.__file__))}


def annotations(root):
    path = root / "annotations/instances_val2017.json"
    if sha(path) != ANNOTATIONS:
        raise ValueError("Expected unmodified instances_val2017.json")
    return path


def images(root):
    info = json.loads(annotations(root).read_bytes())
    frames = sorted((im["id"], im["file_name"], im["width"], im["height"]) for im in info["images"])
    if len(frames) != 5000 or len({f[0] for f in frames}) != 5000:
        raise ValueError("Expected all COCO validation frames")
    rows = [(*f, sha(root / "val2017" / f[1])) for f in frames]
    if hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest() != IMAGES:
        raise ValueError("Unexpected validation image bytes")
    return rows


def propose(image, adapter):
    """Filter H2's multiclass top-300 to head 0 before scoring, voting or NMS."""
    views = fusion21.windows(*image.size)
    crops = [image] + [image.crop(window) for window in views[1:]]
    items = []
    for i, (window, (ids, xyxy, scores)) in enumerate(zip(views, adapter.raw(crops), strict=True)):
        ids, xyxy, scores = map(np.asarray, (ids, xyxy, scores))
        if (ids.shape != (300,) or scores.shape != (300,) or xyxy.shape != (300, 4)
                or not np.isin(ids, np.arange(80)).all() or not np.isfinite(xyxy).all()
                or not ((scores >= 0) & (scores <= 1)).all()):
            raise ValueError("Expected 300 finite multiclass outputs per view")
        keep = (ids == 0) & (xyxy[:, 2:] > xyxy[:, :2]).all(1)
        boxes = xyxy[keep].astype(np.float64) + window[:2]*2
        items.append(np.column_stack((boxes, scores[keep], ids[keep], np.full(len(boxes), i))))
    return np.concatenate(items)


def check_adapter(adapter):
    if (adapter.backend != "H2-DETR-S" or adapter.version != H2_VERSION
            or adapter.weights_sha256 != H2 or adapter.device != "mps" or adapter.dtype != "float32"
            or adapter.default_input_size != 640 or len(adapter.categories) != 80
            or [(c.category_id, c.name) for c in adapter.categories if c.head_index == 0] != [(1, "person")]):
        raise ValueError("Expected the frozen COCO H2-DETR-S adapter with person at head 0")


def extract(root, output, adapter, plan):
    """Local only. The caller supplies the pinned external adapter and preregistration."""
    if sha(plan) != PLAN:
        raise ValueError("Unexpected preregistration")
    check_adapter(adapter)
    frames = images(root)
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for i, (image_id, filename, width, height, image_sha) in enumerate(frames):
        with Image.open(root / "val2017" / filename) as src:
            if src.size != (width, height):
                raise ValueError("Unexpected image size")
            image = src.convert("RGB")
        adapter.synchronize()
        start = time.perf_counter()
        rows = propose(image, adapter)
        adapter.synchronize()
        elapsed = (time.perf_counter()-start)*1000
        path = output / f"{image_id}.npy"
        np.save(path, rows, allow_pickle=False)
        records.append(dict(image_id=image_id, size=image.size, image=image_sha, candidates=len(rows),
                            detections=sha(path), five_view_ms=elapsed))
        if i == 0 or (i+1) % 100 == 0:
            print("extracted", i+1, len(frames), round(elapsed, 2), flush=True)
    write(output / "manifest.json", dict(plan=PLAN, annotations=ANNOTATIONS, images=IMAGES,
                                        model=adapter.backend, version=adapter.version, device=adapter.device,
                                        weights=adapter.weights_sha256, torch=torch.__version__, sources=sources(),
                                        frames=records))


def heads(train, fits):
    manifest = sha(train / "manifest.json")
    result = {}
    for key, expected in HEADS.items():
        mode, seed = key.split("-")
        model, stats = votes22.restore(fits, mode, int(seed), manifest)
        if stats["checkpoint"] != expected:
            raise ValueError("Unexpected Pilot 22 weights")
        result[key] = model
    return result


@torch.inference_mode()
def resolve(rows, size, models):
    if (rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all()
            or np.any(rows[:, 5] != 0) or not np.isin(rows[:, 6], np.arange(5)).all()
            or np.any(rows[:, 2:4] <= rows[:, :2]) or np.any((rows[:, 4] < 0) | (rows[:, 4] > 1))
            or len(rows) > 1500 or np.any(np.bincount(rows[:, 6].astype(int)) > 300)):
        raise ValueError("Invalid frozen person candidates")
    data = votes22.features(rows, size)
    variants = {"whole": rows[rows[:, 6] == 0], "nms": data[0], "weighted": votes22.refine(data, size)}
    for key, model in models.items():
        variants[key] = votes22.refine(data, size, model)
    return {key: a[np.argsort(-a[:, 4], kind="stable")[:100]] for key, a in variants.items()}


def detections(image_id, rows):
    """Export xywh. The original, unmerged whole control keeps its source coordinates."""
    return [dict(image_id=image_id, category_id=1, score=score, bbox=[x, y, r-x, b-y])
            for x, y, r, b, score, *_ in rows.tolist()]


def predict(root, folder, train, fits, output):
    models = heads(train, fits)
    meta = json.loads((folder / "manifest.json").read_bytes())
    if (meta["plan"] != PLAN or meta["annotations"] != ANNOTATIONS or meta["images"] != IMAGES
            or meta["model"] != "H2-DETR-S" or meta["weights"] != H2 or meta["version"] != H2_VERSION
            or meta["device"] != "mps"):
        raise ValueError("Unexpected validation source")
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        streams = {key: stack.enter_context((output / f"{key}.jsonl").open("x")) for key in METHODS}
        frames = images(root)
        for i, (frame, rec) in enumerate(zip(frames, meta["frames"], strict=True)):
            image_id, _, width, height, image_sha = frame
            path = folder / f"{image_id}.npy"
            if (rec["image_id"] != image_id or rec["image"] != image_sha or rec["size"] != [width, height]
                    or rec["detections"] != sha(path)):
                raise ValueError("Incorrect frame or candidate digest")
            rows = np.load(path, allow_pickle=False)
            if len(rows) != rec["candidates"]:
                raise ValueError("Candidate count changed")
            for key, boxes in resolve(rows, (width, height), models).items():
                record = dict(image_id=image_id, detections=detections(image_id, boxes))
                print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=streams[key])
            if (i+1) % 500 == 0:
                print("predicted", i+1, len(frames), flush=True)
    write(output / "manifest.json", dict(plan=PLAN, proposals=sha(folder / "manifest.json"),
                                        training=sha(train / "manifest.json"), heads=HEADS, sources=sources(),
                                        predictions={k: sha(output / f"{k}.jsonl") for k in METHODS}))


def read_predictions(path, image_ids):
    result = []
    with path.open() as stream:
        for record, idx in zip(map(json.loads, stream), image_ids, strict=True):
            rows = record["detections"]
            if record["image_id"] != idx or len(rows) > 100:
                raise ValueError("Incorrect held-out image sequence or detection cap")
            last = 1.
            for row in rows:
                box = row["bbox"]
                if (row["image_id"] != idx or row["category_id"] != 1
                        or len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0
                        or not 0 <= row["score"] <= last):
                    raise ValueError("Unexpected category, image, geometry or ranking")
                last = row["score"]
            result.extend(rows)
    return result


def score(ground_truth, path):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(io.StringIO()):
        gt = COCO(str(ground_truth))
        ids = sorted(gt.getImgIds())
        rows = read_predictions(path, ids)
        if rows:
            pred = gt.loadRes(rows)
        else:
            pred = COCO()
            pred.dataset = dict(images=gt.dataset["images"], categories=gt.dataset["categories"], annotations=[])
            pred.createIndex()
        evaluator = COCOeval(gt, pred, "bbox")
        evaluator.params.imgIds = ids
        evaluator.params.catIds = [1]
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    values = evaluator.stats
    return dict(ap=float(values[0])*100, ap_small=float(values[3])*100, frames=len(ids), detections=len(rows))


def decision(metrics):
    candidate = metrics["cross-42"]
    transfer = all(candidate[m] > metrics[k][m] for k in ("nms", "weighted", "single-42")
                   for m in ("ap", "ap_small"))
    whole = metrics["whole"]
    return dict(transfer=transfer, practical=transfer and candidate["ap"] >= whole["ap"]
                and candidate["ap_small"] > whole["ap_small"])


def evaluate(root, output, report):
    gt = annotations(root)
    meta = json.loads((output / "manifest.json").read_bytes())
    if meta["plan"] != PLAN or meta["heads"] != HEADS:
        raise ValueError("Unexpected evaluation inputs")
    results = {}
    for key in METHODS:
        path = output / f"{key}.jsonl"
        if sha(path) != meta["predictions"][key]:
            raise ValueError("Predictions changed")
        results[key] = score(gt, path)
        if any(not 0 <= results[key][m] <= 100 for m in ("ap", "ap_small")):
            raise ValueError("Missing or invalid COCO metric")
        print(key, results[key], flush=True)
    write(report, dict(plan=PLAN, annotations=ANNOTATIONS, manifest=sha(output / "manifest.json"),
                       pycocotools=version("pycocotools"), metrics=results, decision=decision(results)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, keys in (("predict", ("root", "folder", "train", "fits", "output")),
                         ("evaluate", ("root", "output", "report"))):
        command = sub.add_parser(action)
        for key in keys:
            command.add_argument("--"+key, type=Path, required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(1)
    {"predict": predict, "evaluate": evaluate}[args.pop("action")](**args)


if __name__ == "__main__":
    main()
