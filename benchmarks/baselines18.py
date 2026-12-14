"""Pilot 18 frozen COCO controls on the Pilot 09 development frames.

Collect with the existing benchmark runner. Reconstruct the capped frame lists
from the individual window candidates before computing any quality statistics.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import ANNOTATIONS, Dataset, _load_split
from volokitin_vision.detectors import Detection
from volokitin_vision.evaluation import average_precision
from volokitin_vision.export import write_json
from volokitin_vision.tiling import grid
from volokitin_vision.tiling.seams import seam_nms

from . import collect
from .pilot05 import counts, cutoff, events
from .protocol import locked, top_k
from .transfer09 import sha


# Freeze both annotation bytes and the {image_id: decoded RGB digest} mapping.
COHORTS = {
    "native8": ("952664f45ab3d9dfef503c3afce7cc87888788bd37e6bf41054e5324aaf23a80",
                "d309483844cf2fb3a7243ce33294c8f5abc24f2a3252789652ef80dcdd527e81"),
    "uav": ("01b6187515e0484d62fecf1602a1c968e040106963d507b8cd753b0510e1ce5d",
            "3b2c06f173b7024933e218a614d3dc24ad85bf7c1f99787d471e87733ffa4cd7"),
    "sea": ("9cea89e810601d94a6ab6f98bd8096f72d7db892b326cdfd56c73b24f88eb43b",
            "236f074f9ff8b17a28e52a5568cb3c95fbee53548a9b435b262706612f12c000"),
}
WEIGHTS = {
    "rf": "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",
    "rf640": "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33",
    "ec": "35340a45101d24a094becf8776aeaa327c9e6b37453e5e81dfd2923c134c4619",
    "h2": "9cda6c62f2244d9839bdb33f6689d00e4fcb17eb8e81b5baa2d0880a00febe00",
}


def config(name):
    if name not in WEIGHTS:
        raise ValueError(f"Unknown control {name}")
    sizes = (512, 768, 1024) if name == "rf" else (640,)
    methods = {f"grid-{n}": dict(mode="tiled", input_size=n, tile_size=1024, overlap=192, batch_size=4)
               for n in sizes}
    return dict(split="valid", score=0., iou=.5, warmup=1, repeats=1, seed=415,
                batch_merge="seam_nms", methods=methods)


def dataset(root, domain):
    valid = (root / domain / "valid").resolve(strict=True)
    label_hash, pixel_hash = COHORTS[domain]
    if sha(valid / ANNOTATIONS) != label_hash:
        raise ValueError(f"Unexpected {domain} annotations")
    categories, frames = _load_split(valid)
    pixels = {str(f.image_id): f.pixel_sha256 for f in frames}
    if collect._digest(pixels) != pixel_hash:
        raise ValueError(f"Unexpected {domain} pixels")
    return Dataset(valid.parent, categories, (), frames)


def record(data, output, name, factory):
    """External adapters are supplied locally, without importing their code here."""
    def checked():
        model = factory()
        if model.adapter.weights_sha256 != WEIGHTS[name] or model.adapter.max_detections != 300:
            raise ValueError("Unexpected weights or input cap")
        return model
    collect.collect(data, config(name), output, checked, require_groups=True)


def _detection(d):
    return Detection(**dict(d, xyxy=tuple(d["xyxy"]), window=tuple(d["window"])))


def replay(row):
    """Validate window geometry, unmodified batches, merge and cap at score zero."""
    windows = grid(row["width"], row["height"], 1024, 192)
    sizes = [min(4, len(windows)-i) for i in range(0, len(windows), 4)]
    stats = row["stats"]
    if (stats["retries"] or stats["batch_sizes"] != sizes or list(map(tuple, stats["windows"])) != windows
            or stats["candidate_score_exclusive"] != 0. or stats["seam_score_exclusive"] != .25
            or stats["weights_sha256"] != row["weights_sha256"]):
        raise ValueError("Unexpected window, score, weights or retry policy")
    candidates = [_detection(d) for d in row["candidates"]]
    for det in candidates:
        x, y, r, b = det.xyxy
        l, t, right, bottom = det.window
        if (type(det.tile_id) is not int or not 0 <= det.tile_id < len(windows)
                or windows[det.tile_id] != det.window or not l <= x < r <= right
                or not t <= y < b <= bottom or not 0 < det.score <= 1
                or (det.category_id, det.name) != (1, "person")):
            raise ValueError("Invalid source candidate")
    if max(Counter(d.tile_id for d in candidates).values(), default=0) > 300:
        raise ValueError("Unexpected input cap")
    merged = seam_nms(candidates, .5)
    capped = top_k(merged, 500)
    if len(merged) != stats["before_frame_cap"] or capped != [_detection(d) for d in row["detections"]]:
        raise ValueError("Merged detections do not match source candidates")
    return capped


def summarize(frames, predicted, categories):
    truth = {f.image_id: f.boxes for f in frames}
    track = [events(f, predicted[f.image_id]) for f in frames]
    metrics = average_precision(truth, predicted, categories, max_detections=500)
    metrics.update(fixed=counts(track, .25), matched=counts(track, cutoff(track, .5, floor=0.)))
    return metrics


def audit(data, folder, name):
    timing = collect.verify(folder)
    meta = json.loads((folder / "manifest.json").read_bytes())
    if (meta["config"] != config(name) or meta["max_detections_per_frame"] != 500
            or meta["max_detections_per_input"] != 300 or meta["weights_sha256"] != WEIGHTS[name]
            or meta["protocol_sha256"] != locked()[1]):
        raise ValueError("Unexpected control metadata")
    for frame, stored in zip(data.valid, meta["frames"], strict=True):
        if (stored["image_id"] != frame.image_id or stored["pixel_sha256"] != frame.pixel_sha256
                or stored["groups"] != dict(frame.groups) or stored["annotation_ids"] != list(frame.annotation_ids)
                or (stored["width"], stored["height"]) != (frame.width, frame.height)
                or stored["truth_xyxy"] != [[k, list(box)] for k, box in frame.boxes]):
            raise ValueError("Unexpected frame or annotations")
    predicted = {key: {} for key in meta["method_order"]}
    with (folder / "frames.jsonl").open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            predicted[row["method"]][row["image_id"]] = replay(row)
    result = {key: summarize(data.valid, boxes, data.categories) for key, boxes in predicted.items()}
    return dict(control=name, device=meta["device"], weights_sha256=meta["weights_sha256"],
                manifest_sha256=meta["manifest_sha256"], timing=timing, methods=result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control", choices=WEIGHTS, default="rf")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--weights", type=Path, help="Collect using the existing RF-DETR adapter")
    mode.add_argument("--records", type=Path, help="Audit previously collected records offline")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if args.weights:
        if args.control not in ("rf", "rf640") or sha(args.weights) != WEIGHTS[args.control]:
            parser.error("Collection requires pinned RF-DETR Small weights")
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    for domain in COHORTS:
        data = dataset(args.data, domain)
        folder = (args.records or args.output) / domain
        if args.weights:
            record(data, folder, args.control, lambda: load_model(weights=args.weights, device=args.device))
        result = audit(data, folder, args.control)
        write_json(args.output / (domain + ".json"), result)
        print(domain, args.control, "verified", flush=True)


if __name__ == "__main__":
    main()
