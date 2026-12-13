"""Collect synchronized, per-frame measurements. Run from the repository root."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import platform
import random
import resource
import statistics
import subprocess
import sys

from volokitin_vision.datasets import Dataset, load_dataset
from volokitin_vision.detectors import Category, Detection
from volokitin_vision.evaluation import metrics
from volokitin_vision.export import write_json


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _hardware():
    hw = {"machine": platform.machine(), "processor": platform.processor()}
    if sys.platform == "darwin":
        chip = subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True)
        if chip.returncode == 0:
            hw["processor"] = chip.stdout.strip()
    return hw


def _runtime(device):
    versions = {"python": platform.python_version(), "system": platform.platform()}
    for package in ("volokitin-vision", "torch", "torchvision", "rfdetr", "numpy", "Pillow"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    if device == "cuda":
        import torch

        versions.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name())
    return versions


def _memory(device):
    memory = {"gpu_peak_allocated_bytes": None}
    if device == "cuda":
        import torch

        memory["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    elif device == "mps":
        import torch

        memory["mps_current_allocated_bytes"] = torch.mps.current_allocated_memory()
        memory["mps_current_driver_bytes"] = torch.mps.driver_allocated_memory()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    memory["process_lifetime_peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
    return memory


def _validate(config):
    if set(config) != {"split", "seed", "warmup", "repeats", "score", "iou", "methods"}:
        raise ValueError("Expected the keys in configs/hires.json")
    if config["split"] not in ("train", "valid"):
        raise ValueError("Choose train or valid")
    if any(type(config[k]) is not int or config[k] < 1 for k in ("warmup", "repeats")):
        raise ValueError("Use at least one warmup and one repeat")
    if not 0 <= config["score"] < 0.25 or not 0 <= config["iou"] <= 1:
        raise ValueError("Use a low score floor in [0, 0.25) and IoU in [0, 1]")
    if not isinstance(config["methods"], dict) or not config["methods"]:
        raise ValueError("Specify named methods")
    for options in config["methods"].values():
        if options.get("mode") not in ("whole", "tiled", "native"):
            raise ValueError("Expected whole, tiled or native mode")
        if set(options) - {"mode", "input_size", "tile_size", "overlap", "batch_size"}:
            raise ValueError(f"Unknown method option in {options}")


def collect(dataset: Dataset, config: dict, output: Path, factory) -> dict:
    """Supply a zero-argument model factory. No RF-DETR import is needed for other models."""
    _validate(config)
    frames = getattr(dataset, config["split"])
    model = factory()
    adapter = model.adapter
    names = {c.category_id: c.name for c in model.categories}
    if any(names.get(c.category_id) != c.name for c in dataset.categories):
        raise ValueError("Dataset categories must match model category IDs and names")
    classes = [c.name for c in dataset.categories]
    options = dict(classes=classes, score=config["score"], iou=config["iou"])
    manifest = {
        "schema": 1, "config": config, "config_sha256": _digest(config),
        "model": type(model).__name__, "backend": adapter.backend, "version": adapter.version,
        "weights_sha256": adapter.weights_sha256, "device": adapter.device, "dtype": adapter.dtype,
        "runtime": getattr(adapter, "runtime", None), "hardware": _hardware(),
        "versions": _runtime(adapter.device), "max_detections_per_input": adapter.max_detections,
        "score_exclusive": config["score"], "categories": [
            asdict(c) for c in model.categories if c.name in classes
        ],
        "frames": [{
            "image_id": f.image_id, "width": f.width, "height": f.height,
            "file_name": str(f.path.relative_to(dataset.root)), "pixel_sha256": f.pixel_sha256,
            "groups": dict(f.groups), "annotation_ids": f.annotation_ids, "truth_xyxy": f.boxes,
        } for f in frames],
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", manifest)
    methods = config["methods"]
    for params in methods.values():
        for i in range(config["warmup"]):
            model.predict(frames[i % len(frames)].path, **options, **params)
    rng = random.Random(config["seed"])
    with (output / "frames.jsonl").open("x", encoding="utf-8") as file:
        for repeat in range(config["repeats"]):
            for frame in rng.sample(frames, len(frames)):
                for name in rng.sample(list(methods), len(methods)):
                    adapter.synchronize()
                    if adapter.device == "cuda":
                        import torch

                        torch.cuda.reset_peak_memory_stats()
                    result = model.predict(frame.path, **options, **methods[name])
                    adapter.synchronize()
                    memory = _memory(adapter.device)
                    row = result.to_dict()
                    row.update(
                        image_id=frame.image_id, split=config["split"], method=name, repeat=repeat,
                        config_sha256=manifest["config_sha256"], weights_sha256=adapter.weights_sha256,
                        memory=memory, candidates=[asdict(d) for d in result.candidates],
                    )
                    file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                    del row, result
    summary = verify(output)
    write_json(output / "summary.json", summary)
    return summary


def _summary(values):
    return {"mean": statistics.mean(values), "p50": statistics.median(values),
            "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1]}


def verify(output: Path) -> dict:
    """Reject missing, repeated and unexpected IDs, then aggregate synchronized timings."""
    output = Path(output)
    meta = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    _validate(cfg)
    if meta["config_sha256"] != _digest(cfg):
        raise ValueError("Benchmark configuration hash mismatch")
    if meta.get("score_exclusive") != cfg["score"]:
        raise ValueError("Manifest score floor differs from configuration")
    frames = {f["image_id"]: f for f in meta["frames"]}
    if not frames or len(frames) != len(meta["frames"]):
        raise ValueError("Missing or repeated source ID in manifest")
    pending = {(i, m, r) for i in frames for m in cfg["methods"] for r in range(cfg["repeats"])}
    stages = ("decode", "plan", "crop", "detector", "project", "merge", "total")
    times = {m: {key: [] for key in stages} for m in cfg["methods"]}
    with (output / "frames.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row["image_id"], row["method"], row["repeat"]
            if key not in pending:
                raise ValueError(f"Duplicate or unexpected (image ID, method, repeat): {key}")
            pending.remove(key)
            source = frames[row["image_id"]]
            if any(row[k] != source[k] for k in ("width", "height")):
                raise ValueError(f"Source size mismatch at {key}")
            if row["split"] != cfg["split"] or any(
                row[k] != meta[k] for k in ("config_sha256", "weights_sha256", "backend", "version", "device")
            ):
                raise ValueError(f"Run metadata mismatch at {key}")
            stats = row["stats"]
            requested = cfg["methods"][row["method"]]
            if any(stats[k] != requested[k] for k in ("mode", "input_size") if k in requested):
                raise ValueError(f"Inconsistent detector inputs at {key}")
            expected_iou = None if requested["mode"] == "native" else cfg["iou"]
            if stats["score"] != cfg["score"] or stats["iou"] != expected_iou:
                raise ValueError(f"Inconsistent score floor or merge IoU at {key}")
            sizes = stats["batch_sizes"]
            if (not sizes or any(type(n) is not int or n <= 0 for n in sizes)
                    or sum(sizes) != len(stats["windows"])):
                raise ValueError(f"Invalid batch sizes or input count at {key}")
            # Early records did not distinguish crop retries from detector calls.
            calls = len(sizes) + sum(r.get("stage") != "crop" for r in stats["retries"])
            if type(stats["calls"]) is not int or stats["calls"] != calls:
                raise ValueError(f"Invalid detector call count at {key}")
            for stage in stages:
                value = stats["timings_ms"][stage]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {stage} time at {key}")
                times[row["method"]][stage].append(value)
    if pending:
        raise ValueError(f"Missing (image ID, method, repeat): {sorted(pending)[:10]}")
    return {
        method: {"samples": len(series["total"]),
                 "timings_ms": {name: _summary(values) for name, values in series.items()}}
        for method, series in times.items()
    }


def replay(output: Path, score: float, match_iou: float = 0.5) -> dict:
    """Rescore merged detections from the first measured repeat, without image access."""
    output = Path(output)
    verify(output)
    meta = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if not meta["score_exclusive"] <= score <= 1:
        raise ValueError("Score must be at least the recorded floor and no greater than one")
    categories = [Category(**row) for row in meta["categories"]]
    truth = {f["image_id"]: f["truth_xyxy"] for f in meta["frames"]}
    groups = {method: {} for method in meta["config"]["methods"]}
    with (output / "frames.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["repeat"] == 0:
                groups[row["method"]][row["image_id"]] = [
                    Detection(**d) for d in row["detections"] if d["score"] > score
                ]
    return {name: metrics(truth, predicted, categories, match_iou) for name, predicted in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/hires.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--weights", type=Path)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--verify", type=Path, help="Audit an existing result without loading a model")
    parser.add_argument("--score", type=float, help="With --verify, rescore the first measured repeat")
    parser.add_argument("--match-iou", type=float, default=0.5)
    args = parser.parse_args()
    if args.verify:
        summary = (verify(args.verify) if args.score is None
                   else replay(args.verify, args.score, args.match_iou))
    else:
        if args.score is not None:
            parser.error("--score requires --verify. Set the collection floor via --config")
        if not args.dataset or not args.output:
            parser.error("Provide --dataset and a new --output directory")

        def factory():
            from volokitin_vision import VVHiResSmall

            if args.checkpoint:
                return VVHiResSmall.from_checkpoint(args.checkpoint, device=args.device)
            return VVHiResSmall(weights=args.weights, device=args.device)

        summary = collect(load_dataset(args.dataset), json.loads(args.config.read_text(encoding="utf-8")),
                          args.output, factory)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
