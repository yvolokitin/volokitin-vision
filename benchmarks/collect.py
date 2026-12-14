"""Collect synchronized, per-frame measurements. Run from the repository root."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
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
from tempfile import TemporaryDirectory
from time import perf_counter
import warnings

from volokitin_vision.datasets import Dataset, load_dataset
from volokitin_vision.detectors import Category, Detection
from volokitin_vision.evaluation import metrics
from volokitin_vision.export import write_json
from volokitin_vision.tiling import nms

from .protocol import locked, top_k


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

        versions.update(cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                        cudnn=torch.backends.cudnn.version())
        try:
            smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                  "--format=csv,noheader"], capture_output=True, text=True,
                                 timeout=5, check=True)
            versions["nvidia_smi"] = smi.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            versions["nvidia_smi"] = None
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
    if set(config) - {"adapter", "batch_merge"} != {"split", "seed", "warmup", "repeats", "score", "iou", "methods"}:
        raise ValueError("Expected the keys in configs/hires.json")
    if config.get("batch_merge", "nms") not in ("nms", "seam_nms"):
        raise ValueError("Expected nms or seam_nms for batch_merge")
    if "adapter" in config and (not isinstance(config["adapter"], str) or not config["adapter"].strip()):
        raise ValueError("Specify a registered adapter name")
    if config["split"] not in ("train", "valid"):
        raise ValueError("Choose train or valid")
    if any(type(config[k]) is not int or config[k] < 1 for k in ("warmup", "repeats")):
        raise ValueError("Use at least one warmup and one repeat")
    if not 0 <= config["score"] < 0.25 or not 0 <= config["iou"] <= 1:
        raise ValueError("Use a low score floor in [0, 0.25) and IoU in [0, 1]")
    if not isinstance(config["methods"], dict) or not config["methods"]:
        raise ValueError("Specify named methods")
    for options in config["methods"].values():
        if options.get("mode") not in ("whole", "tiled", "context", "native"):
            raise ValueError("Expected whole, tiled, context or native mode")
        if options["mode"] == "context" and config.get("batch_merge") != "seam_nms":
            raise ValueError("The context method requires batch_merge=seam_nms")
        if set(options) - {"mode", "input_size", "tile_size", "overlap", "batch_size"}:
            raise ValueError(f"Unknown method option in {options}")
        if options["mode"] == "native" and set(options) - {"mode"}:
            raise ValueError("A native adapter owns its input geometry and batching")


def collect(dataset: Dataset, config: dict, output: Path, factory, *, require_groups=False) -> dict:
    """Supply a zero-argument model factory. No RF-DETR import is needed for other models."""
    _validate(config)
    protocol, digest, diagnostic = locked()
    pinned = config == diagnostic
    if pinned:
        # JSON object equality ignores order. Use the pinned method order for scheduling.
        config = diagnostic
    if require_groups or pinned:
        if any(not dict(f.groups).get("group_id") for f in dataset.train + dataset.valid):
            raise ValueError("Declare capture group_id for every image on both splits")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir()
        summary = _measure(dataset, config, staging, factory, protocol, digest, pinned)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        staging.rename(output)
    return summary


def _measure(dataset, config, output, factory, protocol, digest, diagnostic):
    frames = getattr(dataset, config["split"])
    model = factory()
    adapter = model.adapter
    limit = protocol["product_tracks"]["max_detections_per_frame"]
    if diagnostic:
        diag = protocol["diagnostic"]
        if (adapter.backend, adapter.version, adapter.weights_sha256) != (
                diag["detector"], diag["version"], diag["weights_sha256"]):
            raise ValueError("Unexpected diagnostic backend, version or weights")
        adapter.set_candidate_limit(diag["max_candidates_per_input"])
    names = {c.category_id: c.name for c in model.categories}
    if any(names.get(c.category_id) != c.name for c in dataset.categories):
        raise ValueError("Dataset categories must match model category IDs and names")
    classes = [c.name for c in dataset.categories]
    if diagnostic and classes != ["person"]:
        raise ValueError("Diagnostic requires a person-only COCO dataset")
    # Freeze the original grid baseline separately from the product seam policy.
    batch_merge = config.get("batch_merge", "nms")
    options = dict(classes=classes, score=config["score"], iou=config["iou"],
                   merger=nms if batch_merge == "nms" else None)
    sizes = {}
    for frame in frames:
        sizes.setdefault((frame.width, frame.height), []).append(frame)
    manifest = {
        "schema": 2, "config": config, "config_sha256": _digest(config),
        "protocol_sha256": digest, "max_detections_per_frame": limit,
        "method_order": list(config["methods"]),
        "num_queries": getattr(adapter, "num_queries", None),
        "batch_merge": batch_merge, "warmup_per_method_per_size": config["warmup"],
        "model": type(model).__name__, "backend": adapter.backend, "version": adapter.version,
        "weights_sha256": getattr(adapter, "weights_sha256", None),
        "device": adapter.device, "dtype": getattr(adapter, "dtype", None),
        "runtime": getattr(adapter, "runtime", None), "hardware": _hardware(),
        "versions": _runtime(adapter.device), "max_detections_per_input": getattr(adapter, "max_detections", None),
        "score_exclusive": config["score"], "categories": [
            asdict(c) for c in model.categories if c.name in classes
        ],
        "frames": [{
            "image_id": f.image_id, "width": f.width, "height": f.height,
            "file_name": str(f.path.relative_to(dataset.root)), "pixel_sha256": f.pixel_sha256,
            "groups": dict(f.groups), "annotation_ids": f.annotation_ids, "truth_xyxy": f.boxes,
        } for f in frames],
    }
    methods = config["methods"]
    for params in methods.values():
        for group in sizes.values():
            for i in range(config["warmup"]):
                model.predict(group[i % len(group)].path, **options, **params)
                adapter.synchronize()
    rng = random.Random(config["seed"])
    checksum = hashlib.sha256()
    with (output / "frames.jsonl").open("xb") as file:
        for repeat in range(config["repeats"]):
            for frame in rng.sample(frames, len(frames)):
                for name in rng.sample(list(methods), len(methods)):
                    adapter.synchronize()
                    if adapter.device == "cuda":
                        import torch

                        torch.cuda.reset_peak_memory_stats()
                    result = model.predict(frame.path, **options, **methods[name])
                    adapter.synchronize()
                    start = perf_counter()
                    capped = top_k(result.detections, limit)
                    extra_ms = (perf_counter() - start) * 1000
                    result.stats["before_frame_cap"] = len(result.detections)
                    result.stats["timings_ms"]["merge"] += extra_ms
                    result.stats["timings_ms"]["total"] += extra_ms
                    result.detections = capped
                    memory = _memory(adapter.device)
                    row = result.to_dict()
                    row.update(
                        image_id=frame.image_id, split=config["split"], method=name, repeat=repeat,
                        config_sha256=manifest["config_sha256"], weights_sha256=manifest["weights_sha256"],
                        protocol_sha256=digest,
                        memory=memory, candidates=[asdict(d) for d in result.candidates],
                    )
                    line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                    checksum.update(line)
                    file.write(line)
                    del row, result
    manifest["frames_sha256"] = checksum.hexdigest()
    manifest["manifest_sha256"] = _digest(manifest)
    write_json(output / "manifest.json", manifest)
    summary = verify(output)
    write_json(output / "summary.json", summary)
    return summary


def _summary(values):
    return {"mean": statistics.mean(values), "p50": statistics.median(values),
            "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1] if len(values) >= 20 else None}


def verify(output: Path) -> dict:
    """Reject missing, repeated and unexpected IDs, then aggregate synchronized timings."""
    output = Path(output)
    try:
        meta = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        return _verify(output, meta)
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Malformed benchmark record in {output}: {exc}") from exc


def _verify(output, meta):
    cfg = meta["config"]
    _validate(cfg)
    if meta["config_sha256"] != _digest(cfg):
        raise ValueError("Benchmark configuration hash mismatch")
    if meta.get("score_exclusive") != cfg["score"]:
        raise ValueError("Manifest score floor differs from configuration")
    schema = meta["schema"]
    hashed = schema == 2
    v2_fields = {"frames_sha256", "manifest_sha256", "protocol_sha256", "max_detections_per_frame",
                 "method_order", "warmup_per_method_per_size", "batch_merge"}
    if type(schema) is not int or schema not in (1, 2) or (not hashed and v2_fields & meta.keys()):
        raise ValueError("Invalid benchmark manifest schema")
    if hashed:
        digest = meta.pop("manifest_sha256")
        if digest != _digest(meta):
            raise ValueError("Manifest SHA-256 mismatch")
        limit = meta["max_detections_per_frame"]
        if type(limit) is not int or limit <= 0:
            raise ValueError("Invalid frame detection limit")
        if meta["method_order"] != list(cfg["methods"]):
            raise ValueError("Benchmark method order mismatch")
        if meta.get("batch_merge", "nms") != cfg.get("batch_merge", "nms"):
            raise ValueError("Benchmark merge policy mismatch")
    frames = {f["image_id"]: f for f in meta["frames"]}
    if not frames or len(frames) != len(meta["frames"]):
        raise ValueError("Missing or repeated source ID in manifest")
    pending = {(i, m, r) for i in frames for m in cfg["methods"] for r in range(cfg["repeats"])}
    stages = ("decode", "plan", "crop", "detector", "project", "merge", "total")
    times = {m: {} for m in cfg["methods"]}
    checksum = hashlib.sha256()
    with (output / "frames.jsonl").open("rb") as file:
        for line in file:
            checksum.update(line)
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
            if not hashed and ("protocol_sha256" in row or "before_frame_cap" in stats):
                raise ValueError(f"Schema 2 record in a legacy benchmark manifest at {key}")
            if hashed:
                if row["protocol_sha256"] != meta["protocol_sha256"]:
                    raise ValueError("Mismatched research protocol")
                if len(row["detections"]) != min(limit, stats["before_frame_cap"]):
                    raise ValueError(f"Invalid frame top-k at {key}")
            requested = cfg["methods"][row["method"]]
            if any(stats[k] != requested[k] for k in ("mode", "input_size") if k in requested):
                raise ValueError(f"Inconsistent detector inputs at {key}")
            expected_iou = None if requested["mode"] == "native" else cfg["iou"]
            if stats["score"] != cfg["score"] or stats["iou"] != expected_iou:
                raise ValueError(f"Inconsistent score floor or merge IoU at {key}")
            sizes = stats["batch_sizes"]
            if requested["mode"] == "context":
                index = stats["overview_tile_id"]
                whole = [0, 0, row["width"], row["height"]]
                if index is None:
                    if stats["windows"] != [whole]:
                        raise ValueError(f"Missing overview at {key}")
                elif (type(index) is not int or index < 1 or index != len(stats["windows"]) - 1
                      or stats["windows"][index] != whole or sizes[-1:] != [1]):
                    raise ValueError(f"Invalid overview at {key}")
            if (not sizes or any(type(n) is not int or n <= 0 for n in sizes)
                    or sum(sizes) != len(stats["windows"])):
                raise ValueError(f"Invalid batch sizes or input count at {key}")
            # Early records did not distinguish crop retries from detector calls.
            calls = len(sizes) + sum(r.get("stage") != "crop" for r in stats["retries"])
            if type(stats["calls"]) is not int or stats["calls"] != calls:
                raise ValueError(f"Invalid detector call count at {key}")
            size = f"{row['width']}x{row['height']}"
            series = times[row["method"]]
            if size not in series:
                series[size] = {key: [] for key in (*stages, "peak")}
            peak = row.get("memory", {}).get("gpu_peak_allocated_bytes")
            if peak is not None:
                series[size]["peak"].append(peak)
            for stage in stages:
                value = stats["timings_ms"][stage]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid {stage} time at {key}")
                series[size][stage].append(value)
    if pending:
        raise ValueError(f"Missing (image ID, method, repeat): {sorted(pending)[:10]}")
    if hashed and checksum.hexdigest() != meta["frames_sha256"]:
        raise ValueError("frames.jsonl SHA-256 mismatch (candidate or measurement content changed)")
    if not hashed:
        warnings.warn("Legacy schema 1: candidate and measurement contents have no SHA-256", UserWarning)

    def summarize(series):
        samples = len(series["total"])
        peak = series["peak"]
        return dict(samples=samples, p95_eligible=samples >= 20,
                    gpu_peak_allocated_bytes=max(peak) if len(peak) == samples else None,
                    timings_ms={stage: _summary(series[stage]) for stage in stages})

    return {method: {
        "samples": sum(len(values["total"]) for values in series.values()),
        "integrity": "sha256" if hashed else "legacy-unhashed",
        "by_resolution": {size: summarize(values) for size, values in series.items()},
    } for method, series in times.items()}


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
    parser.add_argument("--adapter", help="Registered adapter name, defaults to config.adapter or rfdetr")
    parser.add_argument("--require-groups", action="store_true", help="Require group_id on both splits")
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

        config = json.loads(args.config.read_text(encoding="utf-8"))
        if args.adapter:
            if config.setdefault("adapter", args.adapter) != args.adapter:
                parser.error("--adapter disagrees with config.adapter")

        def factory():
            from volokitin_vision import load_model

            return load_model(config.get("adapter", "rfdetr"), device=args.device,
                              weights=args.weights, checkpoint=args.checkpoint)

        with redirect_stdout(sys.stderr):
            summary = collect(load_dataset(args.dataset), config, args.output, factory,
                              require_groups=args.require_groups)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"collect: {exc}")
