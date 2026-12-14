"""Repeated RGB-to-box measurements, one request at a time. See pilot24.md."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.inference import predict

from . import baselines18, vote_adapter
from .transfer09 import sha
from .vision17 import write


METHODS = ("whole2048", "grid1024", "priority-4")
REPEATS = 3
SEED = 280042


def distribution(values):
    return dict(mean=statistics.fmean(values), p50=statistics.median(values),
                p95=sorted(values)[math.ceil(.95*len(values))-1], n=len(values))


def schedule(frames, rng):
    for rep in range(REPEATS):
        for frame in rng.sample(list(frames), len(frames)):
            yield rep, frame, rng.sample(METHODS, len(METHODS))


def memory(device):
    if device.startswith("cuda"):
        return dict(peak=torch.cuda.max_memory_allocated(), reserved_peak=torch.cuda.max_memory_reserved())
    if device == "mps":
        return dict(peak=None, current=torch.mps.current_allocated_memory(),
                    driver=torch.mps.driver_allocated_memory())
    return dict(peak=None)


def request(image, adapter, options):
    adapter.synchronize()
    if adapter.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = predict(adapter, image, classes=["person"], score=0., **options)
    boxes = result.detections[:500]
    adapter.synchronize()
    ms = 1000*(time.perf_counter()-start)
    if result.stats["retries"]:
        raise ValueError("Unexpected fallback")
    return dict(ms=ms, memory=memory(adapter.device), stats=result.stats,
                detections=[asdict(d) for d in boxes])


def gate(metrics, times):
    vv, grid, whole = (metrics[name] for name in ("priority-4", "grid1024", "whole2048"))
    return (times["priority-4"]["p95"] <= times["grid1024"]["p95"]
            and vv["ap_small"] > max(grid["ap_small"], whole["ap_small"])
            and vv["ap"] >= grid["ap"]
            and vv["matched"]["small_tp"] >= grid["matched"]["small_tp"])


def signature(detections):
    return [(v["category_id"], v["name"], v["score"], tuple(v["xyxy"])) for v in detections]


def memory_limit(rows):
    """Report peaks only where the backend measures them for every request."""
    if all(value is None for group in rows.values() for value in group):
        return {key: None for key in METHODS}
    if any(type(value) is not int or value <= 0 for group in rows.values() for value in group):
        raise ValueError("Missing or invalid GPU peak")
    return {key: max(rows[key]) for key in METHODS}


def audit(data, file, reference=None):
    if reference is not None:
        with reference.open() as stream:
            control = {v["image_id"]: v["routes"]["priority-4"] for v in map(json.loads, stream)}
    metrics, timings, decode = {}, {}, []
    allocated, reserved = {k: [] for k in METHODS}, {k: [] for k in METHODS}
    seen, changes = {}, {k: 0 for k in METHODS}
    differs = dict(selection=0, predictions=0) if reference is not None else None
    frames = {f.image_id: f for f in data.valid}
    with file.open() as stream:
        for record in map(json.loads, stream):
            i, key, rep = record["image_id"], record["method"], record["rep"]
            if (frames[i].pixel_sha256 != record["pixel_sha256"] or key not in METHODS
                    or rep not in range(REPEATS) or (i, key, rep) in seen):
                raise ValueError("Unexpected record")
            if key == "whole2048":
                decode.append(record["decode_ms"])
            if not all(math.isfinite(record[k]) and record[k] > 0 for k in ("ms", "decode_ms")):
                raise ValueError("Missing or invalid timing")
            allocated[key].append(record["memory"]["peak"])
            reserved[key].append(record["memory"].get("reserved_peak"))
            timings.setdefault(key, []).append(record["ms"])
            dets = record["detections"]
            seen[i, key, rep] = True
            if rep == 0:
                metrics.setdefault(key, {})[i] = [baselines18._detection(t) for t in dets]
                if key == "priority-4" and reference is not None:
                    old = control[i]
                    if old["inputs"] != record["stats"]["rf_inputs"]:
                        raise ValueError("Changed input count")
                    differs["selection"] += old["chosen"] != record["stats"]["extra_windows"]
                    differs["predictions"] += signature(old["detections"]) != signature(dets)
            elif (i, key, 0) in seen:
                changes[key] += metrics[key][i] != [baselines18._detection(t) for t in dets]
            else:
                raise ValueError("Missing first repeat")
    if len(seen) != len(frames)*len(METHODS)*REPEATS:
        raise ValueError("Incomplete records")
    stats = {k: distribution(v) for k, v in timings.items()}
    quality = {k: baselines18.summarize(data.valid, boxes, data.categories) for k, boxes in metrics.items()}
    peaks, cache = memory_limit(allocated), memory_limit(reserved)
    passed = gate(quality, stats)
    cuda_gate = None
    if peaks["grid1024"] is not None:
        if any(cache[k] is None or any(a > b for a, b in zip(allocated[k], reserved[k], strict=True))
               for k in METHODS):
            raise ValueError("Reserved GPU memory below allocated memory")
        cuda_gate = passed and peaks["priority-4"] <= peaks["grid1024"]
    elif cache["grid1024"] is not None:
        raise ValueError("Missing allocation peaks")
    return dict(file_sha256=sha(file), methods=quality, elapsed_ms=stats, decode_ms=distribution(decode),
                changes=changes, differences_from_replay=differs, development_gate=passed,
                cuda_gate=cuda_gate, peak_allocated=peaks, peak_reserved=cache)


def run(root, weights, checkpoint, replay, output, device):
    base = load_model(device=device, weights=weights).adapter
    vote = vote_adapter.VoteDetector(base, vote_adapter.load_head(checkpoint), adaptive=True)
    if vote.meta["seed"] != 42 or checkpoint.suffix != ".vvpt":
        raise ValueError("Use the exported cross-42 head")
    methods = dict(zip(METHODS, (
        (base, dict(mode="whole", input_size=2048)),
        (base, dict(mode="tiled", tile_size=1024, overlap=192, input_size=1024, batch_size=4)),
        (vote, dict(mode="native")),
    ), strict=True))
    output.mkdir(parents=True, exist_ok=False)
    write(output/"config.json", dict(device=base.device, torch=str(torch.__version__), version=base.version,
                                     rf=base.weights_sha256, checkpoint=sha(checkpoint), seed=SEED,
                                     repeats=REPEATS, warmup=2, methods={k: v[1] for k, v in methods.items()}))
    rng = random.Random(SEED)
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        file = output/f"{domain}.jsonl"
        with read_frame(data.valid[0].path) as rgb:
            for _ in range(2):
                for key in METHODS:
                    request(rgb, *methods[key])
        with file.open("x") as stream:
            for rep, frame, order in schedule(data.valid, rng):
                start = time.perf_counter()
                with read_frame(frame.path) as rgb:
                    decode = (time.perf_counter()-start)*1000
                    if pixel_digest(rgb) != frame.pixel_sha256:
                        raise ValueError("Changed image")
                    for key in order:
                        record = request(rgb, *methods[key])
                        record.update(method=key, rep=rep, image_id=frame.image_id,
                                      pixel_sha256=frame.pixel_sha256, decode_ms=decode)
                        print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=stream, flush=True)
                        print(domain, frame.image_id, rep, key, round(record["ms"]), flush=True)
        write(output/f"{domain}.json", audit(data, file, replay/file.name if replay is not None else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "checkpoint", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Optional Pilot 27 control directory")
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
