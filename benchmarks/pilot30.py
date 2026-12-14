"""Live Pilot 30, from decoded RGB to boxes. See protocol30.md."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter

import torch

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.images import open_rgb
from volokitin_vision.tiling import nms, project
from volokitin_vision.tiling.seams import seam_nms

from . import baselines18, limits28, routes30, vote_adapter
from .transfer09 import sha
from .vision17 import write


SEED = routes30.SEED
REPEATS = 3
WARMUP = 2
METHODS = ("whole2048", "grid1024", "priority-4", "uniform", "random", "person",
           "evidence", "scout", "sparse", "focus", "reserve", "dense")
HEAD = "8b7025af2d090b3ac1683f5670e29338350e601fd0577fbaaa33135cd625f6ee"
PROTOCOL = "336ecea34db09ff1604c3d4d29e53a43a8d91c8e84941238bd7415e8041a4041"


def configuration(device, torch_version, rf_version):
    return dict(device=device, torch=str(torch_version), version=rf_version,
                rf=baselines18.WEIGHTS["rf"], checkpoint=HEAD, seed=SEED, repeats=REPEATS,
                warmup=WARMUP, methods=list(METHODS), protocol_sha256=PROTOCOL)


def signature(detections):
    raw = json.dumps(detections, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def merge(overview, local):
    """Retain local provenance after the preview competes for final ranking."""
    joins = []
    stitched = seam_nms(local, .5, joins=joins)
    sources = {stitched[r["detection"]]: r["tile_ids"] for r in joins}
    result = nms([*stitched, *(d for d in overview if d.category_id == 1)], .5)[:500]
    retained = [dict(detection=i, tile_ids=sources[d]) for i, d in enumerate(result) if d.tile_id == -1]
    return result, retained


def _batch(base, rgb, regions, offset, timings):
    """Use a strict one-answer-per-crop contract even on empty batches."""
    start = perf_counter()
    images = [rgb if offset == 0 else rgb.crop(window) for window in regions]
    t = perf_counter()
    timings["crop"] += (t-start)*1000
    predictions = base.predict_batch(images, 0., input_size=640)
    base.synchronize()
    start = perf_counter()
    timings["detector"] += (start-t)*1000
    categories = {c.head_index: c for c in base.categories}
    output = []
    for i, (window, rows) in enumerate(zip(regions, predictions, strict=True), offset):
        if len(rows) > 300:
            raise ValueError("Exceeded the RF input cap")
        for p in rows:
            if not 0 <= p.score <= 1:
                raise ValueError("Invalid score")
            category = categories.get(p.head_index)
            if category is None or p.score == 0 or (offset and category.category_id != 1):
                continue
            det = project(p, window, i, category)
            if det is not None:
                output.append(det)
    timings["project"] += (perf_counter()-start)*1000
    return output


def routed(image, base, method, image_id, *, save_input=False):
    base.synchronize()
    if base.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    rgb = open_rgb(image)
    ready = perf_counter()
    elapsed = dict(decode=(ready-start)*1000, plan=0., crop=0., detector=0., project=0.)
    full = [(0, 0, *rgb.size)]
    preview = _batch(base, rgb, full, 0, elapsed)
    t = perf_counter()
    overview = nms(preview, .5)
    signal = routes30.signals(overview, rgb, measure_texture=method in routes30.USES_TEXTURE)
    selected = routes30.choose(method, *rgb.size, image_id, signal)
    grid = routes30.windows(*rgb.size)
    crops = [grid[j] for j in selected]
    elapsed["plan"] = (perf_counter()-t)*1000
    batches, local = [1], []
    for i in range(0, len(crops), 4):
        batch = crops[i:i+4]
        local.extend(_batch(base, rgb, batch, i+1, elapsed))
        batches.append(len(batch))
    t = perf_counter()
    boxes, joins = merge(overview, local)
    base.synchronize()
    finish = perf_counter()
    elapsed.update(merge=(finish-t)*1000, total=(finish-ready)*1000)
    stats = dict(mode="route", input_size=640, weights_sha256=base.weights_sha256,
                 windows=full+crops, batch_sizes=batches, calls=len(batches), retries=[],
                 chosen=selected, joins=joins, timings_ms=elapsed)
    record = dict(ms=(finish-start)*1000, memory=limits28.memory(base.device), stats=stats,
                  detections=[asdict(d) for d in boxes])
    if save_input:
        # Dense does not need texture. Archive it outside the timed request
        # so the receiver can independently replay every policy.
        signal["texture"] = routes30.texture(rgb)
        record["route_input"] = signal
    return record


def request(image, image_id, base, vote, method, rep):
    if method in routes30.ROUTES:
        record = routed(image, base, method, image_id, save_input=(method == "dense" and rep == 0))
    else:
        controls = {"whole2048": (base, dict(mode="whole", input_size=2048)),
                    "grid1024": (base, dict(mode="tiled", tile_size=1024, overlap=192,
                                            input_size=1024, batch_size=4)),
                    "priority-4": (vote, dict(mode="native"))}
        record = limits28.request(image, *controls[method])
        stats = record["stats"]
        stats["joins"] = [j for j in stats["joins"] if j["detection"] < len(record["detections"])]
    record["prediction_sha256"] = signature(record["detections"])
    if rep:
        del record["detections"]
    return record


def decision(quality, times, peaks):
    candidate = quality["reserve"]

    def accurate(others, control):
        return (candidate["ap_small"] > max(quality[m]["ap_small"] for m in others)
                and candidate["ap"] >= quality[control]["ap"]
                and candidate["matched"]["small_tp"] >= quality[control]["matched"]["small_tp"])

    peers = [m for m in routes30.FIXED if m != "reserve"]
    same_budget = accurate(peers, "uniform")
    deployment = accurate(("whole2048", "grid1024"), "grid1024")
    timing = times["reserve"]["p95"] <= times["grid1024"]["p95"]
    memory = None if peaks["reserve"] is None else peaks["reserve"] <= peaks["grid1024"]
    return dict(selector_quality=same_budget, deployment_quality=deployment, time_ok=timing, memory_ok=memory,
                cuda_gate=None if memory is None else same_budget and timing and memory,
                deployment_gate=None if memory is None else deployment and timing and memory)


def memory_limit(rows):
    if all(value is None for group in rows.values() for value in group):
        return dict.fromkeys(rows)
    if any(type(value) is not int or value <= 0 for group in rows.values() for value in group):
        raise ValueError("Missing or invalid GPU peak")
    return {key: max(values) for key, values in rows.items()}


def check_route(frame, stats):
    grid = routes30.windows(frame.width, frame.height)
    chosen = stats["chosen"]
    if (not isinstance(chosen, list) or any(type(i) is not int or not 0 <= i < len(grid) for i in chosen)
            or chosen != sorted(set(chosen))):
        raise ValueError("Invalid selected indices")
    windows = [[0, 0, frame.width, frame.height], *(list(grid[i]) for i in chosen)]
    batches = [1] + [min(4, len(chosen)-i) for i in range(0, len(chosen), 4)]
    if (stats["windows"] != windows or stats["batch_sizes"] != batches or stats["calls"] != len(batches)
            or "rf_inputs" in stats):
        raise ValueError("Route windows or batches do not match selection")


def audit(data, file, *, repeats=REPEATS):
    """Reconstruct metrics from first-pass predictions. Check all repeat fingerprints."""
    frames = {f.image_id: f for f in data.valid}
    times, inputs, peaks, reserved = ({key: [] for key in METHODS} for _ in range(4))
    predictions = {key: {} for key in METHODS}
    seen, signatures, signals, decodes = set(), {}, {}, []
    with file.open() as stream:
        for record in map(json.loads, stream):
            key, image_id, rep = (record[k] for k in ("method", "image_id", "rep"))
            if (key not in METHODS or type(image_id) is not int or image_id not in frames
                    or type(rep) is not int or rep not in range(repeats)
                    or frames[image_id].pixel_sha256 != record["pixel_sha256"]
                    or (key, image_id, rep) in seen):
                raise ValueError("Unexpected frame, method or repeat")
            seen.add((key, image_id, rep))
            stats, mem = record["stats"], record["memory"]
            if key in routes30.ROUTES:
                check_route(frames[image_id], stats)
            if stats["retries"] or any(not math.isfinite(record[k]) or record[k] <= 0 for k in ("ms", "decode_ms")):
                raise ValueError("Fallback or invalid timing")
            times[key].append(record["ms"])
            inputs[key].append(stats.get("rf_inputs", len(stats["windows"])))
            peaks[key].append(mem["peak"])
            reserved[key].append(mem.get("reserved_peak"))
            if key == "whole2048":
                decodes.append(record["decode_ms"])
            ident = (record["prediction_sha256"], stats.get("chosen"), stats.get("extra_windows"), stats["joins"])
            if rep == 0:
                if signature(record["detections"]) != ident[0]:
                    raise ValueError("Invalid prediction hash")
                predictions[key][image_id] = [baselines18._detection(t) for t in record["detections"]]
                if key == "dense":
                    signals[image_id] = record["route_input"]
                signatures[key, image_id] = ident
            elif signatures.get((key, image_id)) != ident or "detections" in record:
                raise ValueError("Changed predictions or routing between repeats")
    if len(seen) != len(METHODS)*len(frames)*repeats:
        raise ValueError("Incomplete Pilot 30 measurements")
    for frame in frames.values():
        for key in routes30.ROUTES:
            expected = routes30.choose(key, frame.width, frame.height, frame.image_id, signals[frame.image_id])
            if expected != signatures[key, frame.image_id][1]:
                raise ValueError("Route does not match preview")
    quality = {m: baselines18.summarize(data.valid, predicted, data.categories)
               for m, predicted in predictions.items()}
    elapsed = {key: limits28.distribution(values) for key, values in times.items()}
    allocated, cache = [memory_limit(rows) for rows in (peaks, reserved)]
    if (allocated["reserve"] is None) != (cache["reserve"] is None):
        raise ValueError("Missing GPU peak")
    if allocated["reserve"] is not None and any(
            a > b for m in METHODS for a, b in zip(peaks[m], reserved[m], strict=True)):
        raise ValueError("Inconsistent peak memory")
    return dict(file_sha256=sha(file), methods=quality, elapsed_ms=elapsed,
                decode_ms=limits28.distribution(decodes), peak_allocated=allocated, peak_reserved=cache,
                inputs={m: sum(values)//repeats for m, values in inputs.items()},
                **decision(quality, elapsed, allocated))


def run(root, weights, checkpoint, output, device, *, local_screen=False):
    if local_screen and device not in ("cpu", "mps"):
        raise ValueError("Only CPU and MPS allow a single-pass local screen")
    if sha(weights) != baselines18.WEIGHTS["rf"] or sha(checkpoint) != HEAD:
        raise ValueError("Unexpected RF or VV weights")
    base = load_model(device=device, weights=weights).adapter
    vote = vote_adapter.VoteDetector(base, vote_adapter.load_head(checkpoint), adaptive=True)
    if base.max_detections != 300 or vote.meta["seed"] != 42 or base.device != device or base.version != "1.13.2":
        raise ValueError("Unexpected device, cap, vote head or RF version")
    output.mkdir(parents=True, exist_ok=False)
    config = configuration(device, torch.__version__, base.version)
    if local_screen:
        config.update(repeats=1, warmup=1, local_screen=True)
    write(output/"config.json", config)
    rng = random.Random(SEED)
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        file = output/f"{domain}.jsonl"
        with read_frame(data.valid[0].path) as rgb:
            for _ in range(config["warmup"]):
                for key in METHODS:
                    request(rgb, data.valid[0].image_id, base, vote, key, -1)
        with file.open("x") as stream:
            for rep in range(config["repeats"]):
                for frame in rng.sample(list(data.valid), len(data.valid)):
                    start = perf_counter()
                    with read_frame(frame.path) as rgb:
                        decode = (perf_counter()-start)*1000
                        if pixel_digest(rgb) != frame.pixel_sha256:
                            raise ValueError("Changed image")
                        for method in rng.sample(METHODS, len(METHODS)):
                            record = request(rgb, frame.image_id, base, vote, method, rep)
                            record.update(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                                          method=method, rep=rep, decode_ms=decode)
                            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=stream, flush=True)
                            print(domain, frame.image_id, rep, method, round(record["ms"]), flush=True)
        write(output/f"{domain}.json", audit(data, file, repeats=config["repeats"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "checkpoint", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    parser.add_argument("--local-screen", action="store_true")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
