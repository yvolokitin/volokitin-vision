"""Recompute the Pilot 29 receipt and per-domain decisions without running either ZIP."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import random
import re
import stat
import zipfile
import zlib

from volokitin_vision.tiling import grid
from benchmarks import baselines18


HEAD = "8b7025af2d090b3ac1683f5670e29338350e601fd0577fbaaa33135cd625f6ee"
RF = baselines18.WEIGHTS["rf"]
COMBINED = hashlib.sha256((RF+HEAD).encode()).hexdigest()
SEED = 280042
METHODS = {"whole2048": dict(mode="whole", input_size=2048),
           "grid1024": dict(mode="tiled", tile_size=1024, overlap=192, input_size=1024, batch_size=4),
           "priority-4": dict(mode="native")}
DOMAINS = {"native8": 4, "uav": 32, "sea": 45}
FILES = {"config.json", *(f"{domain}.{ext}" for domain in DOMAINS for ext in ("json", "jsonl"))}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def member(z, name):
    with z.open(name) as stream:
        return digest(stream)


def pairs(items):
    result = dict(items)
    check(len(items) == len(result), "Duplicate JSON field")
    return result


def decode(raw):
    def number(token):
        value = float(token)
        check(math.isfinite(value), "Nonfinite JSON number")
        return value

    return json.loads(raw, object_pairs_hook=pairs, parse_float=number, parse_constant=number)


def same(a, b):
    """JSON equality with explicit distinctions between booleans and numeric fields."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def bounded(z, results):
    infos = z.infolist()
    names = {i.filename for i in infos}
    check(len(names) == len(infos), "Duplicate ZIP member")
    if results:
        check(names == FILES | {"receipt.json"}, "Wrong result members")
    else:
        check({"kit.json", "__main__.py", "VV-Vote-22.vvpt"} <= names, "Incomplete kit")
    check(sum(i.file_size for i in infos) <= 192*1024**2, "Oversized archive")
    for item in infos:
        limit = 96*1024**2 if results and item.filename.endswith(".jsonl") else 4*1024**2
        check(item.orig_filename == item.filename and item.file_size <= limit
              and not item.flag_bits & 1 and not item.is_dir()
              and stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG)
              and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
              f"Invalid member {item.filename}")


def kit_identity(path, expected):
    from tools.launch29 import check_kit
    with path.open("rb") as stream:
        sha = digest(stream)
    check(expected is None or expected == sha, "Wrong trusted kit SHA-256")
    with zipfile.ZipFile(path) as z:
        bounded(z, False)
        metadata = decode(z.read("kit.json"))
        check(metadata["format"] == "vv-pilot29/1"
              and metadata["files"]["VV-Vote-22.vvpt"] == member(z, "VV-Vote-22.vvpt") == HEAD,
              "Unexpected Pilot 29 checkpoint")
    check(check_kit(path) == sha, "Kit identity changed")
    return sha


def receipt(z, sha):
    bounded(z, True)
    record = decode(z.read("receipt.json"))
    check(set(record) == {"format", "kit_sha256", "files", "gpu", "versions", "started", "finished"}
          and record["format"] == "vv-pilot29-results/1" and record["kit_sha256"] == sha,
          "Incorrect return identity")
    check(record["files"] == {k: member(z, k) for k in FILES}, "Result digest mismatch")
    gpu = record["gpu"]
    check(set(gpu) == {"index", "name", "uuid", "driver"} and type(gpu["index"]) is int
          and 0 <= gpu["index"] < 4 and gpu["name"] == "NVIDIA GeForce RTX 3090"
          and re.fullmatch(r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", gpu["uuid"])
          and re.fullmatch(r"\d+(?:\.\d+)+", gpu["driver"]), "Unexpected GPU")
    versions = record["versions"]
    check(set(versions) == {"python", "torch", "cuda", "torchvision", "rfdetr", "numpy", "pillow"}
          and all(isinstance(s, str) and re.fullmatch(r"\d+\.\d+[\w.+-]*", s) for s in versions.values())
          and versions["rfdetr"] == "1.13.2" and re.fullmatch(r"\d+\.\d+", versions["cuda"])
          and "+cpu" not in versions["torch"], "Unexpected runtime")
    start, end = (datetime.fromisoformat(record[k]) for k in ("started", "finished"))
    check(start.utcoffset() == end.utcoffset() == timedelta(0) and start <= end, "Invalid run interval")
    config = dict(device="cuda", torch=versions["torch"], version=versions["rfdetr"], rf=RF,
                  checkpoint=HEAD, seed=SEED, repeats=3, warmup=2, methods=METHODS)
    check(same(decode(z.read("config.json")), config), "Changed protocol or weights")
    return record, (end-start).total_seconds()*1000+1000


def numeric(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate_time(row):
    t = row["stats"]["timings_ms"]
    check(set(t) == {"decode", "plan", "crop", "detector", "project", "merge", "total"}
          and all(numeric(v) and v >= 0 for v in t.values()) and t["detector"] > 0
          and sum(t[k] for k in ("plan", "crop", "detector", "project", "merge")) <= t["total"]+1e-6
          and numeric(row["ms"]) and row["ms"] >= t["decode"]+t["total"]-1e-6
          and numeric(row["decode_ms"]) and row["decode_ms"] > 0, "Inconsistent elapsed time")
    mem = row["memory"]
    check(set(mem) == {"peak", "reserved_peak"} and all(type(v) is int for v in mem.values())
          and 0 < mem["peak"] <= mem["reserved_peak"] <= 24*1024**3, "Invalid CUDA memory peaks")


def geometry(frame, method, stats):
    tiled = method == "grid1024"
    native = method == "priority-4"
    windows = [list(w) for w in grid(frame.width, frame.height, 1024, 192)]
    layout = windows if tiled else [[0, 0, frame.width, frame.height]]
    batches = [min(4, len(layout)-i) for i in range(0, len(layout), 4)]
    expected = dict(mode=METHODS[method]["mode"], windows=layout, batch_sizes=batches, calls=len(batches),
                    score=0., iou=None if native else .5, retries=[], input_size=METHODS[method].get("input_size"),
                    weights_sha256=COMBINED if native else RF)
    if tiled:
        expected.update(candidate_score_exclusive=0., seam_score_exclusive=.25, overview_tile_id=None)
    if native:
        chosen = stats["extra_windows"]
        check(len(chosen) == math.ceil(len(windows)/4) and chosen == sorted(set(chosen))
              and all(type(i) is int and 0 <= i < len(windows) for i in chosen), "Invalid priority windows")
        expected.update(rf_weights=RF, vote_weights=HEAD, vote_seed=42, vote_device="cpu",
                        vote_windows=len(windows), rf_inputs=len(windows)+4*len(chosen),
                        rf_max_batch=4, rf_input_size=640, vote_iou=.5, extra_windows=chosen)
    dropped = stats["dropped"]
    check(set(dropped) == {"unknown_head", "invalid_score", "invalid_box", "excluded_class", "below_score"}
          and all(type(v) is int and v >= 0 for v in dropped.values())
          and dropped["invalid_score"] == 0 and (not native or not any(dropped.values())), "Invalid counters")
    check(same(expected, {k: v for k, v in stats.items() if k not in ("joins", "dropped", "timings_ms")}),
          "Changed input plan, model, batch policy or retries")
    joins = {}
    for entry in stats["joins"]:
        ids, idx = entry["tile_ids"], entry["detection"]
        check(tiled and set(entry) == {"detection", "tile_ids"}
              and type(idx) is int and max(joins, default=-1) < idx < 500
              and len(ids) >= 2 and ids == sorted(set(ids))
              and all(type(i) is int and 0 <= i < len(layout) for i in ids), "Invalid joined tiles")
        l, t, r, b = zip(*(layout[i] for i in ids))
        joins[idx] = [min(l), min(t), max(r), max(b)]
    return layout, joins


def check_rows(data, file, rng, summary):
    elapsed = 0.
    times = {key: [] for key in METHODS}
    peaks = dict.fromkeys(METHODS, 0)
    reserved = dict.fromkeys(METHODS, 0)
    with file.open("rb") as stream:
        for rep in range(3):
            for f in rng.sample(list(data.valid), len(data.valid)):
                decoded = None
                for method in rng.sample(list(METHODS), len(METHODS)):
                    raw = stream.readline(1024**2)
                    check(raw.endswith(b"\n"), "Incomplete or oversized record")
                    row = decode(raw)
                    check(set(row) == {"ms", "memory", "stats", "detections", "method", "rep",
                                       "image_id", "pixel_sha256", "decode_ms"}
                          and type(row["rep"]) is int and type(row["image_id"]) is int
                          and (row["rep"], row["image_id"], row["method"], row["pixel_sha256"])
                          == (rep, f.image_id, method, f.pixel_sha256), "Unexpected frame, pixel digest or order")
                    validate_time(row)
                    times[method].append(row["ms"])
                    peaks[method] = max(peaks[method], row["memory"]["peak"])
                    reserved[method] = max(reserved[method], row["memory"]["reserved_peak"])
                    if decoded is None:
                        decoded = row["decode_ms"]
                        elapsed += decoded
                    check(row["decode_ms"] == decoded, "Decode time changed within request")
                    elapsed += row["ms"]
                    windows, joins = geometry(f, method, row["stats"])
                    dets = row["detections"]
                    check(isinstance(dets, list) and len(dets) <= (300 if method == "whole2048" else 500)
                          and max(joins, default=-1) < len(dets)
                          and dets == sorted(dets, key=lambda d: -d["score"]), "Unranked or excessive detections")
                    for j, d in enumerate(dets):
                        tile, box = d["tile_id"], d["xyxy"]
                        check(type(tile) is int and (tile == -1 if j in joins else 0 <= tile < len(windows)),
                              "Invalid detection provenance")
                        window = joins[j] if j in joins else windows[tile]
                        x, y, r, b = box
                        check(set(d) == {"category_id", "name", "score", "xyxy", "tile_id", "window"}
                              and type(d["category_id"]) is int and (d["category_id"], d["name"]) == (1, "person")
                              and same(window, d["window"]) and all(map(numeric, box))
                              and window[0] <= x < r <= window[2] and window[1] <= y < b <= window[3]
                              and numeric(d["score"]) and (.25 if j in joins else 0) < d["score"] <= 1,
                              "Invalid source box")
        check(not stream.read(1), "Extra records")
    for key, values in times.items():
        p95 = sorted(values)[(95*len(values)-1)//100]
        check(same(summary["elapsed_ms"][key]["p95"], p95), "Changed request summary p95")
    check(same(summary["peak_allocated"], peaks) and same(summary["peak_reserved"], reserved),
          "Changed memory summary")
    decision = summary["development_gate"] and peaks["priority-4"] <= peaks["grid1024"]
    check(type(decision) is bool and decision is summary["cuda_gate"], "Changed CUDA summary")
    return elapsed


def verify(kit, results, data, kit_sha256=None):
    """Check a complete return relative to a trusted local kit and Pilot 09 validation data."""
    from benchmarks import limits28
    sha = kit_identity(Path(kit), kit_sha256)
    rng = random.Random(SEED)
    domains = {}
    elapsed = 0.
    with zipfile.ZipFile(results) as z:
        info, duration = receipt(z, sha)
        for key, n in DOMAINS.items():
            dataset = baselines18.dataset(Path(data), key)
            check(len(dataset.valid) == n, "Unexpected cohort size")
            path = zipfile.Path(z, f"{key}.jsonl")
            stored = decode(z.read(f"{key}.json"))
            elapsed += check_rows(dataset, path, rng, stored)
            report = limits28.audit(dataset, path, None)
            check(same(stored, decode(json.dumps(report, allow_nan=False))), f"Changed {key} summary")
            check(type(report["cuda_gate"]) is bool, "Missing CUDA gate")
            domains[key] = report
        check(elapsed <= duration, "Recorded requests exceed the run duration")
    return dict(verified=True, kit_sha256=sha, gpu=info["gpu"], versions=info["versions"], domains=domains,
                all_cuda_gates=all(v["cuda_gate"] for v in domains.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "results", "data"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--kit-sha256")
    try:
        import torch
        torch.set_num_threads(1)
        result = verify(**vars(parser.parse_args()))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OSError, RuntimeError,
            ArithmeticError, EOFError, zipfile.BadZipFile, zlib.error, ImportError) as exc:
        parser.exit(1, f"Pilot 29 verification failed: {exc}\n")


if __name__ == "__main__":
    main()
