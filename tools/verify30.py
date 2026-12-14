"""Recompute the Pilot 30 CUDA comparison from trusted inputs without executing either ZIP."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import re
import stat
import zipfile
import zlib

from PIL import ImageChops

from benchmarks import baselines18
from tools import verify29
from tools.verify29 import HEAD, RF, check, decode, digest, member, numeric, same
from volokitin_vision.datasets.coco import read_frame
from volokitin_vision.detectors import Detection
from volokitin_vision.tiling import grid, nms


DOMAINS = {"native8": 4, "uav": 32, "sea": 45}
METHODS = ("whole2048", "grid1024", "priority-4", "uniform", "random", "person",
           "evidence", "scout", "sparse", "focus", "reserve", "dense")
SEED = 300042
REPEATS = 3
MIB = 1024**2


def protocol_digest():
    protocol = Path(__file__).resolve().parents[1]/"benchmarks"/"protocol30.md"
    with protocol.open("rb") as stream:
        return digest(stream)


def kit_identity(path, expected):
    """The recorded SHA identifies the original application, including its Python sources."""
    with path.open("rb") as stream:
        sha = digest(stream)
    check(expected is None or expected == sha, "Wrong trusted kit SHA-256")
    with zipfile.ZipFile(path) as z:
        verify29.bounded(z, False)
        metadata = decode(z.read("kit.json"))
        check(metadata["format"] == "vv-pilot30/1"
              and metadata["files"]["VV-Vote-22.vvpt"] == member(z, "VV-Vote-22.vvpt") == HEAD,
              "Unexpected Pilot 30 checkpoint")
        check("benchmarks/protocol30.md" in z.namelist()
              and member(z, "benchmarks/protocol30.md") == protocol_digest(), "Missing or changed kit protocol")
    from tools.launch30 import check_kit
    check(check_kit(path) == sha, "Kit identity changed")
    return sha


def receipt(z, sha):
    from benchmarks import pilot30

    files = {"config.json", *(f"{domain}.{suffix}" for domain in DOMAINS for suffix in ("json", "jsonl"))}
    entries = z.infolist()
    check(len(entries) == len(files)+1 and set(z.namelist()) == files | {"receipt.json"},
          "Missing, duplicate or unexpected result members")
    check(sum(i.file_size for i in entries) <= 512*MIB, "Oversized return")
    for item in entries:
        limit = 256 if item.filename.endswith(".jsonl") else 8
        check(item.orig_filename == item.filename and item.file_size <= limit*MIB
              and not item.flag_bits & 1 and not item.is_dir()
              and stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG)
              and item.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED),
              f"Invalid member {item.filename}")
    record = decode(z.read("receipt.json"))
    check(set(record) == {"format", "kit_sha256", "files", "gpu", "versions", "started", "finished"}
          and record["format"] == "vv-pilot30-results/1" and record["kit_sha256"] == sha,
          "Incorrect return identity")
    check(record["files"] == {k: member(z, k) for k in files}, "Result digest mismatch")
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
                  checkpoint=HEAD, seed=SEED, repeats=REPEATS, warmup=2, methods=list(METHODS),
                  protocol_sha256=protocol_digest())
    check(same(pilot30.configuration("cuda", versions["torch"], versions["rfdetr"]), config)
          and same(decode(z.read("config.json")), config), "Changed protocol or weights")
    return record, (end-start).total_seconds()*1000 + 1000  # Receipt timestamps omit fractional seconds.


def texture(image):
    """Recompute the two directional mean differences from Pillow histograms."""
    gray = image.convert("L")
    scores = []
    for l, t, r, b in grid(*image.size, 1024, 192):
        mean = Fraction()
        for dx, dy in ((1, 0), (0, 1)):
            count = (r - l - dx) * (b - t - dy)
            if count:
                a = gray.crop((l, t, r - dx, b - dy))
                c = gray.crop((l + dx, t + dy, r, b))
                frequencies = ImageChops.difference(a, c).histogram()
                mean += Fraction(sum(i*n for i, n in enumerate(frequencies)), count)
        scores.append(math.floor(mean * 1_000_000 / 510 + Fraction(1, 2)))
    return scores


def geometry(frame, method, stats):
    """Verify global input, selected 1024 crops, independent overview batch and local joins."""
    check(isinstance(stats["joins"], list), "Invalid joins")
    if method in verify29.METHODS:
        return verify29.geometry(frame, method, stats)
    crops = grid(frame.width, frame.height, 1024, 192)
    chosen = stats["chosen"]
    check(isinstance(chosen, list) and all(type(i) is int and 0 <= i < len(crops) for i in chosen)
          and chosen == sorted(set(chosen)), "Invalid selected indices")
    if method == "dense":
        check(len(chosen) == len(crops), "Incomplete dense grid")
    elif method != "sparse":
        check(len(chosen) == math.ceil(len(crops)/4), "Incorrect crop budget")
    windows = [[0, 0, frame.width, frame.height], *(list(crops[i]) for i in chosen)]
    batches = [1] + [min(4, len(chosen)-i) for i in range(0, len(chosen), 4)]
    expected = dict(mode="route", input_size=640, weights_sha256=RF, windows=windows,
                    batch_sizes=batches, calls=len(batches), retries=[], chosen=chosen)
    check(same(expected, {k: v for k, v in stats.items() if k not in ("joins", "timings_ms")}),
          "Changed input plan, model, batch policy or retries")
    joins = {}
    for entry in stats["joins"]:
        ids, idx = entry["tile_ids"], entry["detection"]
        check(set(entry) == {"detection", "tile_ids"}
              and type(idx) is int and max(joins, default=-1) < idx < 500
              and len(ids) >= 2 and ids == sorted(set(ids))
              and all(type(i) is int and 1 <= i < len(windows) for i in ids), "Invalid local join")
        l, t, r, b = zip(*(windows[i] for i in ids))
        joins[idx] = [min(l), min(t), max(r), max(b)]
    return windows, joins


def check_detections(method, dets, windows, joins):
    preview_only = method == "whole2048" or (method not in verify29.METHODS and len(windows) == 1)
    limit = 300 if preview_only else 500
    check(isinstance(dets, list) and len(dets) <= limit and max(joins, default=-1) < len(dets),
          "Too many detections or missing joined detection")
    previous = 1.
    by_input = Counter()
    for j, d in enumerate(dets):
        tile, box, score = d["tile_id"], d["xyxy"], d["score"]
        check(type(tile) is int and (tile == -1 if j in joins else 0 <= tile < len(windows)),
              "Invalid detection provenance")
        window = joins[j] if j in joins else windows[tile]
        if tile >= 0:
            by_input[tile] += 1
        x, y, r, b = box
        check(set(d) == {"category_id", "name", "score", "xyxy", "tile_id", "window"}
              and type(d["category_id"]) is int and (d["category_id"], d["name"]) == (1, "person")
              and same(window, d["window"]) and all(map(numeric, box))
              and window[0] <= x < r <= window[2] and window[1] <= y < b <= window[3]
              and numeric(score) and (.25 if j in joins else 0) < score <= previous,
              "Invalid or unranked source box")
        previous = score
    # Priority exposes a merged native result, without per-input tile IDs.
    check(method == "priority-4" or max(by_input.values(), default=0) <= 300, "Exceeded RF input cap")


def check_preview(frame, signals, detections):
    """Verify that visible preview boxes are consistent with the final per-policy NMS."""
    preview = [Detection(c, "", p, tuple(box), 0, (0, 0, frame.width, frame.height))
               for c, p, *box in signals["proposals"]]
    check(nms(preview, .5) == preview, "Invalid overview ordering or suppression")
    persons = [Detection(1, "person", d.score, d.xyxy, 0, d.window) for d in preview if d.category_id == 1]
    for method, boxes in detections.items():
        actual = [baselines18._detection(t) for t in boxes]
        check(len(preview) + sum(d.tile_id == 0 and d.score <= .05 for d in actual) <= 300,
              "Exceeded overview input cap")
        # Reinsert all person proposals over the preview floor. Any missing box
        # must still be suppressed by a retained result or fall beyond the cap.
        other = [d for d in actual if d.tile_id or d.score <= .05]
        check(nms(other + persons, .5)[:500] == actual, f"Inconsistent preview detections for {method}")


def check_gates(summary, times, peaks):
    """Keep the two comparisons distinct and recompute each resource test from requests."""
    peers = ("uniform", "random", "person", "evidence", "scout", "focus")
    scores = summary["methods"]
    candidate = scores["reserve"]
    p95 = {k: sorted(v)[(95*len(v)-1)//100] for k, v in times.items()}
    for key, value in p95.items():
        check(same(summary["elapsed_ms"][key]["p95"], value), "Changed request summary p95")
    resources = p95["reserve"] <= p95["grid1024"] and peaks["reserve"] <= peaks["grid1024"]
    for field, targets, baseline in (("cuda_gate", peers, "uniform"),
                                     ("deployment_gate", ("grid1024", "whole2048"), "grid1024")):
        passed = (resources and candidate["ap_small"] > max(scores[m]["ap_small"] for m in targets)
                  and candidate["ap"] >= scores[baseline]["ap"]
                  and candidate["matched"]["small_tp"] >= scores[baseline]["matched"]["small_tp"])
        check(passed is summary[field], f"Changed {field} summary")


def check_rows(data, file, rng, summary):
    from benchmarks import pilot30, routes30

    elapsed = 0.
    times = {key: [] for key in METHODS}
    peaks = dict.fromkeys(METHODS, 0)
    reserved = dict.fromkeys(METHODS, 0)
    evidence = {}
    inputs = Counter()
    fields = {"ms", "memory", "stats", "prediction_sha256", "method", "rep", "image_id",
              "pixel_sha256", "decode_ms"}
    with file.open("rb") as stream:
        for rep in range(REPEATS):
            for f in rng.sample(list(data.valid), len(data.valid)):
                decoded, chosen, detections = None, {}, {}
                for method in rng.sample(METHODS, len(METHODS)):
                    raw = stream.readline(MIB)
                    check(raw.endswith(b"\n"), "Incomplete or oversized record")
                    row = decode(raw)
                    expected = fields if rep else fields | {"detections"}
                    if not rep and method == "dense":
                        expected = expected | {"route_input"}
                    check(set(row) == expected and type(row["rep"]) is int and type(row["image_id"]) is int
                          and (row["rep"], row["image_id"], row["method"], row["pixel_sha256"])
                          == (rep, f.image_id, method, f.pixel_sha256), "Unexpected frame, pixel digest or order")
                    verify29.validate_time(row)
                    times[method].append(row["ms"])
                    peaks[method] = max(peaks[method], row["memory"]["peak"])
                    reserved[method] = max(reserved[method], row["memory"]["reserved_peak"])
                    if decoded is None:
                        decoded = row["decode_ms"]
                        elapsed += decoded
                    check(row["decode_ms"] == decoded, "Decode time changed within request")
                    elapsed += row["ms"]
                    stats = row["stats"]
                    windows, joins = geometry(f, method, stats)
                    if method not in verify29.METHODS:
                        chosen[method] = stats["chosen"]
                    key = f.image_id, method
                    stable = [row["prediction_sha256"], stats.get("chosen"), stats.get("extra_windows"),
                              stats["joins"]]
                    if not rep:
                        check_detections(method, row["detections"], windows, joins)
                        inputs[method] += stats.get("rf_inputs", len(windows))
                        if method in chosen:
                            detections[method] = row["detections"]
                        check(pilot30.signature(row["detections"]) == row["prediction_sha256"],
                              "Prediction hash mismatch")
                        evidence[key] = stable
                        if method == "dense":
                            signals = row["route_input"]
                            routes30.validate(f.width, f.height, signals)
                            with read_frame(f.path) as rgb:
                                check(same(texture(rgb), signals["texture"]), "Incorrect texture for source image")
                    else:
                        check(same(stable, evidence[key]), "Changed predictions, selection or joins on repeat")
                if not rep:
                    for method, actual in chosen.items():
                        expected = routes30.choose(method, f.width, f.height, f.image_id, signals)
                        check(same(expected, actual), f"Selected windows differ for {method}")
                    check_preview(f, signals, detections)
        check(not stream.read(1), "Extra records")
    check(same(summary["peak_allocated"], peaks) and same(summary["peak_reserved"], reserved),
          "Changed memory summary")
    check(same(summary["inputs"], dict(inputs)), "Changed input count summary")
    check_gates(summary, times, peaks)
    return elapsed


def verify(kit, results, data, kit_sha256=None):
    """Use a trusted local Pilot 30 kit and the original Pilot 09 validation data."""
    from benchmarks import pilot30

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
            report = pilot30.audit(dataset, path)
            check(same(stored, decode(json.dumps(report, allow_nan=False))), f"Changed {key} summary")
            domains[key] = report
        check(elapsed <= duration, "Recorded requests exceed the run duration")
    return dict(verified=True, kit_sha256=sha, gpu=info["gpu"], versions=info["versions"], domains=domains,
                all_cuda_gates=all(v["cuda_gate"] for v in domains.values()),
                all_deployment_gates=all(v["deployment_gate"] for v in domains.values()))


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
        parser.exit(1, f"Pilot 30 verification failed: {exc}\n")


if __name__ == "__main__":
    main()
