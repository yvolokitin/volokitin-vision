"""One locked replay of a Rank 32 head against all 12 Lab 31 sources."""

from __future__ import annotations

import argparse
import csv
import json
import time
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from volokitin_vision.detectors import Detection

from . import detail09, evidence31
from . import rank32 as rank
from .rank32_adapter import Detector
from .rank32_cache import ARCHIVE, NAMES, digest
from .rank32_patches import fast_cv2, patches


def _rows(job, variant, stats):
    for domain, m in stats.items():
        fixed, budget = m["fixed"], m["matched"]
        yield {
            "job": job,
            "variant": variant,
            "dataset": domain,
            "frames": fixed["frames"],
            "gt": fixed["gt"],
            "ap": 100 * m["ap"],
            "ap_small": 100 * m["ap_small"],
            "ap50": 100 * m["ap50"],
            "support": m["after_cap"]["supported"],
            "tiny_support": m["after_cap"]["tiny_supported"],
            "tp": fixed["tp"],
            "fp": fixed["fp"],
            "tiny_tp": fixed["tiny_tp"],
            "precision_pct": fixed["precision"] * 100
            if fixed["precision"] is not None
            else None,
            "recall_pct": fixed["recall"] * 100,
            "budget_score_exclusive": budget["score_exclusive"],
            "budget_tp": budget["tp"],
            "budget_fp": budget["fp"],
            "budget_tiny_tp": budget["tiny_tp"],
        }


def evaluate(archive, data, checkpoint, output, threads=3):
    """Reuse the actual station predictions and score the same on-wire precision."""
    if (cv2 := fast_cv2()) is not None:
        cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    start = time.perf_counter()
    if digest(archive) != ARCHIVE:
        raise ValueError("Wrong source for Rank 32 evaluation")
    output.mkdir(parents=True, exist_ok=False)
    adapter = Detector(checkpoint)
    blend = adapter.meta["blend"]
    if adapter.meta["job"] != rank.PRIMARY:
        raise ValueError("Expected the fixed Rank 32 primary model")
    datasets = evidence31.cohorts(data)
    proposals, results = {}, {}
    variants = [(job, "full") for job in NAMES] + [
        (rank.PRIMARY, "rank"),
        (rank.PRIMARY, "geometry"),
    ]
    predicted = {key: {d: {} for d in datasets} for key in variants}
    with ZipFile(archive) as z:
        for name in NAMES:
            source = z.read(name + "/boxes.bin")
            proposals[name] = evidence31.unpack(datasets, source)
            results[name] = {"base": json.loads(z.read(name + "/job.json"))["metrics"]}
    # No training, threshold tuning or mode selection may observe these images.
    for domain, ds in datasets.items():
        for i, frame in enumerate(ds.valid):
            pixels = detail09._pixels(frame)
            region = (0, 0, frame.width, frame.height)
            for name in NAMES:
                rows = proposals[name][domain][frame.image_id]
                p = np.asarray(
                    [[*d.xyxy, d.score] for d in rows], dtype=np.float64
                ).reshape(-1, 5)
                z = rank.infer(
                    adapter.refiner,
                    p,
                    patches(pixels, p, local=adapter.refiner.mode == "local"),
                )
                modes = (
                    ["full", "rank", "geometry"] if name == rank.PRIMARY else ["full"]
                )
                for mode in modes:
                    settings = dict(blend)
                    if mode == "rank":
                        settings["gain"] = 0.0
                    refined = rank.adjust(p, z, pixels.shape, **settings)
                    if mode == "geometry":
                        boxes = p.copy()
                        boxes[:, :4] += (
                            blend["gain"]
                            * z[:, 2:]
                            * np.tile(p[:, 2:4] - p[:, :2], (1, 2))
                        )
                        boxes[:, :4] = boxes[:, :4].clip(
                            0, np.tile((frame.width, frame.height), 2)
                        )
                        refined = boxes
                    result = [
                        Detection(
                            1,
                            "person",
                            float(row[4]),
                            tuple(map(float, row[:4])),
                            0,
                            region,
                        )
                        for row in refined
                    ]
                    predicted[name, mode][domain][frame.image_id] = result
            if (i + 1) % 8 == 0 or i + 1 == len(ds.valid):
                print(domain, i + 1, round(time.perf_counter() - start, 3), flush=True)
    del proposals
    hashes = {}
    for job, mode in variants:
        raw = evidence31.pack(datasets, predicted.pop((job, mode)))
        path = output / (job + "-" + mode + ".bin")
        path.write_bytes(raw)
        hashes[path.name] = sha256(raw).hexdigest()
        results[job][mode] = evidence31.summarize(datasets, raw)
        print(job, mode, round(time.perf_counter() - start, 3), flush=True)
    record = {
        "archive": ARCHIVE,
        "checkpoint": digest(checkpoint),
        "blend": blend,
        "predictions": hashes,
        "jobs": results,
    }
    (output / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    rows = [
        r
        for job, jobs in results.items()
        for mode, stats in jobs.items()
        for r in _rows(job, mode, stats)
    ]
    with (output / "transfer.csv").open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "data", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    evaluate(**vars(parser.parse_args()))
