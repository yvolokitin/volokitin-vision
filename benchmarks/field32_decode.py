"""Select a Field decoder on training groups withheld from optimization."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.detectors.field.decode import prepare, refine
from volokitin_vision.detectors.field.net import digest

from . import vismetric17
from .field32_eval import select


def variants():
    # 4*4*8. Every setting has distinct ranking, suppression or voting.
    votes = [
        (0.0, 0.0),
        (0.45, 1.0),
        (0.55, 1.0),
        (0.65, 1.0),
        (0.75, 1.0),
        (0.45, 3.0),
        (0.55, 3.0),
        (0.65, 3.0),
    ]
    for q, iou, (threshold, power) in itertools.product(
        (0.0, 0.5, 1.0, 2.0), (0.38, 0.45, 0.52, 0.59), votes
    ):
        yield {"quality": q, "iou": iou, "vote": threshold, "power": power}


def rows(dets):
    return [
        [x, y, r - x, b - y, score, int(cls) + 1, -1, -1]
        for x, y, r, b, cls, score in dets.tolist()
    ]


def search(root, folder, output):
    settings = list(variants())
    report = json.loads((folder / "report.json").read_text())
    if report["options"]["split"] != "balanced":
        raise ValueError("Search uses only the balanced subset of internal frames")
    frames = select(root, "balanced", None)
    truth = {f.name: f.rows for f in frames}
    sizes = {
        r["name"]: tuple(r["size"])
        for r in map(json.loads, (folder / "predictions.jsonl").open())
    }
    if truth.keys() != sizes.keys():
        raise ValueError("Missing or unexpected IDs")
    fingerprints = {name: digest(folder / (name + ".npy")) for name in truth}
    if "raw_sha256" in report and fingerprints != report["raw_sha256"]:
        raise ValueError("Changed proposals")
    cache = {
        name: np.load(folder / (name + ".npy"), allow_pickle=False) for name in truth
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_text(
        json.dumps(
            {
                "checkpoint": report["checkpoint_sha256"],
                "frames": sorted(truth),
                "raw_sha256": fingerprints,
                "variants": settings,
                "selection": "maximum training holdout AP, ties by earlier index",
            },
            indent=2,
        )
    )
    results = []
    previous = None
    with (output / "metrics.csv").open("x") as out:
        for i, params in enumerate(settings):
            key = params["quality"], params["iou"]
            if key != previous:
                prepared = {name: prepare(raw, *key) for name, raw in cache.items()}
                previous = key
            pred = {
                name: rows(refine(d, r, key[0], params["vote"], params["power"]))
                for name, (d, r) in prepared.items()
            }
            scores = vismetric17.score(truth, pred, image_sizes=sizes)
            entry = dict(
                index=i,
                **params,
                **{k: v for k, v in scores.items() if k != "per_class"},
                pedestrian=scores["per_class"]["1"]["ap"],
            )
            results.append(entry)
            if not i:
                writer = csv.DictWriter(
                    out, fieldnames=entry.keys(), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(entry)
            out.flush()
            if (i + 1) % 8 == 0:
                print(i + 1, round(max(v["ap"] for v in results), 4), flush=True)
    winner = max(results, key=lambda r: r["ap"])
    (output / "selected.json").write_text(json.dumps(winner, indent=2))
    print(winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(1)
    search(**vars(parser.parse_args()))
