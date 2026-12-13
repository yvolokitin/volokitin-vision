"""Reproduce the preliminary support experiment on the original validation scenes only."""
import argparse
from pathlib import Path

import numpy as np

from .capture03 import assemble, plans, read_npz
from .manifest03 import read
from .metrics03 import THRESHOLDS, calibrate, metrics, peaks, stages, sweep, xyxy
from .study03 import write_csv


def study(inputs, run, sample="initial"):
    frames = {f["id"]: f for f in read(inputs / "manifest.json")["frames"]}
    split = read(inputs / "split/split.json")
    ids = set(split["validation"])
    if sample == "initial":
        changes = split["changes_since_619"]["validation"]
        ids = (ids - set(changes["added"])) | set(changes["removed"])
    if ids & set(split["evaluation"]) or not ids:
        raise ValueError("Invalid exploratory validation IDs")
    rows = []
    for mode in ("dynamic", "compact"):
        batch = []
        for i in sorted(ids):
            source = frames[i]
            name = f"{i:05}.npz"
            w, h = source["width"], source["height"]
            heat = read_npz(run / "heat" / name)
            side, origins = plans((w, h), heat)[mode]
            raw = assemble(read_npz(run / "candidates" / name), side, origins)
            clean = stages(raw, origins, side, w, h)[1]
            batch.append((clean, xyxy(source["boxes"]), peaks(clean, heat["v2"], w, h)))
        for ratio in (.6, .5, .4, .3):
            for gate in (.025, .05, .075, .1, .15):
                counts = sum(sweep(p, gt, response >= gate, ratio=ratio) for p, gt, response in batch)
                point = calibrate(counts, .73)
                rows.append(dict(sample=sample, frames=len(batch), mode=mode, ratio=ratio,
                                 min_heat=gate, threshold=THRESHOLDS[point], **metrics(counts[point])))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.run / "validation_gates.csv", study(args.inputs, args.run))
