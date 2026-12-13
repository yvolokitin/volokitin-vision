"""Replay the published P02 operating points from uncensored predictions."""
import argparse
from pathlib import Path

import numpy as np

from .capture03 import read_npz, plans, assemble
from .manifest03 import read, save
from .metrics03 import stages, peaks, accept
from .windows03 import support_rule


def check(baseline, run):
    comparison = {}
    for trial in read(baseline / "baseline.json")["datasets"]:
        report = read(baseline / "comparisons" / trial / "report.json")
        stats = {k: dict(identical=0, within_tolerance=0, frames=0, same_origins=0) for k in ("grid","dynamic")}
        frames = read(baseline / "prepared" / report["dataset"] / "manifest.json")["sources"]
        sizes = {row["id"]: (row["width"], row["height"]) for row in frames}
        for frame in report["frames"]:
            name = f"{frame['id']:05}.npz"
            w, h = sizes[frame["id"]]
            maps = read_npz(run / "heat" / name)
            raw = read_npz(run / "candidates" / name)
            proposals = plans((w, h), maps)
            for key, counts in stats.items():
                ref = frame[key]
                side, windows = proposals[key]
                clean = stages(assemble(raw, side, windows), windows, side, w, h)[1]
                ratio, gate = support_rule(key)
                mask = peaks(clean, maps["v2"], w, h) >= gate if gate else None
                pred = clean[accept(clean[:, 4], mask, np.array([report["threshold"]]), ratio)[:, 0]]
                target = np.asarray(ref["xyxy_score"]).reshape(-1,5)
                counts["frames"] += 1
                counts["same_origins"] += int(side == ref["tile"] and [list(o) for o in windows] == ref["origins"])
                counts["identical"] += int(np.array_equal(pred, target))
                counts["within_tolerance"] += int(pred.shape == target.shape and
                                                   np.allclose(pred, target, atol=1e-4, rtol=0))
        comparison[trial] = stats
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.baseline, args.run)
    save(args.run / "replay02.json", result)
    print(result)
