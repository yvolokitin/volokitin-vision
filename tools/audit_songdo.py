"""Read-only replay of the published Songdo overlap, latency and car counts."""
import argparse
import csv
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from vv.compare import assignments
from .stage04 import PROOF, sources, verified


def previous_views(split):
    components = split["components"]
    counts = {}
    for name, previous in split["previous"].items():
        roots = {components[str(j)] for j in previous}
        counts[name] = sum(components[str(i)] in roots for i in split["evaluation"])
    return counts


def percentile(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def paired_frames(n, seed):
    # Descriptive only. Video frames within a scene are correlated.
    return np.random.default_rng(seed).integers(n, size=(20_000, n))


def comparison(base, candidate, seed=7):
    idx = paired_frames(len(base), seed)
    return dict(base_ms=float(base.mean()), candidate_ms=float(candidate.mean()),
                speedup=float(base.mean() / candidate.mean()), frames_2x=int(sum(base >= 2*candidate)),
                speedup_ci=percentile(base[idx].mean(axis=1) / candidate[idx].mean(axis=1)))


def mac(data, ids):
    base = data / "pilot04/20261212T234025Z-m4"
    cross = data / "pilot04b/20261213T095639Z-m4/cross"

    def record(folder, i, name, batch, repeat):
        return json.loads((folder / f"{i:05}-{name}-b{batch}-r{repeat}.json").read_bytes())

    def tp(name):
        return np.array([record(base / "records/evaluation", i, name, 1, 1)["tp"] for i in ids])

    def times(name, batch):
        return np.array([[record(cross / "records", i, name, batch, r)["ms"]
                          for r in (1, 2, 3)] for i in ids]).mean(axis=1)

    diff = tp("pilot04") - tp("pilot02")
    draws = diff[paired_frames(len(ids), 3)].sum(axis=1)
    return dict(delta_tp=int(diff.sum()), delta_tp_ci=percentile(draws),
                fraction_nonpositive=float((draws <= 0).mean()),
                cross=comparison(times("grid", 15), times("six_support_edge_thread", 8)))


def archive(data, version):
    name = f"VV-RTX{version}-results.zip"
    return ZipFile(verified(data / name, PROOF["archives"][name]))


def by_frame(records, frames, name):
    """Match the first repeat against fixed annotations and check all three fingerprints."""
    counts = np.zeros(3, dtype=int)
    ms = []
    for i, frame in sorted(frames.items()):
        runs = [records[name, i, r] for r in (1, 2, 3)]
        row = runs[0]
        if len({r["sha256"] for r in runs}) != 1:
            raise ValueError(f"{name}/{i}: unstable predictions")
        boxes = json.loads(row["detections"])
        signature = [int(row["tile"]), json.loads(row["origins"]), json.loads(row["batches"]), boxes]
        raw = json.dumps(signature, separators=(",", ":")).encode()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError(f"{name}/{i}: invalid prediction digest")
        pred = np.array(boxes, dtype=float).reshape(-1, 6)
        indices = assignments(pred[:, :5], frame["boxes"])
        tp = int(sum(indices >= 0))
        values = (tp, len(pred) - tp, len(frame["boxes"]) - tp)
        if (not np.array_equal(indices, pred[:, 5]) or
                values != tuple(int(row[key]) for key in ("tp", "fp", "fn"))):
            raise ValueError(f"{name}/{i}: invalid match or count")
        counts += values
        ms.append([float(r["ms"]) for r in runs])
    return np.array(ms).mean(axis=1), counts.tolist()


def rtx(data, frames, version, series, grid, candidate):
    with archive(data, version) as z:
        cfg = json.loads(z.read("config.json"))
        if cfg["code_sha256"] != PROOF["sources"][version]["code_sha256"]:
            raise ValueError("Unexpected RTX result code manifest")
        for name, path in sources(version):
            if name.endswith(".py") and path.read_bytes() != z.read("src/" + name):
                raise ValueError(f"Different source {name}")
        records = {}
        with z.open(series + ".csv") as stream:
            for row in csv.DictReader(TextIOWrapper(stream, encoding="utf-8")):
                key = row["method"], int(row["id"]), int(row["repeat"])
                if key in records or row["series"] != series:
                    raise ValueError("Duplicate or unexpected record")
                records[key] = row
        if len(records) != 3 * len(frames) * len(cfg["series"][series]):
            raise ValueError("Unexpected frame count")
        g, ng = by_frame(records, frames, grid)
        c, nc = by_frame(records, frames, candidate)
        return dict(baseline=grid, candidate=candidate, baseline_tp_fp_fn=ng,
                    candidate_tp_fp_fn=nc, **comparison(g, c, seed=20261213))


def audit(data, include_mac):
    def load(name):
        path = verified(data / name, PROOF["inputs"][name])
        return json.loads(path.read_bytes())

    split = load("pilot03/split/split.json")
    frames = {f["id"]: f for f in load("pilot03/manifest.json")["frames"]
              if f["split"] == "evaluation"}
    result = dict(previous_location_counts=previous_views(split))
    with archive(data, "03") as z, z.open("compare.csv") as f:
        rows = csv.DictReader(TextIOWrapper(f, encoding="utf-8"))
        result["rtx03"] = {r["series"] + "/" + r["method"]: float(r["rtx_speedup_vs_grid"])
                           for r in rows}
    result["rtx04b"] = rtx(data, frames, "04b", "cross", "grid", "six_support_edge_thread")
    result["rtx04c"] = rtx(data, frames, "04c", "evaluation", "area_grid", "linear_small")
    if include_mac:
        result["mac"] = mac(data, sorted(frames))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mac", action="store_true", help="Also read the archived M4 raw measurements")
    args = parser.parse_args()
    print(json.dumps(audit(args.data, args.mac), indent=2, allow_nan=False))
