"""Paired image bootstrap for two Field COCO-80 val2017 evaluations.

Needs pycocotools and a C11 compiler on macOS or Linux. Both input directories
must contain report.json and predictions.jsonl. Differences are candidate minus
base. Percentile intervals reflect image sampling with both checkpoints fixed.
"""

import argparse
import csv
import ctypes
import hashlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

VAL_SHA = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
KEYS = ("AP", "AP50", "AP75", "AP_S", "AP_M", "AP_L")
SOURCE = Path(__file__).with_suffix(".c")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compile_accumulator():
    """The loaded library stays mapped after removing the private build folder."""
    if sys.platform not in ("darwin", "linux"):
        raise RuntimeError("The COCO bootstrap needs Linux or macOS")
    link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "accumulator.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                link,
                str(SOURCE.resolve()),
                "-o",
                str(path),
            ],
            cwd=work,
            env={**os.environ, "TMPDIR": work},
            check=True,
        )
        fn = ctypes.CDLL(str(path)).vv_precision
    types = (np.int32, np.int32, np.int32, np.float64, np.int8, np.float64, np.float64)
    fn.argtypes = (
        [ctypes.c_int] * 3
        + [ctypes.c_size_t * 7]
        + [np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS,ALIGNED") for t in types]
    )
    fn.restype = ctypes.c_int
    return fn


def sample_counts(n, draws, seed):
    """Row zero is the observed set. All resamples are shared by both runs."""
    require(
        1 <= n <= 5000 and 2 <= draws <= 10000 and seed >= 0,
        "Expected 2..10000 draws and a nonnegative seed",
    )
    rng = np.random.Generator(np.random.PCG64(seed))
    weights = np.ones((draws + 1, n), np.int32)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(0, n, size=n, dtype=np.int64), minlength=n)
    return weights


def precision(fn, entries, weights, recalls):
    """Aggregate one category and one area across images in COCOeval ID order."""
    draws, n = weights.shape
    require(len(entries) == n and recalls.shape == (101,), "Unexpected COCO dimensions")
    ids = np.array([i for i, e in enumerate(entries) if e is not None], np.int32)
    items = [entries[i] for i in ids]
    gt = np.zeros(n, np.int32)
    gt[ids] = [np.count_nonzero(e["gtIgnore"] == 0) for e in items]
    q = np.full((draws, 10, 101), -1.0)
    if not gt.any():
        return q, 0
    images = np.repeat(ids, [len(e["dtScores"]) for e in items])
    scores = np.concatenate([e["dtScores"] for e in items]).astype(
        np.float64, copy=False
    )
    matches = np.concatenate([e["dtMatches"] for e in items], axis=1)
    ignored = np.concatenate([e["dtIgnore"] for e in items], axis=1)
    require(
        matches.shape == ignored.shape == (10, len(images))
        and scores.shape == images.shape,
        "Unexpected per-image match table",
    )
    status = np.where(ignored, 0, np.where(matches, 1, -1)).astype(np.int8)
    keep = np.flatnonzero(np.any(status != 0, axis=0))
    order = keep[np.argsort(-scores[keep], kind="mergesort")]
    arrays = (
        weights,
        gt,
        images[order],
        scores[order],
        np.ascontiguousarray(status[:, order]),
        recalls,
        q,
    )
    sizes = (ctypes.c_size_t * 7)(*(a.size for a in arrays))
    err = fn(n, len(order), draws, sizes, *arrays)
    require(err == 0, f"Invalid native accumulation (code {err})")
    return q, int(gt.sum())


def reference(ev, multiplicity):
    """Physically duplicate the first draw's per-image records in COCOeval."""
    ev.accumulate()
    actual = ev.eval["precision"][:, :, :, :, -1]
    entries = ev.evalImgs
    n = len(multiplicity)
    order = np.repeat(np.arange(n), multiplicity).tolist()
    try:
        ev.evalImgs = [
            entries[start + i] for start in range(0, len(entries), n) for i in order
        ]
        ev.accumulate()
        return np.stack((actual, ev.eval["precision"][:, :, :, :, -1]))
    finally:
        ev.evalImgs = entries


def predictions(path, gt, expected):
    rows = []
    digest = hashlib.sha256()

    def number(x):
        return type(x) in (float, int) and math.isfinite(x)

    with path.open("rb") as stream:
        for i in sorted(gt.imgs):
            line = stream.readline(65536)
            require(line.endswith(b"\n"), f"Missing or incomplete frame {i}")
            digest.update(line)
            frame = json.loads(line)
            require(
                type(frame["id"]) is int
                and frame["id"] == i
                and isinstance(frame["rows"], list)
                and len(frame["rows"]) <= 100,
                f"Wrong frame ID or detection count at {i}",
            )
            last = 1.0
            img = gt.imgs[i]
            for d in frame["rows"]:
                score = d["score"]
                require(
                    set(d) == {"image_id", "category_id", "score", "bbox"}
                    and type(d["image_id"]) is int
                    and d["image_id"] == i
                    and type(d["category_id"]) is int
                    and d["category_id"] in gt.cats
                    and number(score)
                    and 0 < score <= last,
                    f"Invalid class or rank at {i}",
                )
                last = score
                x, y, w, h = d["bbox"]
                require(
                    all(map(number, (x, y, w, h)))
                    and x >= 0
                    and y >= 0
                    and w > 0
                    and h > 0
                    and x + w <= img["width"] + 1e-4
                    and y + h <= img["height"] + 1e-4,
                    f"Invalid coordinates at {i}",
                )
                rows.append(d)
        require(
            rows and not stream.read(1), "Unexpected frame count or empty predictions"
        )
    require(digest.hexdigest() == expected, f"Prediction SHA-256 mismatch for {path}")
    return rows


def read_report(folder):
    """Accept original Field output or a verified COCO Lab prediction transfer."""
    report = json.loads((folder / "report.json").read_bytes())
    source = "checkpoint_sha256" if "checkpoint_sha256" in report else "packed_sha256"
    require(
        report["labels_sha256"] == VAL_SHA
        and report["frames"] == 5000
        and report["maxDets"] == 100
        and report["category"] == "COCO-80"
        and re.fullmatch("[0-9a-f]{64}", report.get(source, ""))
        and re.fullmatch("[0-9a-f]{64}", report["predictions_sha256"])
        and all(0 <= report["metrics"][key] <= 100 for key in KEYS),
        f"Wrong COCO-80 protocol in {folder}",
    )
    info = {k: report[k] for k in (source, "predictions_sha256")}
    if "recipe" in report:
        info["recipe"] = report["recipe"]
    return report["metrics"], info


def evaluate(fn, labels, folder, weights):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    metrics, meta = read_report(folder)
    gt = COCO(str(labels))
    rows = predictions(folder / "predictions.jsonl", gt, meta["predictions_sha256"])
    ev = COCOeval(gt, gt.loadRes(rows), "bbox")
    ev.params.maxDets = [100]
    ev.evaluate()
    require(
        ev.params.imgIds == sorted(gt.imgs)
        and ev.params.areaRngLbl == ["all", "small", "medium", "large"]
        and np.allclose(ev.params.iouThrs, np.linspace(0.5, 0.95, 10)),
        "Unsupported COCOeval layout",
    )
    ref = reference(ev, weights[1])
    require(ref.shape == (2, 10, 101, 80, 4), "Unexpected precision dimensions")
    result = np.full((len(weights), 80, len(KEYS)), np.nan)
    counts = np.zeros((80, 4), int)
    for c in range(80):
        for area, key in enumerate(("AP", "AP_S", "AP_M", "AP_L")):
            start = (4 * c + area) * 5000
            q, counts[c, area] = precision(
                fn, ev.evalImgs[start : start + 5000], weights, ev.params.recThrs
            )
            require(
                np.array_equal(q[:2], ref[:, :, :, c, area]),
                f"Disagreement with pycocotools at category {ev.params.catIds[c]} for {key}",
            )
            ok = q[:, 0, 0] >= 0
            result[ok, c, KEYS.index(key)] = q[ok].mean((1, 2)) * 100
            if area == 0:
                result[ok, c, 1] = q[ok, 0].mean(1) * 100
                result[ok, c, 2] = q[ok, 5].mean(1) * 100
    for key, point in zip(KEYS, np.nanmean(result[0], axis=0), strict=True):
        require(
            abs(point - metrics[key]) < 1e-9,
            f"Reported {key} mismatch in {folder}",
        )
    categories = [
        (k, gt.cats[k]["name"], *counts[j]) for j, k in enumerate(ev.params.catIds)
    ]
    return result, categories, meta


def intervals(base, candidate):
    require(
        np.array_equal(np.isnan(base), np.isnan(candidate)),
        "Inconsistent category availability",
    )
    a, b = (np.nanmean(d, axis=1) for d in (base, candidate))
    require(
        np.isfinite(a).all() and np.isfinite(b).all(), "No category in one of the draws"
    )
    for j, key in enumerate(KEYS):
        delta = candidate[0, :, j] - base[0, :, j]
        draws = b[1:, j] - a[1:, j]
        lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
        yield (
            key,
            a[0, j],
            b[0, j],
            b[0, j] - a[0, j],
            lo,
            hi,
            draws.mean(),
            draws.std(ddof=1),
            (draws > 0).sum(),
            np.isnan(base[1:, :, j]).any(1).sum(),
            (delta > 1e-10).sum(),
            (delta < -1e-10).sum(),
            (np.abs(delta) <= 1e-10).sum(),
            np.nanmedian(delta),
        )


def write_csv(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def run(args):
    out = args.output
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Expected a new directory: {out}")
    labels = args.root / "annotations/instances_val2017.json"
    require(sha(labels) == VAL_SHA, "Expected original COCO val2017 annotations")
    weights = sample_counts(5000, args.draws, args.seed)
    fn = compile_accumulator()
    base, categories, binfo = evaluate(fn, labels, args.base, weights)
    candidate, matched, cinfo = evaluate(fn, labels, args.candidate, weights)
    require(categories == matched, "Ground truth changed")
    summary = list(intervals(base, candidate))
    info = {
        "base": binfo,
        "candidate": cinfo,
        "labels_sha256": VAL_SHA,
        "seed": args.seed,
        "draws": args.draws,
        "generator": "PCG64",
        "frames": 5000,
        "weights_sha256": hashlib.sha256(
            weights.astype("<i4", copy=False).tobytes()
        ).hexdigest(),
        "pycocotools": importlib.metadata.version("pycocotools"),
        "numpy": np.__version__,
        "precision_checks": ["original", "first_resample"],
        "sources": {p.name: sha(p) for p in (SOURCE, Path(__file__))},
    }
    out.mkdir(parents=True)
    write_csv(
        out / "intervals.csv",
        [
            "metric",
            "base",
            "candidate",
            "difference",
            "ci95_low",
            "ci95_high",
            "bootstrap_mean",
            "bootstrap_sd",
            "positive_draws",
            "draws_with_omitted_categories",
            "winning_classes",
            "losing_classes",
            "tied_classes",
            "median_class_delta",
        ],
        summary,
    )
    write_csv(
        out / "classes.csv",
        [
            "category_id",
            "class",
            "gt",
            "gt_S",
            "gt_M",
            "gt_L",
            *[f"{a}_{k}" for k in KEYS for a in ("base", "candidate", "delta")],
        ],
        (
            [
                *row,
                *[
                    x
                    for i in range(len(KEYS))
                    for x in (
                        base[0, c, i],
                        candidate[0, c, i],
                        candidate[0, c, i] - base[0, c, i],
                    )
                ],
            ]
            for c, row in enumerate(categories)
        ),
    )
    (out / "report.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    for k, _, _, delta, lo, hi, *_ in summary:
        print(f"{k} {delta:+.4f} [{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "candidate", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000, help="2 to 10000 resamples")
    parser.add_argument("--seed", type=int, default=20261215)
    try:
        run(parser.parse_args())
    except (
        ImportError,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        OverflowError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.error(str(exc))
