"""Model-independent COCO scoring for VV Field decoder experiments.

Feed one (image_id, ndarray[N,6]) pair per image in ascending ID order, even
when N=0. Columns are x1, y1, x2, y2 in the original image, zero-based COCO
class index, confidence. No clipping, sorting, score cutoff or truncation here.

Use bootstrap on dev/reserve for exploratory fixed-checkpoint AP differences.
The parent saw train2017. For val2017 use benchmarks.field32_bootstrap.
"""

import hashlib
import io
import json
import re
from collections.abc import Iterable
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.night09 import encode
from volokitin_vision.export.files import stage_outputs

from . import field32_bootstrap as paired
from . import field_dev
from .field32_bootstrap import require, sha


def _dataset(root, split):
    if split != "val2017":
        ds = field_dev.prepare(root, split)
        return ds, field_dev.describe(ds)

    from pycocotools.coco import COCO

    labels = Path(root) / "annotations/instances_val2017.json"
    require(sha(labels) == paired.VAL_SHA, "Expected original COCO val2017")
    with redirect_stdout(io.StringIO()):
        gt = COCO(str(labels))
    ids = tuple(sorted(gt.imgs))
    require(
        len(ids) == 5000
        and sorted((k, c["name"]) for k, c in gt.cats.items()) == field_dev.VOCAB
        and sha(labels) == paired.VAL_SHA,
        "Unexpected COCO val2017 contents",
    )
    return field_dev.Dataset(split, ids, gt), {
        "dataset": "COCO val2017",
        "split": split,
        "frames": len(ids),
        "labels_sha256": paired.VAL_SHA,
        "selection_sha256": hashlib.sha256(encode(ids)).hexdigest(),
        "category": "COCO-80",
        "evaluated_classes": 80,
        "missing_categories": [],
        "noncrowd": sum(not a["iscrowd"] for a in gt.anns.values()),
    }


def _metadata(info):
    require(
        isinstance(info, dict)
        and all(isinstance(k, str) for k in info)
        and isinstance(info.get("checkpoint_sha256"), str)
        and re.fullmatch("[0-9a-f]{64}", info["checkpoint_sha256"]),
        "Expected checkpoint_sha256 in metadata",
    )
    if "parameters" in info:
        require(
            type(info["parameters"]) is int and info["parameters"] > 0,
            "Expected positive integer parameter count",
        )
    return json.loads(json.dumps(info, allow_nan=False))


def _stream(ds, predictions, path):
    rows = []
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for expected, (key, boxes) in zip(ds.ids, predictions, strict=True):
            require(type(key) is int and key == expected, f"Expected image {expected}")
            require(
                isinstance(boxes, np.ndarray)
                and not np.ma.isMaskedArray(boxes)
                and boxes.dtype.kind in "iuf"
                and boxes.ndim == 2
                and boxes.shape[1] == 6
                and len(boxes) <= 100
                and np.isfinite(boxes).all(),
                f"Expected finite numeric array [N,6], N <= 100 at image {key}",
            )
            frame = ds.gt.imgs[key]
            size = SimpleNamespace(width=frame["width"], height=frame["height"])
            entries = field_dev._rows(key, size, np.asarray(boxes))
            print(json.dumps({"id": key, "rows": entries}, allow_nan=False), file=f)
            rows.extend(entries)
    return rows


def evaluate(
    root: Path,
    split: str,
    predictions: Iterable[tuple[int, np.ndarray]],
    output: Path,
    metadata: dict,
) -> dict:
    """Write a new run directory. The caller supplies checkpoint provenance."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Expected a new directory: {output}")
    info = _metadata(metadata)
    ds, report = _dataset(root, split)
    reserved = {
        "maxDets",
        "predictions_sha256",
        "metrics",
        "by_category",
        *paired.KEYS,
        "AR1",
        "AR10",
        "AR100",
        "AR_S",
        "AR_M",
        "AR_L",
    }
    require(
        not info.keys() & (report.keys() | reserved),
        "Metadata cannot override protocol or metrics",
    )
    output.mkdir(parents=True)
    with stage_outputs(
        stream=output / "predictions.jsonl", report=output / "report.json"
    ) as staged:
        rows = _stream(ds, predictions, staged["stream"])
        # field32_bootstrap rejects entirely empty val2017 transfers.
        require(rows or split != "val2017", "No detections across all val2017 images")
        metrics, cats = field_dev._score(ds.gt, rows)
        require(
            len(cats) == 80
            and [c["name"] for c in cats if c["ap"] is None]
            == report["missing_categories"],
            "Unexpected category coverage",
        )
        report.update(
            **info,
            predictions_sha256=sha(staged["stream"]),
            maxDets=100,
            metrics=metrics,
            by_category=cats,
        )
        staged["report"].write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    return report


def _scores(ds, protocol, folder, weights, fn):
    """Recompute AP and verify the first draw with unmodified COCO accumulation."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    info = _metadata(json.loads((folder / "report.json").read_bytes()))
    require(
        all(info.get(k) == v for k, v in protocol.items())
        and info.get("maxDets") == 100
        and isinstance(info.get("metrics"), dict)
        and isinstance(info.get("predictions_sha256"), str)
        and re.fullmatch("[0-9a-f]{64}", info["predictions_sha256"]),
        f"Unexpected protocol in {folder}",
    )
    path = folder / "predictions.jsonl"
    digest = info["predictions_sha256"]
    empty = b"".join(
        (json.dumps({"id": k, "rows": []}) + "\n").encode() for k in ds.ids
    )
    if digest == hashlib.sha256(empty).hexdigest():
        require(sha(path) == digest, "Empty prediction stream changed")
        dt = COCO()
        dt.dataset = {**ds.gt.dataset, "annotations": []}
        dt.createIndex()
    else:
        dt = ds.gt.loadRes(paired.predictions(path, ds.gt, digest))
    ev = COCOeval(ds.gt, dt, "bbox")
    ev.params.maxDets = [100]
    ev.params.areaRng = [ev.params.areaRng[0]]
    ev.params.areaRngLbl = ["all"]
    ev.evaluate()
    ref = paired.reference(ev, weights[1])
    require(
        tuple(ev.params.imgIds) == ds.ids and ref.shape == (2, 10, 101, 80, 1),
        "Unexpected COCOeval layout",
    )
    n = len(ds.ids)
    values = np.full((len(weights), 80), np.nan)
    for c, cid in enumerate(ev.params.catIds):
        entries = ev.evalImgs[c * n : (c + 1) * n]
        q, _ = paired.precision(fn, entries, weights, ev.params.recThrs)
        require(
            np.array_equal(q[:2], ref[:, :, :, c, 0]),
            f"Disagreement with pycocotools for category {cid}",
        )
        ok = q[:, 0, 0] >= 0
        values[ok, c] = q[ok].mean((1, 2)) * 100
    ap = info["metrics"].get("AP")
    require(
        type(ap) in (float, int)
        and 0 <= ap <= 100
        and np.isfinite(values[0]).sum() == protocol["evaluated_classes"]
        and abs(np.nanmean(values[0]) - ap) < 1e-9,
        f"Reported AP mismatch in {folder}",
    )
    return values, {k: info[k] for k in ("checkpoint_sha256", "predictions_sha256")}


def bootstrap(root, split, base, candidate, *, draws=1000, seed=20261215):
    """Paired image resampling. Omit classes without non-crowd GT in each draw."""
    require(split in field_dev.SPLITS, "Use dev or reserve for this bootstrap")
    require(type(draws) is int and type(seed) is int, "Expected integer draws and seed")
    ds, protocol = _dataset(root, split)
    weights = paired.sample_counts(len(ds.ids), draws, seed)
    fn = paired.compile_accumulator()
    with redirect_stdout(io.StringIO()):
        a, base_meta = _scores(ds, protocol, Path(base), weights, fn)
        b, candidate_meta = _scores(ds, protocol, Path(candidate), weights, fn)
    counts = np.isfinite(a).sum(axis=1)
    require(
        counts.min() > 0 and np.array_equal(np.isnan(a), np.isnan(b)),
        "Missing or inconsistent categories in resamples",
    )
    ap, bp = np.nanmean(a, axis=1), np.nanmean(b, axis=1)
    delta = bp - ap
    return {
        **protocol,
        "metric": "AP",
        "base": float(ap[0]),
        "candidate": float(bp[0]),
        "delta": float(delta[0]),
        "interval95": np.quantile(delta[1:], [0.025, 0.975], method="linear").tolist(),
        "draws": draws,
        "seed": seed,
        "generator": "PCG64",
        "draws_missing_classes": int((counts[1:] < counts[0]).sum()),
        "weights_sha256": hashlib.sha256(
            weights.astype("<i4", copy=False).tobytes()
        ).hexdigest(),
        "base_source": base_meta,
        "candidate_source": candidate_meta,
    }
