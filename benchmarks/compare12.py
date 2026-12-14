"""Verify the frozen Pilot 12 measurements and apply the paired development rules."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import full12, geometry10, phase12 as p, sources12

# Independent reconstruction from the source frames, before integer cropping.
PIXELS = "261454c7d5006795743faaeeebf9a65051f688f1b9acace39f7373bf5ddd62ff"


def overlap(a, b):
    """Broadcast IoU of (cx, cy, width, height) boxes in edge coordinates."""
    extent = (a[..., 2:]+b[..., 2:])/2 - np.abs(a[..., :2]-b[..., :2])
    lengths = np.maximum(0., np.minimum(extent, np.minimum(a[..., 2:], b[..., 2:])))
    inter = lengths.prod(-1)
    return inter / (a[..., 2:].prod(-1)+b[..., 2:].prod(-1)-inter)


def targets(records):
    """Two references under the same affine map, relative to the COCO center."""
    size = np.array([*p.HEIGHTS, 16], dtype=float)
    values = np.array([[r[k] for k in ("x", "y", "w", "h", "mx", "my", "mw", "mh")]
                       for r in records], dtype=float)
    xy, wh, mask_xy, mask_wh = np.split(values, 4, axis=-1)
    scale = size[None, :, None] / wh[:, None, 1:2]
    base = np.concatenate((np.zeros_like(wh), wh), axis=1)
    mask = np.concatenate((mask_xy-xy+(mask_wh-wh)/2, mask_wh), axis=1)
    return base[:, None]*scale, mask[:, None]*scale


def decode(raw):
    """Nine local boxes per translation and control, in target-centered coordinates.

    Controls shift the sampled cells and reference by the same six cells.
    Rows precede columns. Cell centers are offset from the upper left of
    the assigned cell by -2, 2 and 6 pixels at stride four.
    """
    cells = np.array([(x, y) for y in (-2, 2, 6) for x in (-2, 2, 6)])
    data = raw[:, :, :-1].astype(np.float64).reshape(*raw.shape[:2], len(p.PHASES), len(p.SHIFTS), 9, 5)
    origin = cells - np.asarray(p.PHASES)[:, None, None, :]
    center = origin + 6*np.tanh(data[..., 1:3]/1.5)
    size = [8., 16.]*np.exp(2.5*np.tanh(data[..., 3:]/2.5))
    return data[..., 0], np.concatenate((center, size), axis=-1)


def measure(raw, records):
    logits, boxes = decode(raw)
    truth, masks = targets(records)
    iou = overlap(boxes, truth[:, :, None, None, None])
    index = np.argmax(logits, axis=-1)
    best = np.take_along_axis(iou, index[..., None], axis=-1)[..., 0]
    primary = best[..., 0]
    # The mask uses the same winning cell. Labels never decide which cell wins.
    winner = np.take_along_axis(boxes[..., 0, :, :], index[..., 0, None, None], axis=-2)[..., 0, :]
    miou = overlap(winner, masks[:, :, None])
    score = 1/(1+np.exp(-np.clip(logits[..., 0, :].max(-1), -700., 700.)))
    central = boxes[..., 0, 4, :]
    log_error = np.abs(np.log(central[..., 2:]/truth[:, :, None, 2:])).mean(-1)
    return dict(hit=primary >= .5, mask_hit=miou >= .5, left=best[..., 1] >= .5, right=best[..., 2] >= .5,
                any_hit=iou[..., 0, :].max(-1) >= .5, fixed=(primary >= .5) & (score > .25),
                iou=primary, mask_iou=miou, score=score, cell=index[..., 0],
                log_error=log_error, center_px=np.linalg.norm(central[..., :2], axis=-1))


def details(seed, records, measures):
    for i, row in enumerate(records):
        for j, view in enumerate(p.VIEWS):
            for k, (dx, dy) in enumerate(p.PHASES):
                values = {name: arr[i, j, k].item() for name, arr in measures.items()}
                yield dict(seed=seed, group=row["group"], sequence=row["sequence"], track=row["track"],
                           frame=row["frame"], annotation=row["annotation"], view=view, dx=dx, dy=dy, **values)


def summarize(seed, records, measures):
    for group in ("all", *sources12.GROUPS):
        pick = np.array([group in ("all", r["group"]) for r in records])
        for j, view in enumerate(p.VIEWS):
            data = {k: v[pick, j] for k, v in measures.items()}
            rates = {k: float(v.mean()) for k, v in data.items() if v.dtype == bool}
            counts = data["hit"].sum(axis=1)
            switched = (counts > 0) & (counts < len(p.PHASES))
            yield dict(seed=seed, group=group, view=view, tracks=len(counts), **rates,
                       adjusted=rates["hit"]-(rates["left"]+rates["right"])/2,
                       switched=float(switched.mean()), always=int((counts == len(p.PHASES)).sum()),
                       never=int((counts == 0).sum()), median_iou=float(np.median(data["iou"])),
                       log_error=float(np.median(data["log_error"])), center_px=float(np.median(data["center_px"])))


def decide(rows, full_changes):
    """Each site needs two paired seeds. Both sites must pass at the same height."""
    index = {(r["seed"], r["group"], r["view"]): r for r in rows}
    keys = {(seed, site, view) for seed in p.SEEDS for site in ("all", *sources12.GROUPS) for view in p.VIEWS}
    if len(index) != len(rows) or set(index) != keys:
        raise ValueError("Incomplete or duplicated scale/seed/site combination")
    tests = {}
    for test, reference, margin in (("scale", "8", .10), ("detail", "8to16", .05)):
        result = {}
        for site in sources12.GROUPS:
            pairs = []
            for seed in p.SEEDS:
                a, b = index[seed, site, "16"], index[seed, site, reference]
                delta = a["hit"]-b["hit"]
                adjusted = a["adjusted"]-b["adjusted"]
                pairs.append(dict(seed=seed, difference=delta, adjusted=adjusted,
                                  passed=delta >= margin-1e-12 and adjusted > 1e-12))
            result[site] = pairs
        tests[test] = dict(pairs=result, passed=all(sum(x["passed"] for x in pairs) >= 2
                                                   for pairs in result.values()))
    by_view = {}
    for view in ("8", "16"):
        by_view[view] = {site: sum(index[seed, site, view]["switched"] >= .25 for seed in p.SEEDS)
                         for site in sources12.GROUPS}
    tests["phase"] = dict(pairs_passing=by_view, full_tiny_changes=full_changes,
                          passed=full_changes > 0 and any(min(r.values()) >= 2 for r in by_view.values()))
    return tests


def read_runs(folder):
    manifest = json.loads((folder/"manifest.json").read_bytes())
    if (manifest["format"] != "vv-phase12/1" or manifest["sources"] != p.SOURCES
            or manifest["pixels"] != PIXELS
            or p.sha(folder/"sources.csv") != p.SOURCES or tuple(manifest["views"]) != p.VIEWS
            or tuple(manifest["shifts"]) != p.SHIFTS or manifest["device"] != "cpu"
            or tuple(map(tuple, manifest["positions"])) != p.POSITIONS
            or [r["seed"] for r in manifest["runs"]] != list(p.SEEDS)):
        raise ValueError("Incompatible measurements")
    with (folder/"sources.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    for report in manifest["runs"]:
        seed = report["seed"]
        path = folder/f"raw-{seed}.npy"
        if report["state"] != p.STATES[seed] or report["raw"] != p.sha(path):
            raise ValueError("Changed weights or outputs")
        values = np.load(path, allow_pickle=False)
        if (values.dtype != np.float32 or values.shape != (len(records), len(p.VIEWS), 17, 3, 3, 3, 5)
                or p.stride_error(values) != report["stride_error"]):
            raise ValueError("Unexpected local measurements")
        yield report, records, values


def check_shifts(frames, shifts, dx, dy):
    """Account for the two frames with people against the image boundary."""
    if len(shifts) != len(frames):
        raise ValueError("Incomplete per-frame shift record")
    for frame, actual in zip(frames, shifts, strict=True):
        x, y = full12.shift(frame, dx, dy)
        if actual != dict(image_id=frame.image_id, x=x, y=y, dropped=0):
            raise ValueError("Frame shift or number of clipped predictions changed")


def full_control(dataset, phases, checkpoint):
    """Rematch actual predictions to the original 407 targets, preserving identity."""
    from volokitin_vision.datasets import load_dataset
    from volokitin_vision.detectors import Detection
    from .detail09 import _identity
    from .pilot05 import events

    valid = load_dataset(dataset, require_groups=True).valid
    if _identity(valid) != geometry10.FRAMES:
        raise ValueError("Wrong validation frames")
    counts = {}
    seen = set()
    for dx, dy in p.PHASES:
        folder = phases/f"{dx}-{dy}"
        report = json.loads((folder/"report.json").read_bytes())
        path = folder/"predictions.jsonl"
        digest = p.sha(path)
        if (digest in seen or (dx, dy) != (report["dx"], report["dy"]) or report["checkpoint_sha256"] != checkpoint
                or digest != report["predictions_sha256"] or (dx == dy == 0 and digest != geometry10.PREDICTIONS)):
            raise ValueError("Wrong full-frame control")
        seen.add(digest)
        check_shifts(valid, report["shifts"], dx, dy)
        with path.open() as stream:
            matches = {}
            for line, frame in zip(stream, valid, strict=True):
                record = json.loads(line)
                if record["image_id"] != frame.image_id or record["pixel_sha256"] != frame.pixel_sha256:
                    raise ValueError("Unexpected frame")
                boxes = [Detection(**d) for d in record["detections"]]
                if len(boxes) > 500:
                    raise ValueError("Changed proposal budget")
                event = events(frame, boxes)
                hits = dict(event["hits"])
                for ann, _, h in event["gt"]:
                    if h < 12:
                        matches[frame.image_id, ann] = int(ann in hits)
        if len(matches) != 127 or sum(matches.values()) != report["tiny"]["all"]["hit500"]:
            raise ValueError("Full-frame matching differs")
        for key, hit in matches.items():
            counts[key] = counts.get(key, 0) + hit
    return sum(0 < n < len(p.PHASES) for n in counts.values())


def analyze(dataset, inputs, phases, output):
    rows, changes = [], None
    for report, records, raw in read_runs(inputs):
        seed = report["seed"]
        if seed == 42:
            changes = full_control(dataset, phases, report["checkpoint"])
        measures = measure(raw, records)
        p.write_table(output/f"trials-{seed}.csv", details(seed, records, measures))
        rows.extend(summarize(seed, records, measures))
    p.write_table(output/"metrics.csv", rows)
    result = decide(rows, changes)
    (output/"decision.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print({k: r["passed"] for k, r in result.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "inputs", "phases", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    p.new_folder(args.output, analyze, args.dataset, args.inputs, args.phases)


if __name__ == "__main__":
    main()
