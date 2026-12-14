"""Pilot 12 full-frame stride-four shifts on the frozen Pilot 11 baseline.

python -m benchmarks.full12 --dataset UAV --pilot11 RUN_ROOT --output NEW_DIR
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from volokitin_vision.datasets import load_dataset
from . import geometry10, pilot10, pilot11
from .pilot05 import events

PHASES = tuple((x, y) for y in range(4) for x in range(4))
BOUNDARY = (731452, 732454)
STATE = "74ea0b6aa9c7dae3ce82eacd2b62d2279c04a482c8aa6e3c6f96a67bb4025783"


def shift(frame, dx, dy):
    """Preserve every labeled box. A negative representative has the same residue."""
    if (dx, dy) not in PHASES:
        raise ValueError("Expected phase indices from 0 to 3")
    x = dx - 4 * any(r + dx > frame.width for _, (_, _, r, _) in frame.boxes)
    y = dy - 4 * any(b + dy > frame.height for _, (_, _, _, b) in frame.boxes)
    if not all(0 <= l+x < r+x <= frame.width and 0 <= t+y < b+y <= frame.height
               for _, (l, t, r, b) in frame.boxes):
        raise ValueError("Translation would crop a label")
    return x, y


def translate(rgb, x, y):
    """Integer translation in the original canvas with neutral exterior padding."""
    if not (x or y):
        return rgb
    h, w, _ = rgb.shape
    if abs(x) >= w or abs(y) >= h:
        raise ValueError("Shift exceeds canvas")
    out = np.full_like(rgb, 128)
    out[max(y, 0):min(h, h+y), max(x, 0):min(w, w+x)] = rgb[max(-y, 0):min(h, h-y), max(-x, 0):min(w, w-x)]
    return out


def back(detections, x, y, width, height):
    """Invert only the box. Tile identifiers and windows describe the shifted input."""
    if not (x or y):
        return detections
    rows = []
    for d in detections:
        l, t, r, b = d.xyxy
        box = max(0., l-x), max(0., t-y), min(float(width), r-x), min(float(height), b-y)
        if box[0] < box[2] and box[1] < box[3]:
            rows.append(replace(d, xyxy=box))
    return rows


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _phase(folder, model, data, strict, photos, dx, dy, spec):
    from . import detail09_net as net

    folder.mkdir()
    rows, audit = {}, []
    with (folder/"predictions.jsonl").open("x") as stream:
        for f in data.valid:
            x, y = shift(f, dx, dy)
            moved = translate(photos[f.image_id], x, y)
            detections = net.predict(model, moved, batch_size=4)
            boxes = back(detections, x, y, f.width, f.height)
            audit.append(dict(image_id=f.image_id, x=x, y=y, dropped=len(detections)-len(boxes)))
            rows[f.image_id] = boxes
            record = dict(image_id=f.image_id, pixel_sha256=f.pixel_sha256, detections=[asdict(d) for d in boxes])
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
    report = dict(dx=dx, dy=dy, shifts=audit, checkpoint_sha256=spec["checkpoint_sha256"],
                  predictions_sha256=_digest(folder/"predictions.jsonl"), torch=spec["torch"])
    for prefix, dataset in [("", data), ("strict_", strict)]:
        metrics, groups = pilot10.summarize(dataset, rows)
        tiny = pilot11.short_hits(dataset.valid, rows, metrics["matched"]["score_exclusive"])
        report.update({prefix+"metrics": metrics, prefix+"groups": groups, prefix+"tiny": tiny})
    samples = []
    for f in data.valid:
        row = events(f, rows[f.image_id])
        hits = dict(row["hits"])
        for ann, area, h in row["gt"]:
            samples.append(dict(dx=dx, dy=dy, frame=f.image_id, group=row["group"], annotation=ann,
                                height=h, area=area, hit500=int(ann in hits), fixed=int(hits.get(ann, 0) > .25),
                                score=hits.get(ann, "")))
    geometry10.save(folder/"by-gt.csv", samples)
    report["by_gt_sha256"] = _digest(folder/"by-gt.csv")
    (folder/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    return report, samples


def metric_rows(report):
    """The strict cohort uses precisely the same 30 frames for each phase."""
    for prefix in ("", "strict_"):
        for site, m in {"all": report[prefix+"metrics"], **report[prefix+"groups"]}.items():
            tiny = report[prefix+"tiny"][site]
            fixed, pooled = m["fixed"], m["pooled_threshold"]
            yield dict(dx=report["dx"], dy=report["dy"], cohort="strict" if prefix else "full",
                       group=site, frames=fixed["frames"], gt=fixed["gt"], tiny_gt=tiny["gt"],
                       ap_small=m["ap_small"], ap50_small=m["ap50_small"], hit500=m["hit"]["500"],
                       tiny_hit500=tiny["hit500"], tp=fixed["tp"], fp=fixed["fp"], fn=fixed["fn"],
                       tiny_fixed=tiny["fixed"], small_tp_at_limit=pooled["small_tp"],
                       unmatched_at_limit=pooled["fp"])


def stability(samples):
    """Count phase hits per annotation, treating the 16 translations as paired."""
    indexed = {}
    for r in samples:
        key = r["frame"], r["annotation"]
        phase = r["dx"], r["dy"]
        phases = indexed.setdefault(key, {})
        if phase in phases or phase not in PHASES:
            raise ValueError("Duplicate or unknown phase")
        phases[phase] = r
    population = []
    for (frame, ann), phases in indexed.items():
        if len(phases) != len(PHASES):
            raise ValueError("Missing phase")
        head = phases[0, 0]
        if any((r["height"], r["group"]) != (head["height"], head["group"]) for r in phases.values()):
            raise ValueError("Labels changed across phases")
        population.append(dict(frame=frame, annotation=ann, group=head["group"], height=head["height"],
                               strict=int(frame not in BOUNDARY), hit500=sum(r["hit500"] for r in phases.values()),
                               fixed=sum(r["fixed"] for r in phases.values())))
    return population


def run(dataset, pilot11_root, output):
    import torch

    from . import detail09, detail09_net as net, scale11

    if output.exists():
        raise FileExistsError(output)
    if (net.STRIDE, net.PER_TILE, net.MAX_BOXES) != (4, 100, 500):
        raise ValueError("Unexpected candidate policy")
    data = load_dataset(dataset, require_groups=True)
    strict = replace(data, valid=tuple(f for f in data.valid if f.image_id not in BOUNDARY))
    if (detail09._identity(data.valid) != geometry10.FRAMES or detail09._identity(data.train) != scale11.TRAIN
            or len(strict.valid) != 30 or [(c.category_id, c.name) for c in data.categories] != [(1, "person")]):
        raise ValueError("Expected the frozen UAVid dataset")
    model, spec = scale11.restore(pilot11_root/"models/baseline-42", data.train)
    reference = pilot11_root/"replay/runs/baseline-42"
    if not reference.exists():
        reference = pilot11_root/"runs/baseline-42"
    ref = json.loads((reference/"report.json").read_bytes())
    if (spec["checkpoint_sha256"] != ref["checkpoint_sha256"] or spec["final_sha256"] != STATE
            or spec["method"] != "baseline" or spec["seed"] != 42 or spec["steps"] != 3000
            or ref["predictions_sha256"] != geometry10.PREDICTIONS
            or _digest(reference/"predictions.jsonl") != geometry10.PREDICTIONS):
        raise ValueError("Expected Pilot 11 baseline-42")
    photos = {f.image_id: detail09._pixels(f) for f in data.valid}
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics, observations = [], []
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp, torch.inference_mode():
        root = Path(tmp)/"run"
        (root/"phases").mkdir(parents=True)
        for dx, dy in PHASES:
            report, samples = _phase(root/"phases"/f"{dx}-{dy}", model, data, strict, photos, dx, dy,
                                     dict(spec, torch=str(torch.__version__)))
            if dx == dy == 0:
                for key in ("predictions_sha256", "metrics", "groups", "tiny"):
                    if json.loads(json.dumps(report[key])) != ref[key]:
                        raise ValueError(f"Zero phase differs from Pilot 11: {key}")
            metrics.extend(metric_rows(report))
            observations.extend(samples)
            print(dx, dy, report["metrics"]["ap_small"], report["tiny"]["all"], flush=True)
        geometry10.save(root/"metrics.csv", metrics)
        geometry10.save(root/"stability.csv", stability(observations))
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "pilot11", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.dataset, args.pilot11, args.output)


if __name__ == "__main__":
    main()
