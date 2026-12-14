"""Pilot 13 full-frame validation of a single paired training run on CPU.

python -m benchmarks.full13 --dataset UAV --model MODEL_DIR --output NEW_DIR --threads 2
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from volokitin_vision.datasets import load_dataset
from . import coverage12, full12, geometry10 as geo, phase12


def check_phase(frames, dx, dy, report, samples, checkpoint):
    """Verify actual shifts and the correspondence of every label to its source."""
    if ((report["dx"], report["dy"]) != (dx, dy) or report["checkpoint_sha256"] != checkpoint
            or len(report["shifts"]) != len(frames)):
        raise ValueError("Phase identity differs")
    expected = []
    for frame, shift in zip(frames, report["shifts"], strict=True):
        x, y = full12.shift(frame, dx, dy)
        if ((shift["image_id"], shift["x"], shift["y"]) != (frame.image_id, x, y)
                or not 0 <= shift["dropped"] <= 500 or (dx == dy == 0 and shift["dropped"])):
            raise ValueError("Incorrect shift or clipping")
        for ann, (_, (_, t, _, b)) in zip(frame.annotation_ids, frame.boxes, strict=True):
            expected.append((dx, dy, frame.image_id, ann, b-t))
    if expected != [(r["dx"], r["dy"], r["frame"], r["annotation"], r["height"]) for r in samples]:
        raise ValueError("Changed label identities")
    short = [r for r in samples if r["height"] < 12]
    tiny = report["tiny"]["all"]
    if (len(short) != tiny["gt"] or sum(r["hit500"] for r in short) != tiny["hit500"]
            or sum(r["fixed"] for r in short) != tiny["fixed"]):
        raise ValueError("Short-person counts differ")


def zero_coverage(model, frames, photos, folder, report, samples):
    """Independently decode dense geometry once and check against the entire zero phase."""
    path = folder / "predictions.jsonl"
    if phase12.sha(path) != report["predictions_sha256"]:
        raise ValueError("Changed zero-phase predictions")
    rows = []
    with path.open() as stream:
        for line, frame in zip(stream, frames, strict=True):
            reference = json.loads(line)
            if reference["image_id"] != frame.image_id or reference["pixel_sha256"] != frame.pixel_sha256:
                raise ValueError("Changed zero-phase frame")
            rows.extend(coverage12.scan(model, frame, photos[frame.image_id], 0, 0, reference))
    expected = {(r["frame"], r["annotation"]): r["hit500"] for r in samples if r["height"] < 12}
    keys = {(r["frame"], r["annotation"], r["shift"]) for r in rows}
    real = {(r["frame"], r["annotation"]): r["matched"] for r in rows if r["shift"] == 0}
    if real != expected or len(keys) != len(rows) or keys != {(*k, s) for k in expected for s in geo.SHIFTS}:
        raise ValueError("Incomplete coverage or changed matches")
    return rows


def collect(dataset, folder, root):
    import torch

    from . import detail09, detail09_net as net, scale11, train13

    if (net.STRIDE, net.PER_TILE, net.MAX_BOXES) != (4, 100, 500):
        raise ValueError("Unexpected candidate policy")
    data = load_dataset(dataset, require_groups=True)
    strict = replace(data, valid=tuple(f for f in data.valid if f.image_id not in full12.BOUNDARY))
    if (detail09._identity(data.valid) != geo.FRAMES or detail09._identity(data.train) != scale11.TRAIN
            or len(strict.valid) != 30 or [(c.category_id, c.name) for c in data.categories] != [(1, "person")]):
        raise ValueError("Expected the frozen UAVid dataset")
    model, spec = train13.restore(folder, data.train)
    if (model.training or spec["method"] not in ("control", "consistent") or spec["seed"] not in phase12.SEEDS
            or spec["train_sha256"] != scale11.TRAIN or tuple(model.anchor) != (8., 16.)):
        raise ValueError("Unexpected Pilot 13 model")
    fields = ("seed", "method", "weight", "anchor", "steps", "checkpoint_sha256", "initial_sha256", "batches_sha256",
              "final_sha256", "train_sha256")
    meta = {k: spec[k] for k in fields}
    meta.update(evaluation_sha256=geo.FRAMES, device="cpu", torch=str(torch.__version__),
                threads=torch.get_num_threads(), phases=full12.PHASES)
    (root/"phases").mkdir()
    photos = {f.image_id: detail09._pixels(f) for f in data.valid}
    metrics, observations = [], []
    with torch.inference_mode():
        for dx, dy in full12.PHASES:
            path = root/"phases"/f"{dx}-{dy}"
            report, samples = full12._phase(path, model, data, strict, photos, dx, dy, meta)
            check_phase(data.valid, dx, dy, report, samples, meta["checkpoint_sha256"])
            metrics.extend(full12.metric_rows(report))
            observations.extend(samples)
            print(dx, dy, report["metrics"]["ap_small"], report["tiny"]["all"], flush=True)
            if dx == dy == 0:
                coverage = zero_coverage(model, data.valid, photos, path, report, samples)
                geo.save(root/"coverage.csv", coverage)
                print("Verified zero-phase dense coverage", len(coverage), flush=True)
    geo.save(root/"metrics.csv", metrics)
    geo.save(root/"stability.csv", full12.stability(observations))
    meta["files"] = {p.relative_to(root).as_posix(): phase12.sha(p)
                     for p in sorted(root.rglob("*")) if p.is_file()}
    detail09._write(root/"report.json", meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "model", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    phase12.new_folder(args.output, collect, args.dataset, args.model)


if __name__ == "__main__":
    main()
