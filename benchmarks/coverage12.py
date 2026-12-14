"""Post hoc: can the dense grid cover the short people missed in all full-frame phases?"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import full12, geometry10 as geo, phase12 as p


def coverage(box, dense, reach, stages, width):
    """Shift the label among valid same-phase positions, keeping predictions fixed."""
    l, t, r, b = box
    for shift, delta in zip(geo.SHIFTS, geo.offsets(box, width), strict=True):
        target = l+delta, t, r+delta, b
        flags = [geo.covered(target, geo.nearby(dense, target, reach))]
        flags.extend(geo.covered(target, arr) for arr in stages[:3])
        if flags != sorted(flags, reverse=True):
            raise ValueError("Coverage increased after filtering")
        yield dict(shift=shift, delta=delta, **dict(zip(geo.STAGES[:4], flags, strict=True)))


def scan(model, frame, rgb, dx, dy, reference):
    from .pilot05 import events

    x, y = full12.shift(frame, dx, dy)
    grid, reach, arrays, final = geo.infer(model, full12.translate(rgb, x, y))
    boxes = full12.back(final, x, y, frame.width, frame.height)
    if json.loads(json.dumps([asdict(d) for d in boxes])) != reference["detections"]:
        raise ValueError("Final detections differ from full-frame control")
    hits = dict(events(frame, boxes)["hits"])
    dense = geo.clipped(grid[..., :2], grid[..., 2:], (frame.width, frame.height))
    for ann, (_, (l, t, r, b)) in zip(frame.annotation_ids, frame.boxes, strict=True):
        if b-t >= 12:
            continue
        moved = l+x, t+y, r+x, b+y
        for row in coverage(moved, dense, reach, arrays, frame.width):
            matched = int(ann in hits) if not row["shift"] else None
            if matched and not row["top500_frame"]:
                raise ValueError("Matched label was not covered")
            yield dict(dx=dx, dy=dy, frame=frame.image_id, annotation=ann,
                       group=dict(frame.groups)["group_id"], **row, matched=matched)


def run(dataset, models, phases, output):
    import torch

    from volokitin_vision.datasets import load_dataset
    from . import detail09, scale11

    data = load_dataset(dataset, require_groups=True)
    model, spec = scale11.restore(models/"baseline-42", data.train)
    if (model.method != "baseline" or spec["final_sha256"] != p.STATES[42]
            or detail09._identity(data.valid) != geo.FRAMES):
        raise ValueError("Wrong baseline or validation split")
    photos = {f.image_id: detail09._pixels(f) for f in data.valid if any(b-t < 12 for _, (_, t, _, b) in f.boxes)}
    rows = []
    with torch.inference_mode():
        for dx, dy in p.PHASES:
            path = phases/f"{dx}-{dy}"/"predictions.jsonl"
            report = json.loads((path.parent/"report.json").read_bytes())
            if (report["predictions_sha256"] != p.sha(path) or spec["checkpoint_sha256"] != report["checkpoint_sha256"]
                    or (dx == dy == 0 and p.sha(path) != geo.PREDICTIONS)):
                raise ValueError("Changed reference")
            with path.open() as stream:
                for line, frame in zip(stream, data.valid, strict=True):
                    reference = json.loads(line)
                    if reference["image_id"] != frame.image_id:
                        raise ValueError("Frame order differs")
                    if frame.image_id in photos:
                        rows.extend(scan(model, frame, photos[frame.image_id], dx, dy, reference))
            print(dx, dy, len(rows), flush=True)
    if len(rows) != 127*len(geo.SHIFTS)*len(p.PHASES):
        raise ValueError("Wrong population")
    p.write_table(output/"coverage.csv", rows)
    table = {}
    for row in rows:
        key = row["shift"], row["frame"], row["annotation"]
        item = table.setdefault(key, dict(shift=key[0], frame=key[1], annotation=key[2], group=row["group"],
                                          **dict.fromkeys(geo.STAGES[:4], 0), matched=None if key[0] else 0))
        for stage in geo.STAGES[:4]:
            item[stage] += row[stage]
        if not key[0]:
            item["matched"] += row["matched"]
    p.write_table(output/"stability.csv", table.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "models", "phases", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    p.new_folder(args.output, run, args.dataset, args.models, args.phases)


if __name__ == "__main__":
    main()
