"""Local offline error browser for native evidence. Originals stay in the data store."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote

from benchmarks import evidence31
from volokitin_vision.evaluation import match


def describe(frame, predictions):
    # A score threshold removes a suffix, so the greedy assignment for
    # every retained prediction is independent of the slider.
    pairs, extra, _ = match(
        [b for _, b in frame.boxes], [d for d in predictions if d.score > 0.05], 0.5
    )
    return [
        [d.score, index, *[round(v, 2) for v in d.xyxy]]
        for index, d in [(i, box) for i, box, _ in pairs] + [(-1, box) for box in extra]
    ]


def generate(data, runs, output):
    cohorts = evidence31.cohorts(data)
    frames = []
    for name, dataset in cohorts.items():
        for f in dataset.valid:
            frames.append(
                {
                    "domain": name,
                    "id": f.image_id,
                    "src": quote(os.path.relpath(f.path, output.parent)),
                    "name": f.path.name,
                    "size": [f.width, f.height],
                    "targets": [b for _, b in f.boxes],
                }
            )
    methods = []
    for label, folder in runs:
        raw = (folder / "predictions.bin").read_bytes()
        predictions = evidence31.unpack(cohorts, raw)
        metrics = evidence31.summarize(cohorts, raw)
        if metrics != json.loads((folder / "report.json").read_text())["native"]:
            raise ValueError(f"Cannot replay {folder}")
        boxes = [
            describe(f, predictions[name][f.image_id])
            for name, ds in cohorts.items()
            for f in ds.valid
        ]
        methods.append(
            {
                "name": label,
                "boxes": boxes,
                "ap": {k: round(m["ap"] * 100, 2) for k, m in metrics.items()},
            }
        )
    body = json.dumps(
        {"frames": frames, "methods": methods},
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text()
    with output.open("x") as out:
        out.write(template.replace("/*DATA*/", body))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("TITLE", "FOLDER")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.data, [(label, Path(path)) for label, path in args.run], args.output)
