"""One-pass full-frame validation of a saved Pilot 11 detector on CPU."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np

from . import geometry10, geometry11, pilot10
from .pilot05 import events
from volokitin_vision.datasets import load_dataset


def short_hits(frames, predicted, pooled):
    """Match all people first. Count the short subset of those same matches."""
    groups = {}
    for frame in frames:
        row = events(frame, predicted[frame.image_id])
        short = {ann for ann, area, height in row["gt"] if height < 12}
        scores = [score for ann, score in row["hits"] if ann in short]
        for group in ("all", row["group"]):
            result = groups.setdefault(group, dict(gt=0, fixed=0, pooled=0, hit500=0))
            result["gt"] += len(short)
            result["fixed"] += sum(s > .25 for s in scores)
            result["pooled"] += sum(s > pooled for s in scores)
            result["hit500"] += len(scores)
    return groups


def gate_map(batches, height, width):
    """Reassemble gate probabilities, dropping context and off-image padding."""
    from .detail09_net import STRIDE, CORE, HALO

    core = CORE // STRIDE
    rows, cols = (height+CORE-1)//CORE, (width+CORE-1)//CORE
    margin = HALO // STRIDE
    grid = np.concatenate(batches, axis=0)[:, margin:-margin, margin:-margin]
    if grid.shape != (rows*cols, core, core) or not np.isfinite(grid).all():
        raise ValueError("Invalid gate geometry")
    grid = grid.reshape(rows, cols, core, core).transpose(0, 2, 1, 3).reshape(rows*core, cols*core)
    return grid[:(height+STRIDE-1)//STRIDE, :(width+STRIDE-1)//STRIDE]


def evaluate(model, data, out):
    from .detail09 import _pixels
    from .detail09_net import STRIDE

    predicted, controls, geometry, gate = {}, [], [], []
    activations = []

    def capture(module, inputs, output):
        activations.append(output[:, 0].sigmoid().cpu().numpy())

    with model.extra.register_forward_hook(capture), (out/"predictions.jsonl").open("x") as stream:
        for i, frame in enumerate(data.valid):
            activations.clear()
            inference = geometry10.infer(model, _pixels(frame))
            predicted[frame.image_id] = inference[-1]
            record = dict(image_id=frame.image_id, pixel_sha256=frame.pixel_sha256,
                          detections=[asdict(d) for d in inference[-1]])
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
            checks, values = geometry11.measure(frame, inference)
            controls.extend(checks)
            geometry.extend(values)
            if model.method != "baseline":
                probs = gate_map(activations, frame.height, frame.width)
                for ann, (_, (x, y, r, b)) in zip(frame.annotation_ids, frame.boxes, strict=True):
                    value = probs[int((y+b)/(2*STRIDE)), int((x+r)/(2*STRIDE))]
                    gate.append(dict(frame=frame.image_id, annotation=ann, group=dict(frame.groups)["group_id"],
                                     height=b-y, probability=float(value)))
            print(f"Frame {i+1}/{len(data.valid)}", flush=True)
    geometry11.save(out/"geometry", controls, geometry)
    if gate:
        geometry10.save(out/"gate.csv", gate)
    metrics, groups = pilot10.summarize(data, predicted)
    tiny = short_hits(data.valid, predicted, metrics["matched"]["score_exclusive"])
    return dict(metrics=metrics, groups=groups, tiny=tiny)


def run(dataset, folder, output, locked=False):
    import torch

    from . import scale11
    from .detail09 import _identity, _write
    from .rank10 import sha

    if output.exists():
        raise FileExistsError(output)
    data = load_dataset(dataset, require_groups=True)
    if [(c.category_id, c.name) for c in data.categories] != [(1, "person")]:
        raise ValueError("Expected person, ID 1")
    if any(dict(f.groups).get("group_id") in (None, "all") for f in data.valid):
        raise ValueError("Expected distinct location names in group_id")
    model, train = scale11.restore(folder, data.train)
    identity = _identity(data.valid)
    if locked and (train["train_sha256"] != scale11.TRAIN or identity != geometry10.FRAMES
                   or train["seed"] not in scale11.SEEDS or train["steps"] != scale11.STEPS):
        raise ValueError("Expected the Pilot 11 trial and data")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"eval"
        stage.mkdir()
        with torch.inference_mode():
            result = evaluate(model, data, stage)
        digest = sha(stage/"predictions.jsonl")
        if (locked and model.method == "baseline" and train["seed"] == 42
                and digest != geometry10.PREDICTIONS):
            raise ValueError("Baseline predictions differ from the frozen Pilot 09 run")
        keep = ("seed", "method", "initial_sha256", "batches_sha256", "train_sha256",
                "checkpoint_sha256", "final_sha256", "steps")
        files = {f.relative_to(stage).as_posix(): sha(f) for f in stage.rglob("*.csv")}
        report = dict(**{k: train[k] for k in keep}, **result, device="cpu", views=1, locked=locked,
                      diagnostic_sha256=files,
                      torch=str(torch.__version__), evaluation_sha256=identity, predictions_sha256=digest)
        _write(stage/"report.json", report)
        stage.rename(output)
    print(model.method, train["seed"], result["metrics"]["ap_small"], result["tiny"]["all"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Training run folder")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--locked", action="store_true")
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.dataset, args.model, args.output, args.locked)


if __name__ == "__main__":
    main()
