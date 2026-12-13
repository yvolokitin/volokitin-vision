"""Measure the deep local path of one DetailNet on complete development frames.

Run the two commands in separate processes to verify restoration. Training uses
only jittered crops of train. Validation uses original pixels, no crop labels.

python -m benchmarks.detail_ablation fit --dataset DATA --output TRAIN
python -m benchmarks.detail_ablation evaluate --dataset DATA --output RUN --training TRAIN
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random

from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors import Detection
from volokitin_vision.evaluation import average_precision
from volokitin_vision.export import write_json

from .collect import collect, verify
from .pilot05 import counts, cutoff, events

SEED = 42
BUDGETS = (0, 25, 100)


def _train_digest(frames):
    rows = [(f.image_id, f.pixel_sha256, f.groups, f.annotation_ids, f.boxes) for f in frames]
    return hashlib.sha256(json.dumps(rows, allow_nan=False).encode()).hexdigest()


def fit(frames, output, epochs=16):
    """Fit the final epoch on train only, never select a model by validation score."""
    import torch

    from .detail_smoke import crops
    from volokitin_vision.detectors.detail_net import DetailNet

    if epochs < 1:
        raise ValueError("Expected a positive epoch count")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model = DetailNet((1,), tile_size=96, width=16, category_names=("person",))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    history = []
    for epoch in range(epochs):
        samples, skipped = crops(frames, SEED + epoch)
        rng.shuffle(samples)
        losses = []
        for image, targets, _ in samples:
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(image), targets, hard_negatives=8)["total"]
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        history.append(dict(samples=len(samples), skipped=skipped, mean_loss=sum(losses)/len(losses),
                            positive=sum(bool(t) for _, t, _ in samples)))
    path = output / "model.pt"
    model.save(path)
    write_json(output / "train.json", dict(
        weights_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        train_sha256=_train_digest(frames), train_frames=len(frames), seed=SEED, epochs=epochs,
        torch=str(torch.__version__), threads=torch.get_num_threads(), device="cpu",
        crop_size=192, tile_size=96, fraction=0.25, hard_negatives=8, lr=0.003,
        parameters=sum(p.numel() for p in model.parameters()), history=history,
    ))


def summarize(dataset, predicted):
    """Use a separate retrospective FP limit for each budget, including score ties."""
    truth = {f.image_id: f.boxes for f in dataset.valid}
    ap = average_precision(truth, predicted, dataset.categories, max_detections=500)
    rows = [events(f, predicted[f.image_id]) for f in dataset.valid]
    return dict(average_precision=ap, fixed=counts(rows, 0.25),
                matched=counts(rows, cutoff(rows, 0.5, floor=0.0)))


def _read_predictions(path, fraction):
    verify(path)
    result = {}
    with (path / "frames.jsonl").open(encoding="utf-8") as file:
        for record in map(json.loads, file):
            stats = record["stats"]
            selected, total = stats["refined"], stats["internal_tiles"]
            if (stats["refinement_fraction"] != fraction or len(selected) != math.ceil(total * fraction)
                    or len(selected) != len(set(selected)) or any(not 0 <= t < total for t in selected)):
                raise ValueError("Invalid refinement budget")
            result[record["image_id"]] = [Detection(**d) for d in record["detections"]]
    return result


def evaluate(dataset, training, output):
    from volokitin_vision.detectors.detail import DetailDetector

    receipt = json.loads((training / "train.json").read_text(encoding="utf-8"))
    if receipt["train_sha256"] != _train_digest(dataset.train):
        raise ValueError("Training data changed")
    output.mkdir(parents=True, exist_ok=False)
    report = {}
    for pct in BUDGETS:
        name = f"detail-{pct}"
        detector = DetailDetector(training / "model.pt", device="cpu", fraction=pct / 100)
        if detector.weights_sha256 != receipt["weights_sha256"]:
            raise ValueError("Training weights changed")
        config = dict(adapter="detail", split="valid", seed=SEED, warmup=1, repeats=1, score=0.0,
                      iou=0.5, methods={name: dict(mode="native")})
        path = output / name
        collect(dataset, config, path, lambda: detector, require_groups=True)
        predictions = _read_predictions(path, pct / 100)
        report[name] = summarize(dataset, predictions)
    write_json(output / "metrics.json", dict(weights_sha256=receipt["weights_sha256"], methods=report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--training", type=Path, help="Directory with model.pt and train.json for evaluate")
    args = parser.parse_args()
    if (args.action == "evaluate") != (args.training is not None):
        parser.error("Supply --training only for evaluate")
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dataset = load_dataset(args.dataset, require_groups=True)
    if [(c.category_id, c.name) for c in dataset.categories] != [(1, "person")]:
        parser.error("This ablation requires a person-only dataset with ID 1")
    if args.action == "fit":
        fit(dataset.train, args.output)
    else:
        evaluate(dataset, args.training, args.output)


if __name__ == "__main__":
    main()
