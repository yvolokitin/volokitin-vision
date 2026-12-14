"""Measure dependence on VV Field R50 feature branches at frozen weights.

Zero a named feature tensor after its activation and rerun validation. Removing
a branch at inference is a sensitivity test. A training ablation would require
fitting the reduced architecture separately.
"""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from volokitin_vision.detectors.field import Detector
from volokitin_vision.detectors.field.multi import Multi
from volokitin_vision.detectors.field.net import digest

from .field32_trial import validation, write

BRANCHES = {
    "intact": (),
    "detail": ("detail",),
    "feedback": ("feedback8", "feedback16"),
    "context": ("context",),
}


@contextmanager
def disable(network, branch):
    if network.training or branch not in BRANCHES:
        raise ValueError("Expected a known branch and an evaluation model")
    hooks = []
    try:
        for name in BRANCHES[branch]:
            node = network.get_submodule(name)
            if node.training:
                raise ValueError("Expected evaluation mode in every submodule")
            hooks.append(
                node.register_forward_hook(
                    lambda module, inputs, features: torch.zeros_like(features)
                )
            )
        yield
    finally:
        for hook in hooks:
            hook.remove()


def run(root, checkpoint, folder, device):
    detector = Detector(checkpoint, device)
    if not isinstance(detector.net, Multi) or detector.person:
        raise ValueError("Expected a ten-class R50 detector")
    if detector.recipe["views"] != [[1.0, 0]]:
        raise ValueError("Use the single-view recipe")
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for branch, modules in BRANCHES.items():
        out = folder / branch
        plan = {
            "sha256": detector.weights_sha256,
            "device": device,
            "recipe": detector.recipe,
            "branch": branch,
            "modules": list(modules),
        }
        path = out / "predictions.jsonl"
        report = out / "report.json"
        if report.exists():
            previous = json.loads(report.read_bytes())
            if previous["plan"] != plan or previous["predictions_sha256"] != digest(
                path
            ):
                raise ValueError("Incompatible experiment")
        else:
            out.mkdir()
            write(out, "plan.json", plan)
            print("condition", branch, flush=True)
            with disable(detector.net, branch):
                data = validation(root, detector.net, out, detector.recipe)
            write(
                out,
                "report.json",
                dict(plan=plan, predictions_sha256=digest(path), **data),
            )
        records[branch] = json.loads(report.read_bytes())["val"]["ap"]
        print("AP", records, flush=True)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.root, args.checkpoint, args.output, args.device)
