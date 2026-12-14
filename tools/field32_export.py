"""Bind a frozen VV Field recipe to all weights needed for native inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from volokitin_vision.detectors.field import VIS_NAMES, Detector
from volokitin_vision.detectors.field.decode import checked
from volokitin_vision.detectors.field.net import build, digest, load_record


def export(checkpoint, recipe, mode, person, output):
    spec = json.loads(recipe.read_text())
    sha = digest(checkpoint)
    if sha != spec["sha256"]:
        raise ValueError("Recipe belongs to different weights")
    record = load_record(checkpoint)
    module = build(record)
    if person and module.names not in (VIS_NAMES, ("person",)):
        raise ValueError("Unexpected person class map")
    record.update(
        recipe=checked(spec[mode]),
        source_sha256=sha,
        recipe_sha256=digest(recipe),
        person=person and module.names == VIS_NAMES,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "model.pt"
        torch.save(record, path)
        restored = Detector(path, "cpu")
        if not all(
            torch.equal(value, restored.net.state_dict()[k])
            for k, value in module.state_dict().items()
        ):
            raise ValueError("Weights changed during serialization")
        if checked(spec[mode]) != restored.recipe:
            raise ValueError("Recipe changed during serialization")
        # Never replace an unrelated file in a concurrent invocation.
        output.hardlink_to(path)
    return {
        "file": output.name,
        "mode": mode,
        "sha256": digest(output),
        "source_sha256": sha,
        "step": restored.step,
        "parameters": sum(p.numel() for p in module.parameters()),
        "architecture": restored.architecture,
        "labels": [c.name for c in restored.categories],
        "recipe": restored.recipe,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "recipe", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=("fast", "quality"), required=True)
    parser.add_argument("--person", action="store_true")
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
