"""Build the small autonomous VV Field R50 Lab zipapp from the exact selected Mac artifacts."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from tools import fieldlab_bundle as bundle
from tools import pack32
from tools.night09 import sha

ROOT = Path(__file__).resolve().parents[1]


def build(checkpoint, recipe, wheel, output):
    if (sha(checkpoint), sha(recipe), sha(wheel)) != (
        bundle.SOURCE,
        bundle.RECIPE,
        bundle.WHEEL,
    ):
        raise ValueError("Expected the pinned R50 checkpoint, recipe and wheel")
    from tools import pack_field32 as transport
    from volokitin_vision.detectors.field.net import load_record

    options = json.loads(recipe.read_bytes())
    if options["sha256"] != bundle.SOURCE:
        raise ValueError("Recipe does not belong to this model")
    record = load_record(checkpoint)
    blob = transport.encode(record, options, bundle.SOURCE)
    payload = {
        "tools/__init__.py": b"",
        "__main__.py": bundle.ENTRY,
        "plan.json": bundle.encode(bundle.plan()),
        "weights.bin": blob,
        "recipes.json": recipe.read_bytes(),
        "benchmarks/fieldlab.md": (ROOT / "benchmarks/fieldlab.md").read_bytes(),
    }
    with ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("volokitin_vision/") and name.endswith(".py"):
                payload[name] = z.read(name)
            if name.endswith(".dist-info/licenses/LICENSE"):
                payload["LICENSE"] = z.read(name)
    for name in (
        "night09",
        "launch17",
        "launch29",
        "launch31",
        "bundle31",
        "launch32",
        "bundle32",
        "pack_field32",
        "launch_fieldlab",
        "fieldlab_bundle",
        "verify_fieldlab",
    ):
        payload[f"tools/{name}.py"] = (ROOT / f"tools/{name}.py").read_bytes()
    for name in (
        *pack32.MODULES,
        "fit_field32",
        "fieldlab_data",
        "fieldlab_train",
        "fieldlab_eval",
    ):
        if name != "search32_adapter":
            payload[f"benchmarks/{name}.py"] = (
                ROOT / f"benchmarks/{name}.py"
            ).read_bytes()
    for name, raw in payload.items():
        if name.endswith(".py"):
            compile(raw, name, "exec")
    payload["kit.json"] = bundle.encode(
        {
            "format": "vv-field-lab/1",
            "source_sha256": bundle.SOURCE,
            "wheel_sha256": bundle.WHEEL,
            "step": record["step"],
            "files": {k: bundle.digest(v) for k, v in payload.items()},
        }
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / bundle.APP
        bundle._zip(path, payload)
        digest = bundle.check_app(path)
        output.hardlink_to(path)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "recipe", "wheel", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    print(f"{build(**vars(args))}  {args.output.name}")
