"""Reproducible Field Next kit for a COCO-80 development screen and locked final runs."""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from tools import pack_cocolab
from tools.field_runtime import encode, sha

ROOT = Path(__file__).resolve().parents[1]
PARENT = "24e6f95937aec7e9f69d16607e1432faa9e8151aa015c59a62d36cfcdce953c0"
LAB = "8fd1b40ec372ee302326d3d67b4f258c12df626ae4cdfeff38a92456ccd9298d"
TRAIN_LABELS = "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"
VARIANTS = ("base", "support", "object", "tiny", "dynamic", "vfl", "scale", "fusion")
STEPS = {"screen": 18000, "final": 120000}
HOLDOUT = 2500
RECIPES = pack_cocolab.RECIPES
portable = pack_cocolab.portable
ENTRY = b"from tools.fieldnext_launch import main\nraise SystemExit(main())\n"
RESULT = "VV-Field-Next-results.zip"
MODEL = "VV-Field-Next-model.zip"
SCREEN = tuple(f"screen-{v}" for v in VARIANTS)
TOTAL = len(SCREEN) + 4


def plan():
    return {
        "format": "vv-field-next/1",
        "initial_archive_sha256": PARENT,
        "initial_step": 226000,
        "initial_parameters": 9838084,
        "evaluator": pack_cocolab.COCO_WHEEL,
        "recipes": RECIPES,
        "variants": list(VARIANTS),
        "steps": STEPS,
        "holdout_train2017": HOLDOUT,
        "selection": "Descending train holdout AP, ties by variant name. Advance base and top three others.",
        "return": "Final weights of screen leader. No selection on val2017.",
        "goal": {"COCO_val2017_box_AP": 51.0, "maxDets": 100, "views": 1},
    }


def job_key(name):
    stage, _, variant = name.partition("-")
    if stage not in STEPS or variant not in VARIANTS:
        raise ValueError(f"Unknown Field Next job {name}")
    return stage, variant


def trial_id(identity, job):
    return pack_cocolab.digest(encode([identity, job, plan()]))


def select(rows):
    """Lock the finalists and the delivery choice before any validation scoring."""
    if set(rows) != set(SCREEN):
        raise ValueError("Selection requires exactly the eight screen results")
    scores = {}
    for name in SCREEN:
        v = job_key(name)[1]
        m = rows[name]["evaluation"]
        score = m["metrics"]["AP"]
        if (
            m["split"] != "train2017-holdout"
            or m["frames"] != HOLDOUT
            or type(score) not in (int, float)
            or not 0 <= score <= 100
        ):
            raise ValueError("Expected finite holdout AP on the training split")
        scores[v] = score
    ranking = sorted(VARIANTS, key=lambda v: (-scores[v], v))
    variants = ["base"] + [v for v in ranking if v != "base"][:3]
    return {
        "scores": scores,
        "finalists": [f"final-{v}" for v in variants],
        "primary": f"final-{ranking[0]}",
    }


def parent(app):
    """Read only the tensor payload from the pinned release. Never import its code."""
    from tools.pack_field32 import extract

    with ZipFile(app) as kit:
        data = kit.read("parent.zip")
    if pack_cocolab.digest(data) != PARENT:
        raise ValueError("Wrong Wide-Rank archive")
    with ZipFile(BytesIO(data)) as archive:
        record = extract(archive.read("weights.bin"), "fast", False)
    if (
        record["format"] != "vv-field-wide/1"
        or record["step"] != 226000
        or record["recipe"] != RECIPES["fast"]
        or len(record["names"]) != 80
    ):
        raise ValueError("Expected the released Wide-Rank checkpoint")
    return record


def check(app):
    if app.stat().st_size > pack_cocolab.LIMIT:
        raise ValueError("Oversized Field Next application")
    with ZipFile(app) as z:
        expected = json.loads(z.read("kit.json"))
        if (
            len(z.namelist()) != len(expected) + 1
            or set(z.namelist()) != set(expected) | {"kit.json"}
            or z.read("__main__.py") != ENTRY
            or z.read("plan.json") != encode(plan())
            or expected["evaluator.whl"] != pack_cocolab.COCO_WHEEL
            or expected["parent.zip"] != PARENT
            or any(pack_cocolab.digest(z.read(n)) != h for n, h in expected.items())
        ):
            raise ValueError("Corrupt Field Next application")
    return sha(app)


def build(parent, lab, wheel, output, *, evaluator=None):
    if (lab is None) == (evaluator is None):
        raise ValueError("Supply exactly one of --evaluator or --lab")
    if sha(parent) != PARENT:
        raise ValueError("Expected the released VV Field v0.1.0 Wide-Rank ZIP")
    if lab is not None:
        if sha(lab) != LAB:
            raise ValueError("Expected the original COCO Lab kit")
        with ZipFile(lab) as original:
            payload = original.read("evaluator.whl")
    else:
        payload = evaluator.read_bytes()
    if pack_cocolab.digest(payload) != pack_cocolab.COCO_WHEEL:
        raise ValueError("Wrong pycocotools wheel SHA-256")
    files = {
        "__main__.py": ENTRY,
        "tools/__init__.py": b"",
        "benchmarks/__init__.py": b"",
        "parent.zip": parent.read_bytes(),
        "plan.json": encode(plan()),
        "evaluator.whl": payload,
        "source-wheel.sha256": sha(wheel).encode(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
    }
    source = ROOT / "src"
    code = {
        p.relative_to(source).as_posix(): p.read_bytes()
        for p in (source / "volokitin_vision").rglob("*.py")
        if "carmap" not in p.parts
    }
    with ZipFile(wheel) as w:
        installed = {
            k: w.read(k)
            for k in w.namelist()
            if k.startswith("volokitin_vision/") and k.endswith(".py")
        }
        if installed != code:
            raise ValueError("Build a matching wheel from the current checkout")
    files.update(code)
    for folder, modules in {
        "tools": (
            "field_runtime pack_field32 pack_cocolab "
            "cocolab_data cocolab_results launch_cocolab verify_cocolab "
            "fieldnext_kit fieldnext_launch fieldnext_verify fieldnext_split"
        ),
        "benchmarks": (
            "vismetric17 data17 fit_field32 field32_all field32_person field32_coco "
            "field32_speed cocolab fieldnext_train fieldnext_loss"
        ),
    }.items():
        for module in modules.split():
            path = f"{folder}/{module}.py"
            files[path] = (ROOT / path).read_bytes()
    files["kit.json"] = encode({k: pack_cocolab.digest(v) for k, v in files.items()})
    pack_cocolab.archive(output, files)
    return {
        "file": output.name,
        "sha256": check(output),
        "bytes": output.stat().st_size,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("parent", "wheel", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--evaluator",
        type=Path,
        help="pycocotools 2.0.11 CPython 3.12 Linux x86-64 wheel",
    )
    source.add_argument("--lab", type=Path, help="Original VV-COCO-Lab.zip")
    print(json.dumps(build(**vars(parser.parse_args(argv))), indent=2))


if __name__ == "__main__":
    main()
