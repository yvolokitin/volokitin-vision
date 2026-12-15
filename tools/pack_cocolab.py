"""Build the COCO-only continuation kit with one pinned, portable VV Field parent."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.night09 import encode, sha

ROOT = Path(__file__).resolve().parents[1]
PARENT = "c1e54f333237c9940d947680b8bfa671f4b1422f8427265489c80409f48777d5"
COCO_WHEEL = "a82d1c9ed83f75da0b3f244f2a3cf559351a283307bd9b79a4ee2b93ab3231dd"
LIMIT = 15 * 2**20
ENTRY = b"from tools.launch_cocolab import main\nraise SystemExit(main())\n"
JOBS = {
    "base": (False, 0.0),
    "rank": (False, 0.65),
    "wide": (True, 0.0),
    "wide-rank": (True, 0.65),
}
STEPS = 150_000
LABELS = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
MANIFEST = "a6b922511780aeb4d36fc52cef4334f1cc327b655c15996f87d77274ae8af1b5"
TRAIN = {
    "steps": STEPS,
    "finish": 15000,
    "side": 640,
    "seed": 91,
    "workers": 2,
    "lr": 0.00036,
    "save": 2500,
    "plan": "coco80",
    "compact": True,
    "bf16": True,
    "coco_crops": "paired",
}
# Fix both inference recipes before training. Only the single view is scored on the station.
DECODE = {"quality": 1.0, "iou": 0.52, "vote": 0.6, "power": 3.0}
RECIPES = {
    "fast": dict(views=[[1.0, 0]], **DECODE),
    "quality": dict(
        views=[[s, flip] for s in (0.55, 0.75, 1.35) for flip in (0, 1)],
        consensus="soft-v1",
        **DECODE,
    ),
}


def plan():
    return {
        "format": "vv-coco-lab/1",
        "source": PARENT,
        "evaluator": COCO_WHEEL,
        "train": TRAIN,
        "recipes": RECIPES,
        "jobs": {
            name: {"wide": wide, "rank_mix": mix} for name, (wide, mix) in JOBS.items()
        },
    }


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trial_id(identity, job):
    return digest(encode([identity, job, plan()]))


def validate(row, job, identity):
    """Check trial, COCO protocol and all cross-file references before accepting a return."""
    m = row["evaluation"]
    b = row["transport"]
    files = row["files"]
    model = f"VV-COCO-{job}.zip"
    packed = f"VV-COCO-{job}.bin"
    if (
        set(files) != {model, packed, "portable.pt", "predictions.jsonl"}
        or any(not re.fullmatch("[0-9a-f]{64}", v) for v in files.values())
        or row["kit_sha256"] != identity
        or row["job"] != job
        or row["trial_id"] != trial_id(identity, job)
        or row["checkpoint_step"] != 76000 + STEPS
        or row["parameters"] != (9838084 if JOBS[job][0] else 9580431)
        or row["speed"]["frames"] != 256
        or row["versions"]["pycocotools"] != "2.0.11"
        or m["recipe"] != RECIPES["fast"]
        or m["category"] != "COCO-80"
        or m["maxDets"] != 100
        or m["labels_sha256"] != LABELS
        or m["device"] != "cuda"
        or m["frames"] != 5000
        or b["frames"] != 5000
        or not 0 < b["detections"] <= 500000
        or b["packed_bytes"] != 25038 + 21 * b["detections"]
        or b["predictions_sha256"] != files["predictions.jsonl"]
        or b["packed_sha256"] != files[packed]
        or m["predictions_sha256"] != files["predictions.jsonl"]
        or m["checkpoint_sha256"] != files["portable.pt"]
    ):
        raise ValueError(f"Inconsistent COCO trial {job}")
    expected = [
        "AP",
        "AP50",
        "AP75",
        "AP_S",
        "AP_M",
        "AP_L",
        "AR1",
        "AR10",
        "AR100",
        "AR_S",
        "AR_M",
        "AR_L",
    ]
    if set(m["metrics"]) != set(expected) or not all(
        0 <= v <= 100 for v in m["metrics"].values()
    ):
        raise ValueError(f"Invalid COCO metrics for {job}")


def archive(path, content):
    with ZipFile(path, "x") as z:
        for name, data in sorted(content.items()):
            z.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED, compresslevel=6)
    if path.stat().st_size > LIMIT:
        raise ValueError(f"{path.name} exceeds mail limit")


def check(app):
    if app.stat().st_size > LIMIT:
        raise ValueError("Unexpected kit size")
    with ZipFile(app) as z:
        expected = json.loads(z.read("kit.json"))
        if (
            len(z.namelist()) != len(expected) + 1
            or set(z.namelist()) != set(expected) | {"kit.json"}
            or z.read("__main__.py") != ENTRY
            or json.loads(z.read("plan.json")) != plan()
            or expected["evaluator.whl"] != COCO_WHEEL
            or any(digest(z.read(n)) != h for n, h in expected.items())
        ):
            raise ValueError("Broken COCO Lab kit")
    return sha(app)


def build(checkpoint, wheel, evaluator, output):
    from tools.pack_field32 import encode as compress
    from tools.pack_field32 import extract
    from volokitin_vision.detectors.field import multi
    from volokitin_vision.detectors.field.net import build as restore
    from volokitin_vision.detectors.field.net import load_record

    if sha(checkpoint) != PARENT or sha(evaluator) != COCO_WHEEL:
        raise ValueError("Wrong COCO parent or evaluator")
    record = load_record(checkpoint)
    if (
        record["format"] != multi.FORMAT
        or record["step"] != 76000
        or len(record["names"]) != 80
    ):
        raise ValueError("Unexpected COCO checkpoint")
    payload = compress(record, RECIPES, PARENT)
    restore(extract(payload, "fast", False))
    files = {
        "__main__.py": ENTRY,
        "tools/__init__.py": b"",
        "benchmarks/__init__.py": b"",
        "weights.bin": payload,
        "plan.json": encode(plan()),
        "evaluator.whl": evaluator.read_bytes(),
        "source-wheel.sha256": sha(wheel).encode(),
    }
    with ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("volokitin_vision/") and name.endswith(".py"):
                data = z.read(name)
                if data != (ROOT / "src" / name).read_bytes():
                    raise ValueError(f"Stale wheel file {name}")
                files[name] = data
            elif name.endswith(".dist-info/licenses/LICENSE"):
                files["LICENSE"] = z.read(name)
    if "LICENSE" not in files:
        raise ValueError("Missing license")
    for folder, modules in {
        "tools": "night09 launch17 launch29 bundle31 launch31 pack_field32 pack_cocolab cocolab_data cocolab_results launch_cocolab",
        "benchmarks": "vismetric17 data17 fit_field32 field32_all field32_person field32_coco field32_speed cocolab",
    }.items():
        for module in modules.split():
            path = f"{folder}/{module}.py"
            files[path] = (ROOT / path).read_bytes()
    files["kit.json"] = encode({k: digest(v) for k, v in files.items()})
    archive(output, files)
    return {
        "file": output.name,
        "sha256": check(output),
        "bytes": output.stat().st_size,
    }


def portable(app, record, source, output):
    """Emit the deployable model without the launcher's training data code or evaluator."""
    from tools import pack_field32 as transport

    blob = transport.encode(record, RECIPES, source)
    with ZipFile(app) as z:
        files = {
            n: z.read(n)
            for n in z.namelist()
            if n.startswith("volokitin_vision/") or n == "LICENSE"
        }
        files.update(
            {
                "__main__.py": transport.ENTRY,
                "field_transport.py": z.read("tools/pack_field32.py"),
                "weights.bin": blob,
                "manifest.json": encode(
                    {
                        "format": transport.MAGIC,
                        "source_sha256": source,
                        "payload_sha256": digest(blob),
                        "wheel_sha256": z.read("source-wheel.sha256").decode(),
                        "architecture": record["format"],
                        "recipe_sha256": digest(encode(RECIPES)),
                        "step": record["step"],
                    }
                ),
            }
        )
    archive(output, files)
    with ZipFile(output) as z:
        return transport.extract(z.read("weights.bin"), "fast", False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "wheel", "evaluator", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(build(**vars(p.parse_args())), indent=2))
