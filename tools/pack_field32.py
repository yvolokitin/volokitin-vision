"""One-file offline VV Field app. Twelve-bit transport, FP32 inference.

The local exporter uses an audited wheel, a trusted Field checkpoint and the
frozen decoder recipes. Both branch selection and class projection happen
before delivery. Nothing in the application installs packages or downloads
weights. Use a Python environment with Pillow, NumPy, torch and torchvision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import torch

from volokitin_vision.detectors.field import VIS_NAMES, metadata
from volokitin_vision.detectors.field.decode import checked
from volokitin_vision.detectors.field.net import build, digest, load_record

LIMIT = 15 * 1024 * 1024
MAGIC = "vv-field-transport/1"
ENTRY = b"from field_transport import launch\nraise SystemExit(launch())\n"


def quantize(weights):
    """One max-absolute scale per output channel. Two 12-bit codes in three bytes."""
    if weights.dtype != torch.float32 or weights.ndim != 4:
        raise ValueError("Expected float32 convolution weights")
    array = weights.detach().cpu().contiguous().numpy().reshape(len(weights), -1)
    if not np.isfinite(array).all():
        raise ValueError("Non-finite weights")
    scale = np.abs(array).max(axis=1, keepdims=True) / 2047
    scale[scale == 0] = 1.0
    codes = np.rint(array / scale).clip(-2047, 2047).astype(np.int32).reshape(-1) + 2047
    if len(codes) % 2:
        codes = np.append(codes, np.int32(2047))
    lo, hi = codes[::2], codes[1::2]
    packed = np.stack([lo & 255, (lo >> 8) | ((hi & 15) << 4), hi >> 4], 1).astype(
        np.uint8
    )
    return tuple(weights.shape), torch.from_numpy(scale), torch.from_numpy(packed)


def restore_tensor(item):
    shape, scale, packed = item
    if (
        len(shape) != 4
        or not all(type(k) is int and k > 0 for k in shape)
        or tuple(scale.shape) != (shape[0], 1)
        or scale.dtype != torch.float32
        or packed.dtype != torch.uint8
        or tuple(packed.shape) != ((int(np.prod(shape)) + 1) // 2, 3)
        or not torch.isfinite(scale).all()
        or not (scale > 0).all()
    ):
        raise ValueError("Invalid packed convolution")
    low, middle, high = packed.numpy().astype(np.int32).T
    codes = np.stack(
        [low | ((middle & 15) << 8), (high << 4) | (middle >> 4)], 1
    ).reshape(-1)
    if np.max(codes) > 4094:
        raise ValueError("Invalid code")
    raw = (codes[: int(np.prod(shape))] - 2047).astype(np.float32).reshape(shape[0], -1)
    return torch.from_numpy((raw * scale.numpy()).reshape(shape))


def encode(record, recipes, source):
    build(record)
    metadata(record)
    ids = list(record.get("category_ids", range(1, len(record["names"]) + 1)))
    compact = {
        key: quantize(t) if t.ndim == 4 and key.endswith(".weight") else t
        for key, t in record["state"].items()
    }
    options = {mode: checked(recipes[mode]) for mode in ("fast", "quality")}
    out = BytesIO()
    torch.save(
        {
            "magic": MAGIC,
            "format": record["format"],
            "names": record["names"],
            "category_ids": ids,
            "step": record["step"],
            "source": source,
            "recipes": options,
            "weights": compact,
        },
        out,
    )
    return out.getvalue()


def extract(payload, mode, person):
    item = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if item["magic"] != MAGIC or mode not in ("fast", "quality"):
        raise ValueError("Wrong VV Field transport version or mode")
    tensors = {
        k: restore_tensor(x) if type(x) is tuple else x
        for k, x in item["weights"].items()
    }
    names = tuple(item["names"])
    return {
        "format": item["format"],
        "step": item["step"],
        "names": names,
        "category_ids": item.get("category_ids", list(range(1, len(names) + 1))),
        "source_sha256": item["source"],
        "transport": MAGIC,
        "recipe": checked(item["recipes"][mode]),
        "person": person and names == VIS_NAMES,
        "state": tensors,
    }


def pack(checkpoint, recipe, wheel, output):
    sha = digest(checkpoint)
    recipes = json.loads(recipe.read_bytes())
    if sha != recipes["sha256"]:
        raise ValueError("Different source model")
    blob = encode(load_record(checkpoint), recipes, sha)
    check = extract(blob, "fast", True)
    build(check)
    manifest = {
        "format": MAGIC,
        "source_sha256": sha,
        "wheel_sha256": digest(wheel),
        "payload_sha256": hashlib.sha256(blob).hexdigest(),
        "recipe_sha256": digest(recipe),
        "architecture": check["format"],
        "step": check["step"],
    }
    out = BytesIO()
    with ZipFile(out, "w") as archive, ZipFile(wheel) as installed:

        def add(key, content):
            archive.writestr(
                ZipInfo(key), content, compress_type=ZIP_DEFLATED, compresslevel=6
            )

        for key in sorted(installed.namelist()):
            if key.startswith("volokitin_vision/") and key.endswith(".py"):
                add(key, installed.read(key))
            if key.endswith(".dist-info/licenses/LICENSE"):
                add("LICENSE", installed.read(key))
        add("field_transport.py", Path(__file__).read_bytes())
        add("manifest.json", json.dumps(manifest, sort_keys=True).encode())
        add("weights.bin", blob)
        add("__main__.py", ENTRY)
    if out.tell() > LIMIT:
        raise ValueError("Archive exceeds 15 MiB")
    with output.open("xb") as target:
        target.write(out.getbuffer())
    return dict(**manifest, archive_sha256=digest(output), bytes=out.tell())


def launch():
    from volokitin_vision.cli import main
    from volokitin_vision.export.files import stage_outputs

    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(
            "VV Field | python -I VV-Field.zip predict IMAGE [--score .25] [--json FILE] [--overlay FILE]"
        )
        print("Commands: classes, predict, evaluate, train, unpack FILE")
        print(
            "VisDrone bundles default to person, add --multiclass for all ten classes. COCO bundles return all classes. Add --quality for multiple views."
        )
        print("Use --checkpoint FILE on another call to reopen a fine-tuned model.")
        return 0
    if argv[0] not in ("unpack", "predict", "evaluate", "train", "classes"):
        raise SystemExit("Unknown Field command")
    if any(v.split("=")[0] in ("--adapter", "--weights") for v in argv):
        raise SystemExit("Pass only the Field command and options")
    custom = any(v.split("=")[0] == "--checkpoint" for v in argv)
    if custom and (
        "--quality" in argv or "--multiclass" in argv or argv[0] == "unpack"
    ):
        raise SystemExit("A supplied checkpoint already contains its recipe")
    mode = "quality" if "--quality" in argv else "fast"
    person = "--multiclass" not in argv
    argv = [v for v in argv if v not in ("--quality", "--multiclass")]
    with TemporaryDirectory() as work:
        if not custom:
            with ZipFile(sys.argv[0]) as archive:
                manifest = json.loads(archive.read("manifest.json"))
                payload = archive.read("weights.bin")
            if hashlib.sha256(payload).hexdigest() != manifest["payload_sha256"]:
                raise SystemExit("Damaged VV Field transport")
            record = extract(payload, mode, person)
            if not person and record["names"] == ("person",):
                raise SystemExit("This is a person-only model")
            if argv[0] == "unpack":
                if len(argv) != 2:
                    raise SystemExit("Expected one new .pt filename")
                target = Path(argv[1]).expanduser()
                if target.suffix != ".pt":
                    raise SystemExit("Use .pt")
                with stage_outputs(checkpoint=target) as staged:
                    torch.save(record, staged["checkpoint"])
                print(json.dumps({"checkpoint": str(target), "sha256": digest(target)}))
                return 0
            model = Path(work) / "model.pt"
            torch.save(record, model)
            argv.extend(["--checkpoint", str(model)])
        sys.argv = [sys.argv[0], *argv, "--adapter", "field"]
        return main()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "recipe", "wheel", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    print(json.dumps(pack(**vars(parser.parse_args())), indent=2))
