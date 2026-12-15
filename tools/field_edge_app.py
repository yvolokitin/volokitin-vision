"""Offline VV Field Edge COCO-80 inference. Pass a photo and a fresh output directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch

from benchmarks import field_decoder_tiled as tiled
from benchmarks.field_decoder_bundle import Candidate
from benchmarks.field_decoder_data import adapter_for
from benchmarks.field_decoder_fit import restore
from tools.pack_field32 import extract
from volokitin_vision import Model
from volokitin_vision.detectors.device import resolve_device
from volokitin_vision.export import encode_json
from volokitin_vision.export.files import stage_outputs

# The public transport expands to the same tensors as parent.pt. torch.save
# metadata can differ across PyTorch versions, so retain the original binding.
EDGE_SHA = "b5b9b2d8ed6232fbd095e5b0c3546e9868080a7dab174d63c89c3e7fa82a3bb4"
PARENT_SHA = "777991c5ec4273ffa0a0a4fb9cfc7be3d33ec94added161d08820c273b3fcf2a"
HEAD_SHA = "796e0c49acda18150e2a26356bc8477f980f613a8ab6287020850860cf4a2c42"
PAYLOAD_SHA = "890ebe56a849c4ca83fd2474d6cc6a6ddf52d80a5268c42a13e330145eb28176"


def verified(archive, name, digest):
    if (
        archive.namelist().count(name) != 1
        or archive.getinfo(name).file_size > 15 * 2**20
    ):
        raise ValueError(f"Expected a single {name} payload")
    blob = archive.read(name)
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"Changed {name}")
    return blob


def load(path, device):
    with ZipFile(path) as archive:
        payload = verified(archive, "weights.bin", PAYLOAD_SHA)
        head = verified(archive, "head.pt", HEAD_SHA)
    with TemporaryDirectory() as tmp:
        parent_path = Path(tmp) / "parent.pt"
        torch.save(extract(payload, "fast", False), parent_path)
        parent = adapter_for(parent_path, device)
    decoder = restore(BytesIO(head), PARENT_SHA, parent.recipe).requires_grad_(False)
    return Candidate(
        parent, decoder, {"mode": "joint", "parent": PARENT_SHA, "head": HEAD_SHA}
    )


def run(app, image, output, device, classes, score, batch_size, whole, detail_size=640):
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a new --output directory")
    if not image.is_file() or not 0 <= score <= 1:
        raise ValueError("Expected an image file and --score in [0,1]")
    model = load(app, resolve_device(device))
    if whole:
        detector = Model(tiled.Adapter(model, EDGE_SHA))
        result = detector.predict(
            image, mode="whole", classes=classes, score=score, batch_size=1
        )
    else:
        result = tiled.predict(
            model,
            image,
            classes=classes,
            score=score,
            batch_size=batch_size,
            checkpoint_sha256=EDGE_SHA,
            detail_size=detail_size,
        )
    summary = {
        "model": "VV Field Edge",
        "weights_sha256": EDGE_SHA,
        "parameters": model.params,
        "mode": result.stats["mode"],
        "detail_size": None if whole else detail_size,
        "batch_size": 1 if whole else batch_size,
        "device": result.device,
        "size": [result.width, result.height],
        "classes": classes,
        "score_exclusive": score,
        "views": len(result.stats["windows"]),
        "calls": result.stats["calls"],
        "detections": len(result.detections),
        "people": sum(d.name == "person" for d in result.detections),
        "rgb_to_boxes_ms": result.stats["timings_ms"]["total"],
        "output": str(output),
    }
    output.mkdir(parents=True, exist_ok=False)
    with stage_outputs(
        json=output / "predictions.json",
        overlay=output / "overlay.jpg",
        summary=output / "summary.json",
    ) as staged:
        encode_json(staged["json"], result.to_dict())
        result.render_overlay().save(staged["overlay"], quality=95)
        encode_json(staged["summary"], summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device", default="auto", choices=("auto", "cpu", "mps", "cuda")
    )
    parser.add_argument(
        "--batch-size", type=int, default=1, choices=range(1, tiled.MAX_BATCH + 1)
    )
    parser.add_argument("--detail-size", type=int, default=640, choices=(640, 448))
    parser.add_argument(
        "--classes", nargs="+", help="COCO class names (default: all 80)"
    )
    parser.add_argument("--score", type=float, default=tiled.SCORE)
    parser.add_argument(
        "--whole", action="store_true", help="One 640 overview, without detail windows"
    )
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    try:
        report = run(Path(sys.argv[0]), **vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
