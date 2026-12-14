"""Portable CPU detector combining one Lab 31 pass and one Rank 32 head."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np
import torch

from volokitin_vision import register_adapter
from volokitin_vision.detectors import Category, Prediction

from . import lab31
from . import rank32 as rank
from .rank32_cache import ARCHIVE, NAMES, digest
from .rank32_patches import patches

FORMAT = "vv-lab-rank/32"
FILES = ("manifest.json", "lab.f32", "refiner.npz")


def _sha(data):
    return sha256(data).hexdigest()


def _validate_blend(blend):
    keys = {"object_weight", "base_weight", "gain"}
    if (
        type(blend) is not dict
        or set(blend) != keys
        or any(type(x) is not float or not 0 <= x <= 1 for x in blend.values())
    ):
        raise ValueError("Unexpected Rank 32 score settings")


def pack(archive, checkpoint, selection, output, job=rank.PRIMARY):
    if digest(archive) != ARCHIVE or job not in NAMES:
        raise ValueError("Unexpected source for Rank 32 export")
    selected = json.loads(selection.read_bytes())
    refiner = checkpoint.read_bytes()
    if selected["sha256"] != _sha(refiner):
        raise ValueError("Selection refers to a different checkpoint")
    rank.load(BytesIO(refiner))
    blend = selected["chosen"]["blend"]
    _validate_blend(blend)
    with ZipFile(archive) as z:
        info = json.loads(z.read(job + "/job.json"))
        raw = z.read(job + "/model.f32")
    state = info["report"]["model_sha256"]
    lab31.decode_weights(raw, lab31.jobs()[job], state)
    meta = {
        "format": FORMAT,
        "job": job,
        "lab_state": state,
        "lab_sha256": _sha(raw),
        "refiner_sha256": _sha(refiner),
        "blend": blend,
        "selection_sha256": digest(selection),
    }
    with ZipFile(output, "x") as out:
        for name, value in zip(
            FILES,
            (json.dumps(meta, sort_keys=True).encode(), raw, refiner),
            strict=True,
        ):
            out.writestr(ZipInfo(name), value)
    return digest(output)


def _candidate(folder, mode):
    from .rank32_select import blends, rank_key

    record = json.loads((folder / "fit.json").read_bytes())
    if (
        record["mode"],
        record["seed"],
        record["frames"],
        record["steps"],
        record["batch"],
    ) != (mode, 42, 6132, 18000, 128):
        raise ValueError("Unexpected Rank 32 fit")
    candidates = []
    for step, item in zip((6000, 12000, 18000), record["checkpoints"], strict=True):
        cp = folder / f"step-{step}.npz"
        path = folder / f"select-{step}.json"
        entry = json.loads(path.read_bytes())
        if (
            item != {"step": step, "filename": cp.name, "digest": digest(cp)}
            or entry["file"] != cp.name
            or entry["sha256"] != item["digest"]
            or entry["mode"] != mode
            or entry["select_inputs"] != record["input_sha256"]
            or (entry["groups"], entry["frames"]) != (25, 337)
            or list(blends()) != [r["blend"] for r in entry["tried"]]
            or max(entry["tried"], key=lambda r: rank_key(r["metrics"]))
            != entry["chosen"]
        ):
            raise ValueError("Incomplete Rank 32 selection")
        candidates.append((rank_key(entry["chosen"]["metrics"]), cp, path))
    return (
        max(candidates, key=lambda a: a[0]),
        record["input_sha256"],
        record["history"][-1]["draws"],
    )


def freeze(archive, dual, local, output):
    """Lock the primary checkpoint on the 2 x 3 x 36 train-selection results."""
    a, b = _candidate(dual, "dual"), _candidate(local, "local")
    if a[1:] != b[1:]:
        raise ValueError("Unpaired Rank 32 input data or draw streams")
    _, checkpoint, selection = max((a[0], b[0]), key=lambda r: r[0])
    return str(checkpoint), pack(archive, checkpoint, selection, output)


def unpack(path):
    if path.stat().st_size > 2_000_000:
        raise ValueError("Oversized Rank 32 checkpoint")
    try:
        with ZipFile(path) as z:
            if (
                tuple(z.namelist()) != FILES
                or sum(f.file_size for f in z.infolist()) > 2_000_000
            ):
                raise ValueError("Unexpected Rank 32 package")
            record, raw, head = [z.read(f) for f in FILES]
        info = json.loads(record)
        if (
            info["format"] != FORMAT
            or info["job"] not in NAMES
            or info["lab_sha256"] != _sha(raw)
            or info["refiner_sha256"] != _sha(head)
        ):
            raise ValueError("Unexpected Rank 32 hashes")
        _validate_blend(info["blend"])
        spec = lab31.jobs()[info["job"]]
        model = lab31.decode_weights(raw, spec, info["lab_state"])
        with ZipFile(BytesIO(head)) as inner:
            if (
                len(set(inner.namelist())) != len(inner.namelist())
                or sum(f.file_size for f in inner.infolist()) > 2_000_000
            ):
                raise ValueError("Unexpected Rank 32 state")
        return model, rank.load(BytesIO(head)), info
    except (
        OSError,
        EOFError,
        KeyError,
        TypeError,
        RuntimeError,
        BadZipFile,
        ValueError,
    ) as e:
        raise ValueError("Invalid Rank 32 checkpoint") from e


class Detector:
    backend = "VV Lab + Rank"
    version = "32"
    categories = (Category(1, "person", 0),)
    max_detections = 500
    fixed_inference = (4, 0.5)
    device = "cpu"
    dtype = "float32"

    def __init__(self, path):
        self.base, self.refiner, self.meta = unpack(path)
        self.spec = lab31.jobs()[self.meta["job"]]
        self.weights_sha256 = digest(path)

    def synchronize(self):
        pass  # CPU tensors.

    def frame_stats(self):
        return {
            "rank32_base": self.meta["job"],
            "rank32_mode": self.refiner.mode,
            "rank32_blend": self.meta["blend"],
        }

    def stages(self, image):
        pixels = np.asarray(image)
        original = lab31.predict(self.base, self.spec, pixels)
        p = np.asarray([[*d.xyxy, d.score] for d in original], np.float32).reshape(
            -1, 5
        )
        z = rank.infer(
            self.refiner, p, patches(pixels, p, local=self.refiner.mode == "local")
        )
        return p, rank.adjust(p, z, pixels.shape, **self.meta["blend"])

    def predict_frame(self, image, score):
        _, adjusted = self.stages(image)
        return [
            Prediction(0, float(row[4]), tuple(map(float, row[:4])))
            for row in adjusted
            if row[4] > score
        ]


def create(*, checkpoint, device, weights):
    if checkpoint is None or weights is not None or device not in ("auto", "cpu"):
        raise ValueError("Rank 32 requires a trusted local --checkpoint and CPU")
    return Detector(Path(checkpoint).expanduser())


if __name__ == "__main__":
    from volokitin_vision.cli import main

    torch.set_num_threads(3)
    if sys.argv[1:2] == ["freeze"]:
        parser = argparse.ArgumentParser(
            description="Freeze the primary Rank 32 detector"
        )
        for key in ("archive", "dual", "local", "output"):
            parser.add_argument("--" + key, type=Path, required=True)
        print(freeze(**vars(parser.parse_args(sys.argv[2:]))))
    elif sys.argv[1:2] == ["pack"]:
        parser = argparse.ArgumentParser(description="Export a single Rank 32 detector")
        for key in ("archive", "checkpoint", "selection", "output"):
            parser.add_argument("--" + key, type=Path, required=True)
        parser.add_argument("--job", choices=NAMES, default=rank.PRIMARY)
        print(pack(**vars(parser.parse_args(sys.argv[2:]))))
    else:
        register_adapter("rank32", create)
        raise SystemExit(main())
