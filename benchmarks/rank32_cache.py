"""Generate one frozen Lab 31 pass per VisDrone train image for Rank 32."""

from __future__ import annotations

import argparse
import json
import time
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from . import data17, lab31

ARCHIVE = "888b2f6fbe7d7aae0dbb8df96279092405c1a847651147697086d6e967fe7494"
NAMES = tuple(lab31.jobs())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_lab(archive):
    """Use only the portable f32 state of the verified, immutable application return."""
    if digest(archive) != ARCHIVE:
        raise ValueError("Wrong Pilot 31 archive")
    models = {}
    with ZipFile(archive) as z:
        for name, spec in lab31.jobs().items():
            job = json.loads(z.read(name + "/job.json"))
            raw = z.read(name + "/model.f32")
            if (
                job["spec"] != spec
                or sha256(raw).hexdigest() != job["report"]["f32_sha256"]
            ):
                raise ValueError("Unexpected proposal checkpoint")
            models[name] = lab31.decode_weights(
                raw, spec, job["report"]["model_sha256"]
            )
    return models


def validation(name):
    """Keep every numerical prefix together in this internal selection split."""
    prefix = "rank32:" + name.split("_")[0]
    return int.from_bytes(sha256(prefix.encode()).digest()[:2], "big") % 9 == 0


def partition(frames, hashes):
    seen = set()
    for hold in (True, False):
        group = [f for f in frames if validation(f.name) == hold]
        group.sort(key=lambda f: sha256(("order32:" + f.name).encode()).digest())
        j = 0
        for f in group:
            key = hashes[f.name]
            if key not in seen:
                yield f, NAMES[j % len(NAMES)], "select" if hold else "fit"
                seen.add(key)
                j += 1


def rgb(frame, fingerprint):
    raw = frame.path.read_bytes()
    if sha256(raw).hexdigest() != fingerprint:
        raise ValueError(f"Wrong train image: {frame.name}")
    with Image.open(BytesIO(raw)) as im:
        return np.array(im.convert("RGB"))


def propose(vis, archive, output):
    import torch

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    models = read_lab(archive)
    frames = data17.read_split(vis, "train")
    fingerprint, hashes = lab31._identity(frames)
    if fingerprint != lab31.TRAIN_SHA256:
        raise ValueError("Unexpected training data")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for i, (frame, name, split) in enumerate(partition(frames, hashes)):
        pixels = rgb(frame, hashes[frame.name])
        h, w = pixels.shape[:2]
        dets = lab31.predict(models[name], lab31.jobs()[name], pixels)
        values = np.asarray(
            [[*d.xyxy, d.score] for d in dets], dtype=np.float32
        ).reshape(-1, 5)
        path = output / (frame.name + ".npy")
        tmp = path.with_suffix(".partial.npy")
        np.save(tmp, values, allow_pickle=False)
        tmp.replace(path)
        records.append(
            {
                "name": frame.name,
                "proposals": digest(path),
                "source": hashes[frame.name],
                "model": name,
                "split": split,
                "width": w,
                "height": h,
                "count": len(values),
            }
        )
        if i in (0, 9) or (i + 1) % 100 == 0:
            print(
                i + 1,
                frame.name,
                split,
                name,
                round(time.perf_counter() - start, 3),
                flush=True,
            )
            (output / "progress.json").write_text(json.dumps(records))
    tmp = output / "manifest.partial.json"
    tmp.write_text(
        json.dumps({"archive": ARCHIVE, "train": fingerprint, "rows": records})
    )
    tmp.replace(output / "manifest.json")
    print("completed", len(records), round(time.perf_counter() - start, 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vis", "archive", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    propose(**vars(parser.parse_args()))
