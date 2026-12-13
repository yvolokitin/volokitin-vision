"""Raw, pre-threshold car candidates for auditing. Timings use a separate uncached pass."""
import os
import random

import numpy as np
from PIL import Image

from .infer import device_sync
from .paths import DATA
from .selector import heatmap, load_weights
from .windows03 import LABELS, propose, selector_for

RUNS = {"v1": "m4-pilot01-selector", "v2": "m4-selector108"}
IMAGES = DATA / "songdo-v2/train/images"


def digest(path):
    with path.open("rb") as stream:
        import hashlib
        return hashlib.file_digest(stream, "sha256").hexdigest()


def models(baseline, device, seed):
    sync = device_sync(device)
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    import json
    manifest = json.loads((baseline / "baseline.json").read_bytes())
    ckpt = DATA / "weights" / manifest["detector_file"]
    if digest(ckpt) != manifest["detector_sha256"]:
        raise ValueError(f"Incorrect RF-DETR Small checkpoint {ckpt}")
    os.environ["RF_HOME"] = str(ckpt.parent)
    from rfdetr import RFDETRSmall
    selectors = {}
    for key, run in RUNS.items():
        path = baseline / "runs" / run / "selector.pt"
        if digest(path) != manifest["selectors"][run]["sha256"]:
            raise ValueError(f"Changed selector {run}")
        selectors[key] = load_weights(path)
    return RFDETRSmall(device=device), selectors, sync


def capture(model, image, side, x, y):
    """Same conversion as vv.compare.predict, retaining even low-confidence car candidates."""
    det = model.predict(image.crop((x, y, x + side, y + side)), threshold=0.)
    names = det.data.get("class_name")
    keep = (np.asarray(names) == "car") if names is not None else (det.class_id == 3)
    boxes = np.clip(det.xyxy[keep] + np.array([x, y, x, y]), 0, [*image.size, *image.size])
    valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    return np.column_stack((boxes, det.confidence[keep]))[valid]


def plans(size, heats):
    return {key: propose(key, *size, heats.get(selector_for(key))) for key in LABELS}


def assemble(chunks, side, origins):
    all_rows = np.concatenate([chunks[f"{side}_{x}_{y}"] for x, y in origins])
    return all_rows[np.argsort(-all_rows[:, 4], kind="stable")]


def read_npz(path):
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def _save(path, data, writer):
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as file:
        writer(file, **data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def raw_pass(model, selectors, rows, out):
    """Run each unique crop once. No boxes, gains, precision or scores used in placement."""
    for subdir in ("heat", "candidates"):
        (out / subdir).mkdir(exist_ok=True)
    for i, row in enumerate(rows):
        name = f"{row['id']:05}.npz"
        hp, cp = out / "heat" / name, out / "candidates" / name
        if hp.is_file() and cp.is_file():
            continue
        with Image.open(IMAGES / row["file_name"]) as photo:
            rgb = photo.convert("RGB")
        if hp.exists():
            heats = read_npz(hp)
        else:
            heats = {k: heatmap(net, rgb) for k, net in selectors.items()}
            _save(hp, heats, np.savez)
        views = sorted({(side, x, y) for side, origins in plans(rgb.size, heats).values()
                        for x, y in origins})
        chunks = {f"{s}_{x}_{y}": capture(model, rgb, s, x, y) for s, x, y in views}
        _save(cp, chunks, np.savez_compressed)
        if i % 10 == 0:
            print(f"Raw crops {i+1}/{len(rows)} · {name} · {len(views)}", flush=True)
