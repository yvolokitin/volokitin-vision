"""Evaluate the frozen Pilot 22 vote head on native frames and a second detector."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from volokitin_vision import load_model
from volokitin_vision.detectors import Detection
from volokitin_vision.tiling import grid
from volokitin_vision.tiling.seams import seam_nms

from . import baselines18, detail09, full14, fusion21, votes22
from .transfer09 import sha
from .vision17 import write


def propose(image, adapter, detector):
    if detector == "vis":
        all_rows = fusion21.proposals(adapter, image)
        return all_rows[np.isin(all_rows[:, 5], [0, 1]) & (all_rows[:, 2:4] > all_rows[:, :2]).all(1)]
    if detector != "rf":
        raise ValueError("Unexpected base detector")
    views = fusion21.windows(*image.size)
    crops = [image.crop(x) for x in views]
    rows = []
    for i, (pred, view) in enumerate(zip(adapter.predict_batch(crops, 0., input_size=640), views, strict=True)):
        for p in pred:
            if p.head_index == 1:
                x, y, r, b = p.xyxy
                if x < r and y < b:
                    rows.append((x+view[0], y+view[1], r+view[0], b+view[1], p.score, 0, i))
    return np.asarray(rows, dtype=np.float64).reshape(-1, 7)


def extract(root, output, adapter, detector):
    """Save 1+4 proposals per 1024 window. The VisDrone adapter stays private."""
    if detector == "rf" and adapter.weights_sha256 != baselines18.WEIGHTS["rf"]:
        raise ValueError("Expected RF-DETR Small COCO weights")
    output.mkdir(parents=True, exist_ok=False)
    for domain in baselines18.COHORTS:
        path = output/domain
        path.mkdir()
        images = []
        data = baselines18.dataset(root, domain)
        for i, frame in enumerate(data.valid):
            image = Image.fromarray(detail09._pixels(frame))
            regions = grid(*image.size, 1024, 192)
            if not i:
                propose(image.crop(regions[0]), adapter, detector)
            adapter.synchronize()
            before = time.perf_counter()
            arrays = [propose(image.crop(window), adapter, detector) for window in regions]
            adapter.synchronize()
            elapsed = (time.perf_counter()-before)*1e3
            target = path/f"{frame.image_id}.npz"
            np.savez(target, *arrays)
            images.append(dict(image_id=frame.image_id, hash=frame.pixel_sha256, size=image.size,
                               windows=regions, file_sha256=sha(target), ms=elapsed))
            print(detector, domain, i+1, len(data.valid), round(elapsed), flush=True)
        write(path/"manifest.json", dict(detector=detector, device=adapter.device, backend=adapter.backend,
                                        version=adapter.version, weights=adapter.weights_sha256, images=images))


def load_heads(train, fits):
    result = {}
    manifest = sha(train/"manifest.json")
    for seed in fusion21.SEEDS:
        for mode in ("single", "cross"):
            result[f"{mode}-{seed}"] = votes22.restore(fits, mode, seed, manifest)
    return result


def project(rows, tile, window):
    x, y, r, b = window
    out = []
    for l, t, right, bottom, score, *_ in rows.tolist():
        box = max(x, x+l), max(y, y+t), min(r, x+right), min(b, y+bottom)
        if box[0] < box[2] and box[1] < box[3]:
            out.append(Detection(1, "person", score, box, tile, tuple(window)))
    return out


def resolve(arrays, windows, heads, *, only_head=False):
    controls = () if only_head else ("whole", "nms", "weighted")
    variants = {key: [] for key in (*controls, *heads)}
    for tile, (window, rows) in enumerate(zip(windows, arrays, strict=True)):
        w, h = window[2]-window[0], window[3]-window[1]
        if (rows.ndim != 2 or rows.shape[1] != 7 or not np.isfinite(rows).all()
                or not np.isin(rows[:, 6], np.arange(5)).all() or not np.isin(rows[:, 5], (0, 1)).all()
                or np.any(rows[:, 2:4] <= rows[:, :2]) or np.any((rows[:, 4] < 0) | (rows[:, 4] > 1))):
            raise ValueError("Invalid native candidates")
        if not only_head:
            variants["whole"].extend(project(rows[rows[:, 6] == 0], tile, window))
        if not (rows[:, 4] > .005).any():
            continue
        data = votes22.features(rows, (w, h))
        if not only_head:
            variants["nms"].extend(project(data[0], tile, window))
            variants["weighted"].extend(project(votes22.refine(data, (w, h)), tile, window))
        for name, (head, _) in heads.items():
            variants[name].extend(project(votes22.refine(data, (w, h), head), tile, window))
    return {k: sorted(seam_nms(v, .5), key=lambda d: -d.score)[:500] for k, v in variants.items()}


def evaluate(root, folder, detector, train, fits, output):
    heads = load_heads(train, fits)
    source = json.loads((train/"manifest.json").read_bytes())
    output.mkdir(parents=True, exist_ok=False)
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        path = folder/domain
        meta = json.loads((path/"manifest.json").read_bytes())
        expected = source["weights"] if detector == "vis" else baselines18.WEIGHTS["rf"]
        if meta["weights"] != expected or meta["detector"] != detector:
            raise ValueError("Unexpected source detector")
        methods = {}
        for record, frame in zip(meta["images"], data.valid, strict=True):
            target = path/f"{frame.image_id}.npz"
            windows = grid(frame.width, frame.height, 1024, 192)
            if (record["image_id"] != frame.image_id or record["hash"] != frame.pixel_sha256
                    or record["file_sha256"] != sha(target) or record["size"] != [frame.width, frame.height]
                    or list(map(tuple, record["windows"])) != windows):
                raise ValueError("Observation identity mismatch")
            with np.load(target, allow_pickle=False) as archive:
                if archive.files != [f"arr_{i}" for i in range(len(windows))]:
                    raise ValueError("Wrong number of windows")
                forecasts = resolve(archive.values(), windows, heads)
            for name, dets in forecasts.items():
                methods.setdefault(name, {})[frame.image_id] = dets
        dest = output/domain
        dest.mkdir()
        for name, predicted in methods.items():
            groups = full14.summarize(data.valid, predicted, data.categories)
            file = dest/f"{name}.jsonl"
            with file.open("x") as stream:
                for f in data.valid:
                    row = dict(image_id=f.image_id, pixel_sha256=f.pixel_sha256, width=f.width, height=f.height,
                               detections=[asdict(v) for v in predicted[f.image_id]])
                    print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            stats = heads[name][1] if name in heads else None
            write(file.with_suffix(".json"), dict(fit=stats, predictions=sha(file), groups=groups,
                                                   source=sha(path/"manifest.json")))
            print(detector, domain, name, groups["all"]["ap"]*100, groups["all"]["ap_small"]*100, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, keys in (("extract", ("root", "weights", "output")),
                         ("evaluate", ("root", "folder", "train", "fits", "output"))):
        command = sub.add_parser(action)
        for key in keys:
            command.add_argument("--"+key, type=Path, required=True)
        if action == "evaluate":
            command.add_argument("--detector", required=True, choices=("rf", "vis"))
        else:
            command.add_argument("--device", default="auto")
    args = vars(parser.parse_args())
    torch.set_num_threads(1)
    if args.pop("action") == "extract":
        adapter = load_model(weights=args.pop("weights"), device=args.pop("device")).adapter
        extract(**args, adapter=adapter, detector="rf")
    else:
        evaluate(**args)
