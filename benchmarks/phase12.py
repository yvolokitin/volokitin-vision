"""Paired object-scale and stride-four probe of the three frozen Pilot 11 baselines."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, __version__ as pillow_version

from . import sources12

HEIGHTS = (6, 8, 10, 12, 16, 24, 32)
VIEWS = (*map(str, HEIGHTS), "8to16")
PHASES = tuple((x, y) for y in range(4) for x in range(4))
POSITIONS = (*PHASES, (4, 4))
SHIFTS = (0, -24, 24)
SEEDS = (42, 17, 91)
SOURCES = "9750c03d82a9eb0de934fd7155e6215f9a590aef30f70a3f0d83bbd176bb8999"
STATES = {
    42: "74ea0b6aa9c7dae3ce82eacd2b62d2279c04a482c8aa6e3c6f96a67bb4025783",
    17: "f9ecc1b2a7caa9b0457a3d51cd25e693bc9c99989993098fbe0d2ebb63c809f2",
    91: "fa716f8a8a5b9994f1df8beadca97adc73f681e05d17683fd8a84b84b9d53fcf",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_table(path, records):
    rows = iter(records)
    first = next(rows)
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def render(image, row):
    """Resize the entire neighborhood once per scale. Pixel edges define the boxes."""
    h = row["h"]
    x, y = row["x"]+row["w"]/2, row["y"]+h/2
    if image.mode != "RGB" or h < 16 or min(x, y, image.width-x, image.height-y) < 12*h:
        raise ValueError("Insufficient source resolution or context")
    views = []
    for height in HEIGHTS:
        radius = 68*h/height
        area = x-radius, y-radius, x+radius, y+radius
        views.append(image.resize((136, 136), Image.Resampling.LANCZOS, box=area))
    # Reuse the very same pixels at height eight. No second read of the source.
    low = views[HEIGHTS.index(8)].crop((34, 34, 102, 102))
    views.append(low.resize((136, 136), Image.Resampling.BILINEAR))
    return np.stack([np.asarray(v) for v in views])


def crops(raster):
    """Translate by integer cropping only. Last crop is a full-stride control."""
    if raster.shape != (136, 136, 3) or raster.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB context")
    return np.stack([raster[4-y:132-y, 4-x:132-x] for x, y in POSITIONS])


def contexts(dataset, records):
    """Decode each selected frame once while preserving the original track order."""
    frames = defaultdict(list)
    for i, row in enumerate(records):
        frames[row["file_name"]].append((i, row))
    views = np.empty((len(records), len(VIEWS), 136, 136, 3), dtype=np.uint8)
    for name, items in frames.items():
        path = dataset/"valid"/name
        digest = sha(path)
        if any(row["sha256"] != digest for _, row in items):
            raise ValueError("Source changed during collection")
        with Image.open(path) as image:
            for i, row in items:
                views[i] = render(image, row)
    return views


def neighborhoods(raw):
    """Extract 3x3 central logits and two translated controls in row-major order."""
    import torch

    if tuple(raw.shape) != (len(POSITIONS), 5, 32, 32):
        raise ValueError("Unexpected stride or output shape")
    chunks = []
    for shift in SHIFTS:
        col = 16+shift//4
        # The final (4,4) input moves the target to the next grid cell.
        ordinary = raw[:-1, :, 15:18, col-1:col+2]
        check = raw[-1:, :, 16:19, col:col+3]
        chunks.append(torch.cat((ordinary, check)))
    return torch.stack(chunks, 1).permute(0, 1, 3, 4, 2).contiguous().numpy()


def stride_error(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite logits")
    delta = float(np.abs(values[:, :, 0]-values[:, :, -1]).max())
    if delta > 1e-4:
        raise ValueError(f"Full-cell translation changed local outputs by {delta}")
    return delta


def collect(dataset, masks, models, folder):
    import torch

    from . import scale11
    from volokitin_vision.datasets.coco import _load_split

    records = list(sources12.select(dataset, masks))
    write_table(folder/"sources.csv", records)
    if sha(folder/"sources.csv") != SOURCES:
        raise ValueError("Source tracks changed")
    _, train = _load_split((dataset/"train").resolve(strict=True))
    views = contexts(dataset, records)
    report = dict(format="vv-phase12/1", sources=SOURCES, pixels=hashlib.sha256(views).hexdigest(),
                  views=VIEWS, shifts=SHIFTS, positions=POSITIONS, torch=str(torch.__version__),
                  numpy=np.__version__, pillow=pillow_version, device="cpu", runs=[])
    with torch.inference_mode():
        for seed in SEEDS:
            model, info = scale11.restore(models/f"baseline-{seed}", train)
            if (info["seed"] != seed or model.method != "baseline" or info["steps"] != 3000
                    or info["train_sha256"] != scale11.TRAIN or info["final_sha256"] != STATES[seed]
                    or model.anchor != (8., 16.)):
                raise ValueError("Unexpected Pilot 11 reference")
            values = np.empty((*views.shape[:2], len(POSITIONS), len(SHIFTS), 3, 3, 5), np.float32)
            for i, track in enumerate(views):
                for j, raster in enumerate(track):
                    batch = torch.from_numpy(crops(raster)).permute(0, 3, 1, 2)
                    values[i, j] = neighborhoods(model(batch))
            delta = stride_error(values)
            path = folder/f"raw-{seed}.npy"
            np.save(path, values, allow_pickle=False)
            report["runs"].append(dict(seed=seed, state=info["final_sha256"], stride_error=delta,
                                       checkpoint=info["checkpoint_sha256"], raw=sha(path)))
            print(f"Seed {seed} · {len(records)} tracks · max stride error {delta:g}", flush=True)
    (folder/"manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


def new_folder(output, function, *args):
    """Publish a complete measurement only after every guard succeeds."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        function(*args, stage)
        stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "masks", "models", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    new_folder(args.output, collect, args.dataset, args.masks, args.models)


if __name__ == "__main__":
    main()
