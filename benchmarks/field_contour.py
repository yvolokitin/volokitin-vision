"""A single-backbone proposal head with features on both sides of each box edge."""

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.export import write_json

from .field32_bootstrap import require
from .field51 import prepare, read_cache
from .field51_head import WIDTH
from .field_vote_lab import records

# Endpoints sample outside a box. The next two taps sample just inside it.
TAPS = np.array([-0.10, 0.10, 0.50, 0.90, 1.10], np.float32)
CHANNELS = (48, 80, 96, 96)
COUNT = 128
TRAIN_COUNT = 64
FORMAT = "vv-field-contour/1"


def level_ids(d):
    # Strides 4, 8, 16, 32. Match the Wide scale bands in the overlap region.
    size = np.sqrt((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]))
    return np.searchsorted([38.0, 90.0, 200.0], size).astype(np.int64)


def sample_map(pixels, boxes, stride):
    """Bilinear samples at grid centres with a 64-pixel halo."""
    h, w, _ = pixels.shape
    x, y, r, b = boxes.T

    def grid(a, b):
        return (a[:, None] + (b - a)[:, None] * TAPS[None] + 64) / stride - 0.5

    u = grid(x, r)[:, None, :].clip(0, w - 1)
    v = grid(y, b)[:, :, None].clip(0, h - 1)
    i, j = u.astype(np.int32), v.astype(np.int32)
    dx, dy = (
        (u - i).astype(np.float32)[..., None],
        (v - j).astype(np.float32)[..., None],
    )
    right, bottom = np.minimum(i + 1, w - 1), np.minimum(j + 1, h - 1)
    top = pixels[j, i] * (1 - dx) + pixels[j, right] * dx
    low = pixels[bottom, i] * (1 - dx) + pixels[bottom, right] * dx
    return top * (1 - dy) + low * dy


def gather(maps, boxes):
    levels = level_ids(boxes)
    out = np.zeros((len(boxes), 5, 5, 96), np.float16)
    for k, (tensor, c) in enumerate(zip(maps, CHANNELS, strict=True)):
        stride = 4 << k
        require(
            tuple(tensor.shape) == (1, c, 768 // stride, 768 // stride),
            "Unexpected pyramid",
        )
        ids = np.nonzero(levels == k)[0]
        if len(ids):
            pix = tensor[0].permute(1, 2, 0).detach().cpu().numpy()
            out[ids, :, :, :c] = sample_map(pix, boxes[ids, :4], stride)
    require(np.isfinite(out).all(), "Non-finite visual features")
    return out, levels


class Contour(nn.Module):
    """A shared point projection followed by a spatial MLP and a class embedding."""

    def __init__(self):
        super().__init__()
        self.points = nn.Sequential(nn.Linear(96, 32), nn.LayerNorm(32), nn.SiLU())
        self.classes = nn.Embedding(80, 12)
        self.level = nn.Embedding(4, 8)
        self.readout = nn.Sequential(
            nn.Linear(25 * 32 + WIDTH + 20, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 96),
            nn.SiLU(),
            nn.Linear(96, 5),
        )
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, pixels, x, level, cls):
        z = self.points(pixels).flatten(1)
        return self.readout(torch.cat([z, x, self.level(level), self.classes(cls)], 1))


@torch.inference_mode()
def live_inputs(adapter, image):
    """Reuse the actual feature pyramid. Do not send crops back through the backbone."""
    require(
        max(image.size) <= 640 and image.mode == "RGB", "Expected COCO-sized RGB image"
    )
    maps = []

    def capture(_, args):
        maps.append(args[0])

    handles = [h.register_forward_pre_hook(capture) for h in adapter.net.heads]
    try:
        raw = decode.proposals(adapter.net, image)
    finally:
        for h in handles:
            h.remove()
    require(len(maps) == 4, "Expected one forward and four prediction levels")
    d, x = prepare(raw, image.size, adapter.recipe)
    d, x = d[:COUNT], x[:COUNT]
    pixels, levels = gather(maps, d)
    return d, x, pixels, levels, raw


def cache_split(args, adapter, split):
    """Recompute and cross-check predictions while capturing features, one image at a time."""
    m, proposals, data = read_cache(args.root, args.cache, split)
    del data
    require(
        adapter.weights_sha256 == m["checkpoint_sha256"]
        and adapter.recipe == m["recipe"],
        "Mismatched cache parent",
    )
    folder = args.output / split
    folder.mkdir(parents=True, exist_ok=False)
    cap = TRAIN_COUNT if split == "train2017" else COUNT
    shape = (len(m["images"]), cap)
    pix = np.lib.format.open_memmap(
        folder / "patches.npy", "w+", np.float16, (*shape, 5, 5, 96)
    )
    rows = np.lib.format.open_memmap(
        folder / "rows.npy", "w+", np.float32, (*shape, WIDTH + 7)
    )
    counts = []
    begin = time.monotonic()
    for i, (key, size, raw) in enumerate(records(m, proposals)):
        root = args.train if split == "train2017" else args.root / split
        with Image.open(root / f"{key:012d}.jpg") as im:
            require(im.size == size, "Unexpected source dimensions")
            d, x, v, levels, det = live_inputs(adapter, im.convert("RGB"))
        require(np.array_equal(raw, det), f"Changed single-pass proposals at {key}")
        n = min(cap, len(d))
        pix[i, :n] = v[:n]
        rows[i, :n] = np.column_stack((d[:n], levels[:n], x[:n]))
        counts.append(n)
        if (i + 1) % 256 == 0:
            print(
                split,
                i + 1,
                len(m["images"]),
                round(time.monotonic() - begin, 1),
                flush=True,
            )
    pix.flush()
    rows.flush()
    del pix, rows
    write_json(
        folder / "manifest.json",
        {
            "format": FORMAT,
            "counts": counts,
            "parent_sha256": adapter.weights_sha256,
            "proposals_manifest_sha256": digest(args.cache / split / "manifest.json"),
            "patches_sha256": digest(folder / "patches.npy"),
            "rows_sha256": digest(folder / "rows.npy"),
        },
    )


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "cache", "output", "checkpoint", "train"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    parser.add_argument(
        "--split",
        nargs="+",
        choices=("train2017", "val2017"),
        default=["train2017", "val2017"],
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    adapter = load_model(
        "field", checkpoint=args.checkpoint, device=args.device
    ).adapter
    for split in args.split:
        cache_split(args, adapter, split)


if __name__ == "__main__":
    main()
