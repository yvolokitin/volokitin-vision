"""Paired CPU stability checks on unchanged and degraded versions of one photo."""

import hashlib
import json
import time
from io import BytesIO

from PIL import Image, ImageEnhance, ImageFilter

from volokitin_vision.images import open_rgb
from volokitin_vision.tiling import iou

METHODS = {
    "whole": {"mode": "whole"},
    "tile640": {"mode": "tiled", "tile_size": 640, "overlap": 256},
    "tile448": {"mode": "tiled", "tile_size": 448, "overlap": 192},
}
CONDITIONS = ("contrast50", "blur2", "jpeg40")
LIMIT = 32


def inputs(path):
    if path.is_symlink():
        raise ValueError("Choose local photos without links")
    if not path.is_dir():
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError("Choose a local JPEG or PNG file")
        return [path]
    photos = sorted(
        p
        for p in path.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.is_file()
    )
    if not 1 <= len(photos) <= LIMIT or any(p.is_symlink() for p in photos):
        raise ValueError(f"Choose 1 to {LIMIT} local JPEG/PNG files, without links")
    return photos


def change(image, condition):
    if condition == "contrast50":
        return ImageEnhance.Contrast(image).enhance(0.5)
    if condition == "blur2":
        return image.filter(ImageFilter.GaussianBlur(radius=2))
    if condition == "jpeg40":
        with BytesIO() as data:
            image.save(data, format="JPEG", quality=40, subsampling=2)
            data.seek(0)
            with Image.open(data) as decoded:
                return decoded.convert("RGB")
    raise ValueError("Unknown perturbation")


def stability(clean, changed):
    """Match clean detections in score order to unused same-class predictions."""
    unused = dict(enumerate(changed))
    small = kept_small = 0
    for det in sorted(clean, key=lambda d: -d.score):
        x1, y1, x2, y2 = det.xyxy
        tiny = 20 <= x2 - x1 <= 30 and 20 <= y2 - y1 <= 30
        small += int(tiny)
        overlap, key = max(
            (
                (iou(det.xyxy, d.xyxy), -i)
                for i, d in unused.items()
                if d.category_id == det.category_id
            ),
            default=(0.0, 0),
        )
        if overlap >= 0.5:
            del unused[-key]
            kept_small += int(tiny)
    return {
        "clean": len(clean),
        "changed": len(changed),
        "matched": len(changed) - len(unused),
        "clean_20_30": small,
        "matched_20_30": kept_small,
    }


def predict(model, photo, method):
    start = time.perf_counter()
    result = model.predict(photo, **METHODS[method], batch_size=1, score=0.25)
    ms = round(1000 * (time.perf_counter() - start), 3)
    digest = hashlib.sha256(
        json.dumps(result.coco_results(1), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    stats = {"ms": ms, "sha256": digest, "views": len(result.stats["windows"])}
    return result.detections, stats


def load_photo(path, hashes, index):
    """Hash and decode the same bytes, including for the untimed warm-up."""
    paths = inputs(path)
    if len(paths) != len(hashes):
        raise ValueError("Comparison input changed")
    raw = paths[index].read_bytes()
    if hashlib.sha256(raw).hexdigest() != hashes[index]:
        raise ValueError("Comparison input changed")
    with Image.open(BytesIO(raw)) as image:
        if image.format not in ("JPEG", "PNG"):
            raise ValueError("Expected JPEG or PNG bytes")
        return open_rgb(image)


def compare(model, path, cycle, state):
    """Commit a complete six-call comparison or leave the previous pair intact."""
    hashes = state["plan"]["images"]
    turn, index = divmod(cycle - 1, len(hashes))
    repeat, kind = divmod(turn, len(CONDITIONS))
    condition = CONDITIONS[kind]
    source = load_photo(path, hashes, index)
    other = change(source, condition)
    key = f"{index}/{condition}"
    previous = state.get("pairs", {}).get(key)
    reference = state.get("pairs", {}).get(f"{index}/{CONDITIONS[0]}")
    methods = list(METHODS)
    offset = (repeat + kind + index) % len(methods)
    results = {}
    for method in methods[offset:] + methods[:offset]:
        pair = [source, other]
        reverse = (repeat + index + kind) % 2
        if reverse:
            pair.reverse()
        records = [predict(model, photo, method) for photo in pair]
        if reverse:
            records.reverse()
        (clean, base), (changed, trial) = records
        if (
            reference
            and reference["methods"][method]["base"]["sha256"] != base["sha256"]
        ):
            raise ValueError(f"Detection drift: {key}/{method}/clean")
        if previous:
            old = previous["methods"][method]
            if (base["sha256"], trial["sha256"]) != (
                old["base"]["sha256"],
                old["trial"]["sha256"],
            ):
                raise ValueError(f"Detection drift: {key}/{method}")
        results[method] = dict(stability(clean, changed), base=base, trial=trial)
    row = {
        "image_index": index,
        "size": list(source.size),
        "condition": condition,
        "repetitions": repeat + 1,
        "changed_first": bool(reverse),
        "methods": results,
    }
    state.setdefault("pairs", {})[key] = row
    return row
