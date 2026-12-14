"""COCO crops with traceable labels and explicit treatment of small fragments."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..tiling import grid
from .coco import ANNOTATIONS, Dataset, Frame, pixel_digest, read_frame


def _save(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _source(frame, root):
    return {
        "image_id": frame.image_id, "file_name": str(frame.path.relative_to(root)),
        "width": frame.width, "height": frame.height, "groups": dict(frame.groups),
        "pixel_sha256": frame.pixel_sha256,
        "objects": [
            {"id": aid, "category_id": cid, "xyxy": box}
            for aid, (cid, box) in zip(frame.annotation_ids, frame.boxes, strict=True)
        ],
    }


def _too_small(w, h, crop, min_side, input_size):
    if min(w, h) < min_side:
        return "min_side"
    if input_size is not None:
        left, top, right, bottom = crop
        if w * input_size < right - left or h * input_size < bottom - top:
            return "subpixel_input"
    return None


def _labels(crop, frame, min_side, min_visibility, input_size=None):
    left, top, right, bottom = crop
    labels, excluded, protected = [], [], []
    for aid, (cid, (x1, y1, x2, y2)) in zip(frame.annotation_ids, frame.boxes, strict=True):
        x, y = max(x1, left), max(y1, top)
        x_end, y_end = min(x2, right), min(y2, bottom)
        w, h = x_end - x, y_end - y
        if w <= 0 or h <= 0:
            continue
        visibility = w * h / ((x2 - x1) * (y2 - y1))
        pixels = (math.floor(x) - left, math.floor(y) - top,
                  math.ceil(x_end) - left, math.ceil(y_end) - top)
        reason = _too_small(w, h, crop, min_side, input_size)
        if reason or visibility < min_visibility:
            excluded.append({
                "source_annotation_id": aid, "visibility": visibility,
                "reason": reason or "min_visibility",
                "mask_xyxy": pixels,
            })
        else:
            labels.append((aid, cid, [x - left, y - top, w, h]))
            protected.append((x, y, x_end, y_end))
    return labels, excluded, protected


def _crop(rgb, crop, excluded, protected):
    """Mask excluded intersections so visible targets do not become background."""
    left, top = crop[:2]
    tile = rgb.crop(crop)
    for skip in excluded:
        tile.paste((128, 128, 128), skip["mask_xyxy"])
    if excluded:
        # A retained positive always takes priority where masks overlap.
        for x, y, x_end, y_end in protected:
            region = math.floor(x), math.floor(y), math.ceil(x_end), math.ceil(y_end)
            tile.paste(rgb.crop(region), (region[0] - left, region[1] - top))
    return tile


def _context_crop(frame, box, tile_size):
    """Center a native-resolution crop containing the entire box plus context."""
    x0, y0, x1, y1 = math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3])
    extent = max(x1 - x0, y1 - y0)
    side = max(tile_size, math.ceil(1.25 * extent))
    w, h = min(frame.width, side), min(frame.height, side)
    x = min(max(0, (x0 + x1 - w) // 2), frame.width - w)
    y = min(max(0, (y0 + y1 - h) // 2), frame.height - h)
    return x, y, x + w, y + h


def _plan(frame, source, tile_size, overlap, min_side, min_visibility, input_size=None):
    """Plan geometry before writing pixels so a missed object never becomes a negative."""
    plans, covered, excluded = [], set(), set()
    for crop in grid(frame.width, frame.height, tile_size, overlap):
        labels, skipped, protected = _labels(crop, frame, min_side, min_visibility, input_size)
        plans.append((crop, labels, skipped, protected, []))
        covered.update(aid for aid, _, _ in labels)
        excluded.update(d["source_annotation_id"] for d in skipped)
    missing = set(frame.annotation_ids) - covered - excluded
    if missing:
        raise RuntimeError(f"Uncovered annotations {sorted(missing)} in {frame.path}")

    # The visibility threshold is relative to the source object. Do not lower it
    # to train on anonymous fragments of an object that cannot fit the grid.
    lost = excluded - covered
    recover, subpixel = {}, []
    for aid, (_, box) in zip(frame.annotation_ids, frame.boxes, strict=True):
        if aid not in lost:
            continue
        crop = _context_crop(frame, box, tile_size)
        reason = _too_small(box[2] - box[0], box[3] - box[1], crop, min_side, input_size)
        if reason is None:
            recover[aid] = box
        elif reason == "subpixel_input":
            subpixel.append(aid)
    if input_size is not None:
        source["subpixel_input_ids"] = sorted(subpixel)
    source["fully_excluded_ids"] = sorted(lost - recover.keys())
    source["recovered_annotation_ids"] = sorted(recover)
    source["omitted_negative_crops"] = []
    remaining = set(recover)

    # Start with larger boxes to share one context window when possible.
    def size(item):
        _, (x0, y0, x1, y1) = item
        return max(x1 - x0, y1 - y0)

    for aid, box in sorted(recover.items(), key=size, reverse=True):
        if aid not in remaining:
            continue
        crop = _context_crop(frame, box, tile_size)
        labels, skipped, protected = _labels(crop, frame, min_side, min_visibility, input_size)
        # Another recovered object can share this crop only if fully visible.
        left, top, right, bottom = crop
        full = [i for i, _, _ in labels if i in remaining
                and left <= recover[i][0] and top <= recover[i][1]
                and right >= recover[i][2] and bottom >= recover[i][3]]
        if aid not in full:
            raise RuntimeError(f"Failed to recover annotation {aid} in {frame.path}")
        remaining.difference_update(full)
        plans.append((crop, labels, skipped, protected, full))

    for crop, labels, skipped, protected, full in plans:
        if not labels and any(d["source_annotation_id"] in recover for d in skipped):
            source["omitted_negative_crops"].append({"crop_xyxy": crop, "excluded": skipped})
            continue
        yield crop, labels, skipped, protected, full


def _prepare_split(frames: tuple[Frame, ...], directory: Path, dataset: Dataset,
                   tile_size: int, overlap: int, min_side: float, min_visibility: float, input_size) -> dict:
    directory.mkdir()
    head = {c.category_id: c.head_index for c in dataset.categories}
    images, annotations, sources, tiles = [], [], [], []
    for frame in frames:
        source = _source(frame, dataset.root)
        sources.append(source)
        with read_frame(frame.path) as rgb:
            if pixel_digest(rgb) != frame.pixel_sha256:
                raise ValueError(f"Image changed after split validation: {frame.path}")
            plans = _plan(frame, source, tile_size, overlap, min_side, min_visibility, input_size)
            for crop, labels, skipped, protected, full in plans:
                tid = len(images) + 1
                name = f"{tid:08d}.png"
                tile = _crop(rgb, crop, skipped, protected)
                tile.save(directory / name, compress_level=1)
                images.append({"id": tid, "file_name": name, "width": tile.width, "height": tile.height})
                source_ids = []
                for aid, cid, box in labels:
                    annotations.append({
                        "id": len(annotations) + 1, "image_id": tid, "category_id": head[cid],
                        "bbox": box, "area": box[2] * box[3], "iscrowd": 0, "source_annotation_id": aid,
                    })
                    source_ids.append(aid)
                tiles.append({"image_id": tid, "file_name": name, "source_image_id": frame.image_id,
                              "crop_xyxy": crop, "source_annotation_ids": source_ids, "excluded": skipped})
                if full:
                    tiles[-1]["recovered_annotation_ids"] = full
        if source["fully_excluded_ids"]:
            warnings.warn(f"{frame.path}: no crop satisfies min_side={min_side} and input_size={input_size} for "
                          f"annotations {source['fully_excluded_ids']}", stacklevel=2)
    if directory.name == "train" and not annotations:
        raise ValueError("No training targets remain after filtering. Check tile size and visibility thresholds.")
    _save(directory / ANNOTATIONS, {
        "images": images, "annotations": annotations,
        "categories": [{"id": c.head_index, "name": c.name} for c in dataset.categories],
    })
    coverage = {
        "source_annotations": sum(len(s["objects"]) for s in sources),
        "recovered": sum(len(s["recovered_annotation_ids"]) for s in sources),
        "excluded_min_side": sum(len(s["fully_excluded_ids"]) - len(s.get("subpixel_input_ids", []))
                                 for s in sources),
        "context_windows": sum("recovered_annotation_ids" in t for t in tiles),
        "omitted_negative_windows": sum(len(s["omitted_negative_crops"]) for s in sources),
    }
    if input_size is not None:
        coverage["excluded_subpixel_input"] = sum(len(s["subpixel_input_ids"]) for s in sources)
    return {"sources": sources, "tiles": tiles, "coverage": coverage}


def prepare(dataset: Dataset, output_dir: str | Path, tile_size: int, overlap: int, *,
            min_side: float = 1.0, min_visibility: float = 0.25, include_valid: bool = True,
            input_size: int | None = None) -> Path:
    """Produce COCO tiles, dense head mapping and full-frame provenance."""
    if input_size is not None and (type(input_size) is not int or input_size <= 0):
        raise ValueError("input_size must be a positive integer or None")
    if type(min_side) not in (int, float) or not math.isfinite(min_side) or min_side < 1:
        raise ValueError("min_side must be finite and at least one source pixel")
    if type(min_visibility) not in (int, float) or not 0 <= min_visibility <= 1:
        raise ValueError("min_visibility must be in [0, 1]")
    if not any(frame.boxes for frame in dataset.train):
        raise ValueError("Training requires at least one annotated object in train")
    dest = Path(output_dir).expanduser().resolve()
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise FileExistsError(f"Expected a new or empty output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "prepared"
        staged.mkdir()
        _save(staged / "classes.json", [asdict(c) for c in dataset.categories])
        splits = {}
        for name, frames in (("train", dataset.train), ("valid", dataset.valid)):
            if name == "valid" and not include_valid:
                splits[name] = {"sources": [_source(f, dataset.root) for f in frames], "tiles": []}
            else:
                splits[name] = _prepare_split(frames, staged / name, dataset, tile_size, overlap,
                                              min_side, min_visibility, input_size)
        _save(staged / "manifest.json", {
            "version": 3 if input_size is None else 4, "tile_size": tile_size, "overlap": overlap,
            **({"input_size": input_size, "min_input_pixels": 1} if input_size is not None else {}),
            "min_side": min_side, "min_visibility": min_visibility, "include_valid": include_valid,
            "coordinates": "EXIF-oriented RGB pixels, xyxy, right and bottom exclusive",
            "policy": "No resize. Mask rejected intersections with RGB 128 except inside accepted boxes. "
                      "Add context windows for eligible objects missed by the grid.",
            "splits": splits,
        })
        staged.rename(dest)
    return dest
