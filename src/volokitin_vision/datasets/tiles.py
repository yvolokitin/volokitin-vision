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


def _crop(rgb, crop, frame, min_side, min_visibility):
    """Mask excluded intersections so visible targets do not become background."""
    left, top, right, bottom = crop
    tile = rgb.crop(crop)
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
        if min(w, h) < min_side or visibility < min_visibility:
            excluded.append({
                "source_annotation_id": aid, "visibility": visibility,
                "reason": "min_side" if min(w, h) < min_side else "min_visibility",
                "mask_xyxy": pixels,
            })
            tile.paste((128, 128, 128), pixels)
        else:
            labels.append((aid, cid, [x - left, y - top, w, h]))
            protected.append((x, y, x_end, y_end))
    if excluded:
        # A retained positive always takes priority where masks overlap.
        for x, y, x_end, y_end in protected:
            region = math.floor(x), math.floor(y), math.ceil(x_end), math.ceil(y_end)
            tile.paste(rgb.crop(region), (region[0] - left, region[1] - top))
    return tile, labels, excluded


def _prepare_split(frames: tuple[Frame, ...], directory: Path, dataset: Dataset,
                   tile_size: int, overlap: int, min_side: float, min_visibility: float) -> dict:
    directory.mkdir()
    head = {c.category_id: c.head_index for c in dataset.categories}
    images, annotations, sources, tiles = [], [], [], []
    for frame in frames:
        covered, excluded = set(), set()
        source = _source(frame, dataset.root)
        sources.append(source)
        with read_frame(frame.path) as rgb:
            if pixel_digest(rgb) != frame.pixel_sha256:
                raise ValueError(f"Image changed after split validation: {frame.path}")
            for crop in grid(frame.width, frame.height, tile_size, overlap):
                tid = len(images) + 1
                name = f"{tid:08d}.png"
                tile, labels, skipped = _crop(rgb, crop, frame, min_side, min_visibility)
                tile.save(directory / name, compress_level=1)
                images.append({"id": tid, "file_name": name, "width": tile.width, "height": tile.height})
                source_ids = []
                for aid, cid, box in labels:
                    annotations.append({
                        "id": len(annotations) + 1, "image_id": tid, "category_id": head[cid],
                        "bbox": box, "area": box[2] * box[3], "iscrowd": 0, "source_annotation_id": aid,
                    })
                    source_ids.append(aid)
                    covered.add(aid)
                excluded.update(item["source_annotation_id"] for item in skipped)
                tiles.append({"image_id": tid, "file_name": name, "source_image_id": frame.image_id,
                              "crop_xyxy": crop, "source_annotation_ids": source_ids, "excluded": skipped})
        missing = set(frame.annotation_ids) - covered - excluded
        if missing:
            raise RuntimeError(f"Uncovered annotations {sorted(missing)} in {frame.path}")
        source["fully_excluded_ids"] = sorted(excluded - covered)
        if source["fully_excluded_ids"]:
            warnings.warn(f"{frame.path}: no crop passes visibility and size thresholds for "
                          f"annotations {source['fully_excluded_ids']}", stacklevel=2)
    if directory.name == "train" and not annotations:
        raise ValueError("No training targets remain after filtering. Check tile size and visibility thresholds.")
    _save(directory / ANNOTATIONS, {
        "images": images, "annotations": annotations,
        "categories": [{"id": c.head_index, "name": c.name} for c in dataset.categories],
    })
    return {"sources": sources, "tiles": tiles}


def prepare(dataset: Dataset, output_dir: str | Path, tile_size: int, overlap: int, *,
            min_side: float = 1.0, min_visibility: float = 0.25, include_valid: bool = True) -> Path:
    """Produce COCO tiles, dense head mapping and full-frame provenance."""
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
                                              min_side, min_visibility)
        _save(staged / "manifest.json", {
            "version": 2, "tile_size": tile_size, "overlap": overlap,
            "min_side": min_side, "min_visibility": min_visibility, "include_valid": include_valid,
            "coordinates": "EXIF-oriented RGB pixels, xyxy, right and bottom exclusive",
            "policy": "No resize. Mask rejected intersections with RGB 128 except inside accepted boxes.",
            "splits": splits,
        })
        staged.rename(dest)
    return dest
