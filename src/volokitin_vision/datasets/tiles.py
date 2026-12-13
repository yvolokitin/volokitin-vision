"""Lossless training tiles. Retain every positive-area intersection and all backgrounds."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ..tiling import grid
from .coco import ANNOTATIONS, Dataset, Frame, pixel_digest, read_frame


def _save(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _prepare_split(frames: tuple[Frame, ...], directory: Path, dataset: Dataset,
                   tile_size: int, overlap: int) -> dict:
    directory.mkdir()
    head = {c.category_id: c.head_index for c in dataset.categories}
    images, annotations, sources, tiles = [], [], [], []
    for frame in frames:
        covered = set()
        sources.append({
            "image_id": frame.image_id, "file_name": str(frame.path.relative_to(dataset.root)),
            "width": frame.width, "height": frame.height, "groups": dict(frame.groups),
            "pixel_sha256": frame.pixel_sha256,
            "objects": [
                {"id": aid, "category_id": cid, "xyxy": box}
                for aid, (cid, box) in zip(frame.annotation_ids, frame.boxes, strict=True)
            ],
        })
        with read_frame(frame.path) as rgb:
            if pixel_digest(rgb) != frame.pixel_sha256:
                raise ValueError(f"Image changed after split validation: {frame.path}")
            for crop in grid(frame.width, frame.height, tile_size, overlap):
                left, top, right, bottom = crop
                tid = len(images) + 1
                name = f"{tid:08d}.png"
                rgb.crop(crop).save(directory / name, compress_level=1)
                images.append({"id": tid, "file_name": name, "width": right - left, "height": bottom - top})
                source_ids = []
                for aid, (cid, (x1, y1, x2, y2)) in zip(frame.annotation_ids, frame.boxes, strict=True):
                    x, y = max(x1, left), max(y1, top)
                    w, h = min(x2, right) - x, min(y2, bottom) - y
                    if w <= 0 or h <= 0:
                        continue
                    annotations.append({
                        "id": len(annotations) + 1, "image_id": tid, "category_id": head[cid],
                        "bbox": [x - left, y - top, w, h], "area": w * h, "iscrowd": 0,
                        "source_annotation_id": aid,
                    })
                    source_ids.append(aid)
                    covered.add(aid)
                tiles.append({"image_id": tid, "file_name": name, "source_image_id": frame.image_id,
                              "crop_xyxy": crop, "source_annotation_ids": source_ids})
        missing = set(frame.annotation_ids) - covered
        if missing:
            raise RuntimeError(f"Uncovered annotations {sorted(missing)} in {frame.path}")
    _save(directory / ANNOTATIONS, {
        "images": images, "annotations": annotations,
        "categories": [{"id": c.head_index, "name": c.name} for c in dataset.categories],
    })
    return {"sources": sources, "tiles": tiles}


def prepare(dataset: Dataset, output_dir: str | Path, tile_size: int, overlap: int) -> Path:
    """Produce train/valid COCO tiles, dense head mapping and full-frame provenance."""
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
        _save(staged / "manifest.json", {
            "version": 1, "tile_size": tile_size, "overlap": overlap,
            "coordinates": "EXIF-oriented RGB pixels, xyxy, right and bottom exclusive",
            "policy": "No resize. Clip all positive-area intersections. Keep all backgrounds.",
            "splits": {
                name: _prepare_split(frames, staged / name, dataset, tile_size, overlap)
                for name, frames in (("train", dataset.train), ("valid", dataset.valid))
            },
        })
        staged.rename(dest)
    return dest
