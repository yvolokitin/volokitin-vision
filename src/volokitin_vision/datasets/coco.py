"""Validate the full images and category identities before any cropping."""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..detectors import Category
from ..images import open_rgb

Box = tuple[int, tuple[float, float, float, float]]
ANNOTATIONS = "_annotations.coco.json"


@dataclass(frozen=True)
class Frame:
    """Absolute source path and (dataset category ID, upright xyxy) pairs."""

    path: Path
    image_id: int
    width: int
    height: int
    boxes: tuple[Box, ...]
    annotation_ids: tuple[int, ...]
    groups: tuple[tuple[str, str], ...]
    pixel_sha256: str
    crowd: tuple[bool, ...] = ()


@dataclass(frozen=True)
class Dataset:
    root: Path
    categories: tuple[Category, ...]
    train: tuple[Frame, ...]
    valid: tuple[Frame, ...]


def read_frame(path: Path) -> Image.Image:
    return open_rgb(path)


def pixel_digest(image: Image.Image) -> str:
    """Compare decoded pixels across filenames, formats and metadata."""
    h = hashlib.sha256(f"RGB {image.width} {image.height}\n".encode())
    for y in range(0, image.height, 256):
        h.update(image.crop((0, y, image.width, min(y + 256, image.height))).tobytes())
    return h.hexdigest()


def _integer(row: dict, key: str) -> int:
    value = row.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected nonnegative integer {key}, got {value!r}")
    return value


def _index(data: dict, key: str) -> dict[int, dict]:
    rows = data.get(key)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected {key} as a list of objects")
    index = {}
    for row in rows:
        identity = _integer(row, "id")
        if identity in index:
            raise ValueError(f"Duplicate {key} id {identity}")
        index[identity] = row
    if not index and key != "annotations":
        raise ValueError(f"Empty {key}")
    return index


def _categories(data: dict) -> tuple[Category, ...]:
    categories = []
    names = set()
    for i, (cid, row) in enumerate(sorted(_index(data, "categories").items())):
        name = row.get("name")
        if not isinstance(name, str) or not name.strip() or name.strip() != name or name in names:
            raise ValueError(f"Invalid or duplicate category name {name!r}")
        names.add(name)
        categories.append(Category(category_id=cid, name=name, head_index=i))
    return tuple(categories)


def _xyxy(annotation: dict, width: int, height: int) -> tuple[float, float, float, float]:
    box = annotation.get("bbox")
    error = f"Invalid bbox {box!r} in annotation {annotation['id']} for {width}x{height}"
    if not isinstance(box, list) or len(box) != 4 or any(type(v) not in (int, float) for v in box):
        raise ValueError(error)
    try:
        x, y, w, h = map(float, box)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not all(map(math.isfinite, (x, y, w, h))):
        raise ValueError(error)
    # Allow roundoff when the right or bottom edge coincides with the image edge.
    if not (0 <= x < x + w <= width + 1e-6 and 0 <= y < y + h <= height + 1e-6):
        raise ValueError(error)
    if min(w, h, width - x, height - y) < 1:
        raise ValueError(f"{error}: each source side must cover at least one pixel")
    return x, y, min(x + w, width), min(y + h, height)


def _groups(image: dict) -> tuple[tuple[str, str], ...]:
    groups = []
    for key in ("group_id", "video_id", "sequence_id", "scene_id"):
        if key in image:
            value = image[key]
            if type(value) not in (int, str) or not str(value).strip():
                raise ValueError(f"Invalid {key} for image {image['id']}")
            groups.append((key, str(value).strip()))
    return tuple(groups)


def _load_split(directory: Path, *, allow_crowd: bool = False) -> tuple[tuple[Category, ...], tuple[Frame, ...]]:
    data = json.loads((directory / ANNOTATIONS).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Expected a COCO JSON object")
    categories = _categories(data)
    valid_ids = {cat.category_id for cat in categories}
    images = _index(data, "images")
    objects = {key: [] for key in images}
    for aid, ann in _index(data, "annotations").items():
        image_id = _integer(ann, "image_id")
        if image_id not in images or _integer(ann, "category_id") not in valid_ids:
            raise ValueError(f"Unknown image_id or category_id in annotation {aid}")
        crowd = ann.get("iscrowd", 0)
        if (type(crowd) not in (int, bool) or crowd not in (0, 1)
                or (crowd and not allow_crowd) or ann.get("ignore", 0) != 0):
            raise ValueError(f"Unsupported iscrowd or ignore flag in annotation {aid}")
        objects[image_id].append(ann)

    frames = []
    paths = set()
    pixels = {}
    for image_id, image in images.items():
        name = image.get("file_name")
        if not isinstance(name, str) or not name.strip() or Path(name).is_absolute():
            raise ValueError(f"Expected a relative file_name for image {image_id}")
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or path in paths:
            raise ValueError(f"Image outside split or repeated file_name: {name}")
        paths.add(path)
        width, height = _integer(image, "width"), _integer(image, "height")
        with read_frame(path) as rgb:
            if rgb.size != (width, height):
                raise ValueError(f"{name}: EXIF-oriented size {rgb.size} differs from COCO {(width, height)}")
            digest = pixel_digest(rgb)
        if digest in pixels:
            raise ValueError(f"Duplicate image pixels: {pixels[digest]} and {path}")
        pixels[digest] = path
        anns = objects[image_id]
        boxes = tuple((a["category_id"], _xyxy(a, width, height)) for a in anns)
        if len(set(boxes)) != len(boxes):
            raise ValueError(f"Duplicate same-category bbox in image {image_id}")
        frames.append(Frame(
            path=path, image_id=image_id, width=width, height=height,
            boxes=boxes,
            crowd=tuple(bool(a.get("iscrowd", 0)) for a in anns) if allow_crowd else (),
            annotation_ids=tuple(a["id"] for a in anns),
            groups=_groups(image), pixel_sha256=digest,
        ))
    return categories, tuple(frames)


def load_dataset(root: str | Path, *, require_groups: bool = False, allow_crowd: bool = False) -> Dataset:
    """Read preassigned train/valid splits, rejecting shared pixels or declared groups.

    Image and annotation IDs are local to a split. The same integer category ID
    must denote the same name across both splits. Head indices follow sorted IDs.
    Only enable allow_crowd for trainers that mask Frame.crowd targets.
    Set require_groups for video or multi-view data. A common key on every
    image lets us compare declared group IDs. Pixel hashes alone cannot detect
    related scenes after a crop or lossy re-encoding.
    """
    root = Path(root).expanduser().resolve()
    splits = {}
    for name in ("train", "valid"):
        try:
            splits[name] = _load_split(root / name, allow_crowd=allow_crowd)
        except (ValueError, OSError) as exc:
            raise ValueError(f"{root / name}: {exc}") from exc
    categories, train = splits["train"]
    other, valid = splits["valid"]
    if categories != other:
        raise ValueError(f"Inconsistent train and valid categories: {categories} vs {other}")
    pixels = {f.pixel_sha256: f.path for f in train}
    groups = {g: f.path for f in train for g in f.groups}
    for frame in valid:
        if frame.pixel_sha256 in pixels:
            raise ValueError(f"Identical train/valid pixels: {pixels[frame.pixel_sha256]} and {frame.path}")
        for key, value in frame.groups:
            if (key, value) in groups:
                raise ValueError(f"Shared {key}={value}: {groups[key, value]} and {frame.path}")
    shared_keys = set(dict(train[0].groups))
    for frame in (*train, *valid):
        shared_keys.intersection_update(dict(frame.groups))
    if not shared_keys:
        msg = ("Cannot verify scene separation. Supply a common group_id, video_id, "
               "sequence_id or scene_id field on every train and valid image.")
        if require_groups:
            raise ValueError(msg)
        warnings.warn(msg, stacklevel=2)
    return Dataset(root, categories, train, valid)
