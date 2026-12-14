"""Read extracted VisDrone2019-DET training and validation pairs offline.

The original rows are retained for the DET evaluator. Training consumes
positive-area rectangles in the original image, using half-open xyxy.
No class remapping, clipping, coordinate shift or rescaling is performed.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


Box = tuple[int, int, int, int]
Row = tuple[int, int, int, int, int, int, int, int]


@dataclass(frozen=True, slots=True)
class Frame:
    """Keep evaluator inputs separate from the training view.

    rows are (left, top, width, height, flag, class, truncation, occlusion).
    ignored contains rectangles to exclude from training negatives, including
    category 11. The official evaluator has distinct handling for category 0.
    degenerate retains zero-area source rows, also present in rows.
    """

    name: str
    path: Path
    rows: tuple[Row, ...]
    boxes: tuple[tuple[int, Box], ...]
    ignored: tuple[Box, ...]
    degenerate: tuple[Row, ...]


def _read_frame(image: Path, annotation: Path) -> Frame:
    rows, boxes, ignored, degenerate = [], [], [], []
    with annotation.open(encoding="utf-8-sig") as src:
        for number, line in enumerate(src, 1):
            if not line.strip():
                continue
            # Some training rows end with a comma after the eighth field.
            fields = line.strip().removesuffix(",").split(",")
            if len(fields) != 8 or not all(v.isascii() and v.strip().isdecimal() for v in fields):
                raise ValueError(f"{annotation}:{number}: expected eight nonnegative integers")
            row = tuple(map(int, fields))
            x, y, w, h, flag, category, truncation, occlusion = row
            if flag > 1 or category > 11 or truncation > 1 or occlusion > 2:
                raise ValueError(f"{annotation}:{number}: invalid VisDrone flags or category")
            rows.append(row)
            box = (x, y, x + w, y + h)
            if not w or not h:
                degenerate.append(row)
            elif flag and 1 <= category <= 10:
                boxes.append((category, box))
            else:
                ignored.append(box)
    return Frame(image.stem, image, tuple(rows), tuple(boxes), tuple(ignored), tuple(degenerate))


def _index(directory: Path, suffix: str) -> dict[str, Path]:
    files = {}
    seen = set()
    for path in directory.iterdir():
        if path.name.startswith(".") or path.suffix.lower() != suffix:
            continue
        key = path.stem.casefold()
        if key in seen or not path.is_file():
            raise ValueError(f"Duplicate or invalid VisDrone entry: {path}")
        files[path.stem] = path
        seen.add(key)
    return files


def read_split(root: str | Path, split: str) -> tuple[Frame, ...]:
    """Read root/VisDrone2019-DET-{train,val}, ordered by image stem.

    Complete subsets of pairs are supported for development runs. Image
    decoding and verification of release hashes are separate from parsing.
    """
    if split not in ("train", "val"):
        raise ValueError("Expected VisDrone train or val")
    folder = Path(root) / f"VisDrone2019-DET-{split}"
    images = _index(folder / "images", ".jpg")
    labels = _index(folder / "annotations", ".txt")
    difference = images.keys() ^ labels.keys()
    if difference:
        raise ValueError(f"Unpaired VisDrone images or annotations in {folder}: {sorted(difference)[:5]}")
    if not images:
        raise ValueError(f"Empty VisDrone split: {folder}")
    return tuple(_read_frame(images[key], labels[key]) for key in sorted(images))
