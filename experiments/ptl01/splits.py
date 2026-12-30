"""Image lists for the Panther Lake series. Every list is derived from hashes alone.

holdout  The 2,500 train2017 images excluded from the v0.4.0 fit. They come from
         tools.fieldnext_split, which verifies the digest of the ID list.
search   Half of the holdout. Candidates are compared and chosen here.
check    The other half. A frozen candidate is scored here once.
bn       1,024 images from the fit pool for normalization statistics.
scores   4,096 other images from the fit pool for thresholds and calibration.
fit      The remaining 110,633 images of that pool.
extra    The 123,403 images of COCO unlabeled2017 in hash order. They have no labels.
voc      The 9,963 labeled images of PASCAL VOC 2007, an outside check built by `voc`.
"""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from tools.fieldnext_split import DEMO_IDS, holdout_ids

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("VV_DATA", REPO.parent / "vision-data"))
PRIVATE = Path(os.environ.get("VV_PRIVATE", REPO.parent / "volokitin-models-private"))
COCO = DATA / "data" / "coco"


def order(ids, salt):
    return sorted(ids, key=lambda i: hashlib.sha256(f"vv-ptl01/{salt}/{i}".encode()).digest())


@lru_cache(None)
def labels(part):
    if part == "voc":
        return json.loads((DATA / "data/voc/instances_voc2007.json").read_text())
    name = "instances_val2017.json" if part == "val2017" else "instances_train2017.json"
    return json.loads((COCO / "annotations" / name).read_text())


@lru_cache(None)
def split(name):
    if name in ("val2017", "voc"):
        return tuple(sorted(im["id"] for im in labels(name)["images"]))
    if name == "extra":
        info = json.loads((DATA / "dl/coco-extra/annotations/image_info_unlabeled2017.json").read_text())
        return tuple(order([im["id"] for im in info["images"]], "extra"))
    data = labels("train2017")
    held = holdout_ids(data)
    if name == "holdout":
        return tuple(held)
    halves = order(held, "halves")
    if name == "search":
        return tuple(sorted(halves[:1250]))
    if name == "check":
        return tuple(sorted(halves[1250:]))
    pool = {im["id"] for im in data["images"]} - set(held) - DEMO_IDS
    if len(pool) != 115753:
        raise ValueError("Expected the v0.4.0 fit pool of 115,753 images")
    ranked = order(pool, "fit")
    parts = {"bn": (0, 1024), "scores": (1024, 5120), "fit": (5120, None)}
    lo, hi = parts[name]
    return tuple(ranked[lo:hi])


def image_path(name, key):
    if name == "voc":
        return DATA / f"data/voc/VOCdevkit/VOC2007/JPEGImages/{key:06d}.jpg"
    folder = {"val2017": "val2017", "extra": "unlabeled2017"}.get(name, "train2017")
    return COCO / folder / f"{key:012d}.jpg"
