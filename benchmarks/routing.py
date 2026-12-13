"""Explore partial grid coverage from verified predictions without running a detector."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from volokitin_vision.datasets import load_dataset
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.detectors import Detection
from volokitin_vision.evaluation import match
from volokitin_vision.tiling import grid, nms

from .collect import verify

SCORE = 0.25
IOU = 0.5
BUDGETS = (10, 25, 50, 100)


def _inside(box, window):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return window[0] <= x < window[2] and window[1] <= y < window[3]


def _gradients(frame, expected_digest, windows):
    with read_frame(frame.path) as rgb:
        if pixel_digest(rgb) != expected_digest:
            raise ValueError(f"RGB digest mismatch for image {frame.image_id}")
        values = []
        for window in windows:
            gray = np.asarray(rgb.crop(window).convert("L"), dtype=np.int16)
            edges = sum(np.abs(np.diff(gray, axis=axis)).sum() for axis in (0, 1))
            count = 2 * gray.size - sum(gray.shape)
            values.append(float(edges) / max(1, count))
    return values


def _people(row, key, cid):
    people = []
    windows = row["stats"]["windows"]
    for raw in row[key]:
        if raw["category_id"] != cid or raw["score"] <= SCORE:
            continue
        d = Detection(**raw)
        if not 0 <= d.tile_id < len(windows) or d.window != windows[d.tile_id]:
            raise ValueError(f"Inconsistent tile provenance in image {row['image_id']}")
        people.append(d)
    return people


@dataclass
class _Score:
    hits: set[int]
    extras: list[Detection]

    def counts(self, total):
        return {"tp": len(self.hits), "fp": len(self.extras), "fn": total - len(self.hits),
                "hit_ids": sorted(self.hits)}


def _change(truth, base, full, routed, windows, selected):
    # Match new unmatched boxes to old unmatched boxes. Equal counts can mask churn.
    _, added, lost = match([d.xyxy for d in base.extras], routed.extras, IOU)
    regions = [windows[i] for i in selected]

    def outside(box):
        return not any(_inside(box, w) for w in regions)

    external = {aid for aid, box in truth.items() if outside(box)}
    return {
        **routed.counts(len(truth)), "selected": selected,
        "gained_ids": sorted(routed.hits - base.hits), "lost_ids": sorted(base.hits - routed.hits),
        "new_fp": len(added), "lost_fp": len(lost), "delta_fp": len(routed.extras) - len(base.extras),
        "new_fp_xyxy": [d.xyxy for d in added], "lost_fp_xyxy": [base.extras[i].xyxy for i in lost],
        "outside": {
            "gt_ids": sorted(external), "tp": len(external & routed.hits),
            "fn": len(external - routed.hits), "fp": sum(outside(d.xyxy) for d in routed.extras),
            "missed_ids": sorted(external - routed.hits),
            "missed_full_hits": sorted((external & full.hits) - routed.hits),
        },
    }


def _diagnose(frame, source, coarse_row, grid_row, cid):
    truth = {aid: box for aid, (category, box) in zip(frame.annotation_ids, frame.boxes, strict=True)
             if category == cid}
    windows = grid(frame.width, frame.height, 1024, 192)
    if grid_row["stats"]["windows"] != list(map(list, windows)) or (
        coarse_row["stats"]["windows"] != [[0, 0, frame.width, frame.height]]
    ):
        raise ValueError(f"Unexpected source windows for image {frame.image_id}")
    gradients = _gradients(frame, source["pixel_sha256"], windows)
    coarse = _people(coarse_row, "detections", cid)
    proposals = _people(grid_row, "candidates", cid)
    if nms(proposals, IOU) != _people(grid_row, "detections", cid):
        raise ValueError(f"Full replay differs from saved grid detections for image {frame.image_id}")

    def score(selected):
        keep = [d for d in coarse if not any(_inside(d.xyxy, windows[j]) for j in selected)]
        keep.extend(d for d in proposals if d.tile_id in selected)
        pairs, extras, _ = match(list(truth.values()), nms(keep, IOU), IOU)
        ids = list(truth)
        return _Score({ids[i] for i, _, _ in pairs}, extras)

    n = len(windows)
    base, full = score(set()), score(set(range(n)))
    mass = [sum(d.score for d in coarse if _inside(d.xyxy, w)) for w in windows]
    peak_mass, peak_gradient = max(mass) or 1, max(gradients) or 1
    local = [c / peak_mass + g / peak_gradient for c, g in zip(mass, gradients, strict=True)]
    by_mass = sorted(range(n), key=lambda i: -mass[i])
    by_local = sorted(range(n), key=lambda i: -local[i])
    greedy = []
    routes = []
    for pct in BUDGETS:
        count = math.ceil(n * pct / 100)
        if count == n:
            # At full coverage the order is immaterial. Avoid simulating an unused suffix.
            guided = list(range(n))
        else:
            while len(greedy) < count:
                chosen = set(greedy)

                def outcome(index):
                    s = score(chosen | {index})
                    return len(s.hits), -len(s.extras), -index

                greedy.append(max(set(range(n)) - chosen, key=outcome))
            guided = greedy.copy()
        plans = {
            "uniform": [((2 * i + 1) * n) // (2 * count) for i in range(count)],
            "coarse": by_mass[:count], "local": by_local[:count], "gt_greedy": guided,
        }
        for strategy, selected in plans.items():
            routed = full if count == n else score(set(selected))
            routes.append({"strategy": strategy, "budget_pct": pct,
                           **_change(truth, base, full, routed, windows, selected)})
    return {
        "image_id": frame.image_id, "width": frame.width, "height": frame.height,
        "pixel_sha256": source["pixel_sha256"], "gt_ids": sorted(truth),
        "windows": windows, "coarse_mass": mass, "gradient": gradients, "local_score": local,
        "coarse": base.counts(len(truth)), "full": full.counts(len(truth)), "routes": routes,
    }


def diagnose(records: Path, dataset: Path) -> dict:
    """Compare four routes on the first measured repeat of one COCO split."""
    records = Path(records)
    verify(records)
    meta = json.loads((records / "manifest.json").read_text(encoding="utf-8"))
    cfg = meta["config"]
    if cfg["score"] != 0.01 or cfg["iou"] != IOU:
        raise ValueError("Expected collection floor 0.01 and NMS IoU 0.5")

    def method(**desired):
        choices = [name for name, spec in cfg["methods"].items()
                   if all(spec.get(k) == v for k, v in desired.items())]
        if len(choices) != 1:
            raise ValueError(f"Expected exactly one recorded method with {desired}")
        return choices[0]

    whole = method(mode="whole", input_size=512, batch_size=1)
    tiled = method(mode="tiled", input_size=512, batch_size=4, tile_size=1024, overlap=192)
    data = load_dataset(dataset)
    people = [c.category_id for c in data.categories if c.name == "person"]
    if len(people) != 1 or people != [c["category_id"] for c in meta["categories"] if c["name"] == "person"]:
        raise ValueError("Require a matching person category in records and dataset")
    split = getattr(data, cfg["split"])
    sources = {f["image_id"]: f for f in meta["frames"]}
    if sources.keys() != {frame.image_id for frame in split}:
        raise ValueError("Source image IDs differ from recorded split")
    rows = {}
    with (records / "frames.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["repeat"] == 0 and row["method"] in (whole, tiled):
                rows[row["image_id"], row["method"]] = row
    results = []
    for frame in split:
        key = frame.image_id
        source = sources[key]
        if (source["annotation_ids"] != list(frame.annotation_ids)
                or source["truth_xyxy"] != [[cid, list(box)] for cid, box in frame.boxes]):
            raise ValueError(f"Annotation mismatch for image {key}")
        results.append(_diagnose(frame, source, rows[key, whole], rows[key, tiled], people[0]))
    return {
        "split": cfg["split"], "weights_sha256": meta["weights_sha256"], "config_sha256": meta["config_sha256"],
        "backend": meta["backend"], "version": meta["version"], "device": meta["device"], "dtype": meta["dtype"],
        "repeat": 0, "category_id": people[0], "name": "person", "score_exclusive": SCORE,
        "nms_iou": IOU, "match_iou": IOU, "coarse_method": whole, "grid_method": tiled, "frames": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose(args.records, args.dataset)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
