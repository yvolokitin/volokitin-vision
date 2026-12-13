"""One-class COCO-style AP on recorded full frames, including native prototypes."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .collect import verify
from .pilot05 import SMALL


def evaluate(records):
    """Report fractions at up to 500 post-merge boxes, with area strictly <1024."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    verify(records)
    meta = json.loads((records / "manifest.json").read_text())
    categories = [{"id": c["category_id"], "name": c["name"]} for c in meta["categories"]]
    if len(categories) != 1 or categories[0]["name"] != "person":
        raise ValueError("This report expects person-only records")
    images, boxes = [], []
    for frame in meta["frames"]:
        key = frame["image_id"]
        images.append(dict(id=key, width=frame["width"], height=frame["height"]))
        for cid, (x, y, r, b) in frame["truth_xyxy"]:
            if cid != categories[0]["id"]:
                raise ValueError("Unexpected category")
            boxes.append(dict(id=len(boxes)+1, image_id=key, category_id=cid, iscrowd=0,
                              bbox=[x, y, r-x, b-y], area=(r-x)*(b-y)))
    truth = COCO()
    truth.dataset = dict(images=images, annotations=boxes, categories=categories, info={})
    truth.createIndex()
    methods = {method: [] for method in meta["config"]["methods"]}
    with (records / "frames.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["repeat"] != 0:
                continue
            for d in row["detections"]:
                x, y, r, b = d["xyxy"]
                if d["category_id"] != categories[0]["id"]:
                    raise ValueError("Unexpected prediction category")
                methods[row["method"]].append(dict(image_id=row["image_id"], category_id=d["category_id"],
                                                   score=d["score"], bbox=[x, y, r-x, b-y]))
    report = {}
    for method, detections in methods.items():
        if detections:
            dt = truth.loadRes(detections)
        else:
            dt = COCO()
            dt.dataset = {**truth.dataset, "annotations": []}
            dt.createIndex()
        ev = COCOeval(truth, dt, "bbox")
        ev.params.maxDets = [1, 10, 500]
        ev.params.areaRng = [[0, 1e12], [0, math.nextafter(float(SMALL), 0.0)]]
        ev.params.areaRngLbl = ["all", "small"]
        ev.evaluate()
        ev.accumulate()
        # precision axes: IoU, recall, category, area, maxDets
        precision = ev.eval["precision"][:, :, 0, :, -1]

        def ap(values):
            valid = values[values >= 0]
            return float(valid.mean()) if valid.size else None

        report[method] = dict(ap=ap(precision[:, :, 0]), ap50=ap(precision[0, :, 0]),
                              ap_small=ap(precision[:, :, 1]), ap50_small=ap(precision[0, :, 1]))
    return dict(max_dets=500, category=categories[0], frames=len(images), gt=len(boxes),
                small=sum(b["area"] < SMALL for b in boxes), score_floor=meta["score_exclusive"],
                weights_sha256=meta["weights_sha256"], methods=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.records)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
