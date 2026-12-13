"""Audit visual overlap across the selector151 split using unlabelled Songdo v2 pixels.

Run after 'python -m vv.holdout --training' and 'python -m vv.holdout'.
Python 3.12.13, opencv-python-headless 5.1.0.95, numpy 2.5.5.
For each valid→train pair, keep at least 20 geometrically consistent ORB matches.
This is a screening heuristic. A missing match does not establish a new location.
Songdo Vision v2, Fonod et al. (2026), https://doi.org/10.5281/zenodo.21728430
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
"""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path

try:
    import cv2 as cv
except ImportError as exc:
    raise SystemExit("Install OpenCV with pip install 'volokitin-vision[legacy]'") from exc
import numpy as np


def descriptor(path, orb):
    im = cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_REDUCED_GRAYSCALE_8)
    if im is None or im.shape not in ((270, 480), (480, 270)):
        raise ValueError(f"Expected a UHD frame at 1/8 scale of {path}")
    pts, des = orb.detectAndCompute(im, None)
    if des is None or len(des) < 2:
        raise ValueError(f"Not enough ORB descriptors in {path}")
    return np.float32([p.pt for p in pts]), des


def match(query, train):
    x, xd = query
    y, yd = train
    matches = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(xd, yd, k=2)
    keep = [m for m, n in matches if m.distance < n.distance * .76 and m.distance < 56]
    if len(keep) < 6:
        return None
    u, v = np.float32([(x[m.queryIdx], y[m.trainIdx]) for m in keep]).transpose(1, 0, 2)
    mat, mask = cv.estimateAffinePartial2D(
        u.copy(), v.copy(), method=cv.RANSAC, ransacReprojThreshold=3.0, maxIters=500)
    if mat is None or mask.sum() < 20:
        return None
    angle = np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))
    return len(keep), int(mask.sum()), round(float(angle), 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replication", action="store_true",
                        help="Check replication101 against the final selector108 training set")
    args = parser.parse_args()
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    orb = cv.ORB_create(nfeatures=520, edgeThreshold=16, patchSize=31)
    prepared = args.data / "prepared"
    if args.replication:
        sel = json.loads((prepared / "selector108/manifest.json").read_bytes())
        hold = json.loads((prepared / "replication101/manifest.json").read_bytes())
        expected = (108, 101, 101)
        group = "replication101"
    else:
        sel = json.loads((prepared / "selector151/manifest.json").read_bytes())
        hold = json.loads((prepared / "holdout60/manifest.json").read_bytes())
        expected = (151, 86, 60)
        group = "holdout60"
    train = [s["id"] for s in sel["sources"] if s["split"] == "train"]
    extra = {s["id"] for s in hold["sources"]}
    valid = sorted(extra) if args.replication else [s["id"] for s in sel["sources"] if s["split"] == "valid"]
    if ((len(train), len(valid), len(extra)) != expected or not extra.issubset(valid)
            or set(train).intersection(valid)):
        raise ValueError("Unexpected split")
    images = args.data / "songdo-v2/train/images"
    features = {i: descriptor(images / f"{i:05}.jpg", orb) for i in train + valid}
    rows = []
    for i in valid:
        for j in train:
            result = match(features[i], features[j])
            if result is not None:
                rows.append((group if i in extra else "pilot26", i, j, *result))
    csv_data = StringIO()
    writer = csv.writer(csv_data, lineterminator="\n")
    writer.writerow(["subset", "valid_id", "train_id", "matches", "inliers", "rotation_deg"])
    writer.writerows(rows)
    payload = csv_data.getvalue().encode()
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise FileExistsError(f"Different results already present at {args.output}")
    else:
        with args.output.open("xb") as file:
            file.write(payload)
    print(f"OpenCV {cv.__version__}, NumPy {np.__version__}, {len(train)*len(valid)} pairs checked")
    for subset in ([group] if args.replication else ["pilot26", group, "all"]):
        view = [r for r in rows if subset == "all" or r[0] == subset]
        print(subset, len(view), "pairs with >=20 inliers")
        print("  valid IDs", sorted({r[1] for r in view}))
        print("  train IDs", sorted({r[2] for r in view}))
        print("  frames", len({r[1] for r in view}), "valid,", len({r[2] for r in view}), "train")
    print(args.output)


if __name__ == "__main__":
    main()
