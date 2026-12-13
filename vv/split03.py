"""Group the Songdo v2 train prefix by visual location, without object annotations.

The COCO image records have no flight/location labels. The grouping below is
specific to the audited Songdo prefix. It combines visually reviewed landmarks
with all-pairs geometric matches at 1/8 resolution. See DATASETS.md for credit.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import zlib

import numpy as np

from .paths import DATA


def _index(path):
    rows = json.loads(path.read_bytes())
    indexed = {}
    for row in rows:
        name = row["file"]
        if not re.fullmatch(r"[0-9]{5}\.jpg", name) or int(name[:5]) in indexed:
            raise ValueError(f"Unexpected or duplicate Songdo JPEG: {name}")
        indexed[int(name[:5])] = row
    if not indexed:
        raise ValueError("Empty Songdo index")
    return indexed


def _thumbnail(images, row):
    import cv2 as cv
    path = images / row["file"]
    raw = path.read_bytes()
    if (path.is_symlink() or len(raw) != row["size"] or zlib.crc32(raw) != row["crc"]
            or ("jpeg_sha256" in row and hashlib.sha256(raw).hexdigest() != row["jpeg_sha256"])):
        raise ValueError(f"Unexpected JPEG: {path}")
    im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_REDUCED_GRAYSCALE_8)
    if im is None or im.shape not in ((270, 480), (480, 270)):
        raise ValueError(f"Unexpected image size: {path}")
    return im


def _features(im, method):
    import cv2 as cv
    if method == "orb":
        detector = cv.ORB_create(nfeatures=520, edgeThreshold=16, patchSize=31)
    else:
        detector = cv.SIFT_create(nfeatures=380, contrastThreshold=.026)
    pts, desc = detector.detectAndCompute(im, None)
    if desc is None or len(desc) < 2:
        raise ValueError("Not enough keypoints for the overlap audit")
    if method == "sift":
        desc = np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1))
    return np.float32([p.pt for p in pts]), desc


def _match(a, b, method):
    import cv2 as cv
    x, xd = a
    y, yd = b
    if method == "orb":
        d, ix = cv.batchDistance(xd, yd, cv.CV_32S, normType=cv.NORM_HAMMING, K=2)
        keep = (d[:, 0] < .76 * d[:, 1]) & (d[:, 0] < 56)
    else:
        d, ix = cv.batchDistance(xd, yd, cv.CV_32F, normType=cv.NORM_L2SQR, K=2)
        keep = d[:, 0] < .80**2 * d[:, 1]
    if keep.sum() < 8:
        return None
    u, v = x[keep], y[ix[keep, 0]]
    mat, mask = cv.estimateAffinePartial2D(
        u, v, method=cv.RANSAC, ransacReprojThreshold=3., maxIters=500)
    if mat is None or mask.sum() < 8:
        return None
    points = u[mask[:, 0] != 0]
    spread = np.ptp(points, axis=0)
    angle = np.degrees(np.arctan2(mat[1, 0], mat[0, 0]))
    return (len(points), round(float(angle), 2), round(float(np.linalg.norm(mat[0, :2])), 3),
            round(float(spread[0]), 1), round(float(spread[1]), 1))


def _survey(images, pairs, method, workers):
    """Report each matching pair once. Iterate in stable order across workers."""
    import cv2 as cv
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    keys = sorted(set(pairs).union(*(set(row) for row in pairs.values())))

    def scan(i):
        matches = []
        for j in pairs[i]:
            result = _match(features[i], features[j], method)
            if result is not None:
                matches.append((i, j, *result))
        return matches

    with ThreadPoolExecutor(max_workers=workers) as pool:
        features = dict(zip(keys, pool.map(lambda i: _features(images[i], method), keys)))
        rows = [r for matches in pool.map(scan, sorted(pairs)) for r in matches]
    return rows


def _csv(rows):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("id1", "id2", "inliers", "degrees", "scale", "span_x", "span_y"))
    writer.writerows(rows)
    return buf.getvalue().encode()


# Reviewed from thumbnails only, without looking at detector output. A landmark can be
# seen on separate flights with very different yaw. The IDs are exemplars,
# not first/last video IDs. Unrecognised components do not enter either split.
LANDMARKS = {
    "evaluation": {
        "field-crossroads": (44,),
        "school-field": (45, 250),
        "park-canopy": (51, 641),
        "tree-median": (709, 872),
        "glass-terminal": (1615, 1831, 2121),
        "curved-roof": (1766, 2041),
    },
    "validation": {
        "fan-roof": (3759, 3956, 3982, 4144),
        "blue-pool": (3764, 4143, 4408, 4550, 4636, 4747),
        "red-facade": (4340, 4787),
        "wooded-crossing": (4800, 4802, 4803),
        "park-junction": (4801,),
    },
}
GAP = 100
MIN_INLIERS = 12
RUNS = ("m4-pilot01-selector", "m4-selector108", "m4-selector151")
# Freeze roles before expanding from 619 to 1000 JPEGs. A newly connected
# component may disqualify an image but can never move it to the other set.
# The tail starting at 5275 revisits multiple earlier views in mixed order.
ROLE_RANGES = {"evaluation": (1, 2199), "validation": (3700, 5274)}


def _history(baseline):
    """The frozen baseline supplies only IDs. No GT or detection files are opened."""
    meta = json.loads(baseline.read_bytes())
    training = {key: sorted(set(meta["selectors"][key]["ids"])) for key in RUNS}
    prior = {key: sorted(set(dataset["frame_ids"])) for key, dataset in meta["datasets"].items()}
    if not prior or not all(training.values()) or not all(prior.values()):
        raise ValueError("Incomplete history of train or evaluated frames")
    return training, prior


def _links(records):
    # Repeated road markings sometimes map many points to one keypoint.
    # A degenerate (zero scale) transform is not evidence of the same view.
    return [(a, b, n) for a, b, n, _, scale, _, _ in records if .7 <= scale <= 1.4]


def _components(ids, links):
    roots = {i: i for i in ids}

    def find(i):
        while roots[i] != i:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for a, b, n in links:
        if n >= MIN_INLIERS:
            u, v = find(a), find(b)
            roots[max(u, v)] = min(u, v)
    return {i: find(i) for i in ids}


def partition(ids, training, prior, links, *, landmarks=LANDMARKS, gap=GAP,
              role_ranges=ROLE_RANGES):
    """Group transitively, quarantine train locations, then discard previously used IDs."""
    ids = sorted(ids)
    trained = set().union(*training.values())
    seen = set().union(*prior.values())
    if not trained or not (trained | seen).issubset(ids):
        raise ValueError("All historical training and evaluation frames must be included in the visual audit")
    if not seen.isdisjoint(trained):
        raise ValueError("Historical training and evaluation IDs intersect")
    # A visually identified landmark joins views even when angle or shadows
    # prevent enough keypoints from matching. This must also be transitive.
    present = set(ids)
    reviewed = []
    for entries in landmarks.values():
        for exemplars in entries.values():
            anchors = [i for i in exemplars if i in present]
            reviewed.extend((anchors[0], i, MIN_INLIERS) for i in anchors[1:])
    roots = _components(ids, links + reviewed)
    labels = {}
    sides = {}
    for split, entries in landmarks.items():
        for label, exemplars in entries.items():
            sides[label] = split
            for i in exemplars:
                if i in roots:
                    labels.setdefault(roots[i], set()).add(label)
    train_roots = {roots[i] for i in trained}
    # Even a sub-threshold link (8–11 inliers) with training is quarantined
    # directly, without merging a long chain of neighbouring intersections.
    border = {u for i, j, _ in links for u, v in ((i, j), (j, i)) if v in trained}
    selected = {"validation": [], "evaluation": []}
    excluded = {}
    groups = {}
    for i in ids:
        root = roots[i]
        marks = labels.get(root, set())
        roles = {sides[label] for label in marks}
        groups[str(i)] = "+".join(sorted(marks)) or f"component-{root:05}"
        if i in trained:
            reason = "selector_training"
        elif i in seen:
            reason = "previously_evaluated"
        elif root in train_roots:
            reason = "training_location"
        elif i in border:
            reason = "possible_training_overlap"
        elif any(abs(i-j) <= gap for j in trained):
            reason = "near_training_id"
        elif len(roles) != 1:
            reason = "unreviewed_location" if not roles else "ambiguous_location"
        else:
            role = next(iter(roles))
            lo, hi = role_ranges[role]
            if lo <= i <= hi:
                selected[role].append(i)
                continue
            reason = "outside_frozen_role_range"
        excluded[str(i)] = reason

    # Keep even weak matches and immediate neighbours out of evaluation
    # if they would overlap validation. Close frames on one side stay together.
    val = set(selected["validation"])
    blocked = {i for i in selected["evaluation"] if any(abs(i-j) <= gap for j in val)}
    for a, b, _ in links:
        if a in val:
            blocked.add(b)
        if b in val:
            blocked.add(a)
    for i in set(selected["evaluation"]) & blocked:
        excluded[str(i)] = "validation_boundary"
    selected["evaluation"] = [i for i in selected["evaluation"] if i not in blocked]
    return dict(**selected, groups=groups, excluded=excluded,
                components={str(i): roots[i] for i in ids})


def _save(path, payload):
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.read_bytes() != payload)):
        raise FileExistsError(f"Different or unsafe output path: {path}")
    if not path.exists():
        with path.open("xb") as file:
            file.write(payload)


def _finish(rows, matches, baseline, out, index):
    import cv2 as cv
    training, prior = _history(baseline)
    links = [e for edges in matches.values() for e in _links(edges)]
    result = partition(rows, training, prior, links)
    if not result["validation"] or not result["evaluation"]:
        raise ValueError("No independent validation or evaluation group after filtering")
    selected = set(result["validation"] + result["evaluation"])
    trained = set().union(*training.values())
    result.update(
        method="Songdo v2 visual landmarks and connected components, no flight metadata",
        opencv=cv.__version__, landmarks=LANDMARKS, training=training, previous=prior,
        index_sha256=hashlib.sha256(index.read_bytes()).hexdigest(),
        baseline_sha256=hashlib.sha256(baseline.read_bytes()).hexdigest(),
        images=len(rows), pairs_per_method=len(rows)*(len(rows)-1)//2,
        strong_links={k: sum(n >= MIN_INLIERS for _, _, n in _links(v)) for k, v in matches.items()},
        group_min_inliers=MIN_INLIERS, direct_guard_min_inliers=8, scale_range=[.7, 1.4],
        excluded_id_radius=GAP,
        nearest_training_id=min(abs(i-j) for i in selected for j in trained),
        nearest_validation_id=min(abs(i-j) for i in result["evaluation"] for j in result["validation"]),
    )
    if len(rows) > 619:
        # Reconstruct the original prefix without a dependency on its output
        # files. Record any newly revealed conflicts instead of swapping roles.
        original = set(sorted(rows, key=lambda i: rows[i]["offset"])[:619])
        prefix = partition(original, training, prior,
                           [e for e in links if e[0] in original and e[1] in original])
        result["frozen_role_ranges"] = ROLE_RANGES
        changes = {}
        for role, other in [("validation", "evaluation"), ("evaluation", "validation")]:
            before, after = set(prefix[role]), set(result[role])
            if before.intersection(result[other]):
                raise ValueError("An existing frame changed roles while expanding the prefix")
            changes[role] = dict(retained=len(before & after), removed=sorted(before - after),
                                 added=sorted(after - before))
        result["changes_since_619"] = changes
    out.mkdir(exist_ok=True, parents=True)
    for name, edges in matches.items():
        _save(out / f"{name}.csv", _csv(edges))
    _save(out / "split.json", json.dumps(result, indent=2, sort_keys=True).encode()+b"\n")
    print(f"{len(rows)} images, {len(result['validation'])} validation, "
          f"{len(result['evaluation'])} evaluation, {len(result['excluded'])} excluded")
    print(out / "split.json")
    return result


def build(index, out, *, data=DATA, baseline=None, workers=4):
    import cv2 as cv
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    rows = _index(index)
    baseline = baseline or index.parent / "baseline02" / "baseline.json"
    if workers < 1:
        raise ValueError("Expected at least one worker")
    images = {i: _thumbnail(data / "songdo-v2/train/images", row) for i, row in rows.items()}
    ids = sorted(images)
    pairs = {i: ids[n+1:] for n, i in enumerate(ids)}
    matches = {}
    for method in ("orb", "sift"):
        print(f"Auditing {len(ids)} JPEGs with {method}...", flush=True)
        matches[method] = _survey(images, pairs, method, workers)
    return _finish(rows, matches, baseline, out, index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Frozen Pilot 02 baseline.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        build(args.index, args.out, baseline=args.baseline, workers=args.workers)
    except ImportError as exc:
        parser.exit(1, f"{exc}. Install OpenCV with pip install 'volokitin-vision[legacy]'\n")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
