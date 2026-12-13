"""COCO-style 101-point AP for ordinary non-crowd xyxy annotations."""
import numpy as np

from ..tiling import iou


_THRESHOLDS = np.linspace(0.5, 0.95, 10)
_RECALL = np.linspace(0., 1., 101)
_HEIGHTS = ((0, 16), (16, 32), (32, 64), (64, 128), (128, float("inf")))


def _class_ap(frames, eligible):
    """Match in score order, preferring in-range GT to ignored GT at every IoU."""
    count = sum(eligible(g) for gt, _, _ in frames for g in gt)
    if not count:
        return None
    scores, matches = [], []
    for gt, detections, overlaps in frames:
        valid = [eligible(g) for g in gt]
        used = [set() for _ in _THRESHOLDS]
        for det, row in zip(detections, overlaps, strict=True):
            # Ties go to the last GT in annotation order, as in COCOeval.
            choices = sorted(row, key=lambda pair: (valid[pair[1]], *pair), reverse=True)
            in_range = eligible(det.xyxy)
            if not choices and not in_range:
                continue
            flags = [0 if in_range else -1] * len(_THRESHOLDS)
            for overlap, index in choices:
                for t, threshold in enumerate(_THRESHOLDS):
                    if overlap < threshold:
                        break
                    if index not in used[t] and flags[t] != 1 and flags[t] != -2:
                        used[t].add(index)
                        flags[t] = 1 if valid[index] else -2
            scores.append(det.score)
            matches.append(flags)
    if not scores:
        return np.zeros(len(_THRESHOLDS))
    ranked = np.asarray(matches)[np.argsort(-np.asarray(scores), kind="stable")]
    values = []
    for column in ranked.T:
        keep = column[column >= 0]
        hits = keep.cumsum()
        precision = hits / np.arange(1, len(hits) + 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        indices = np.searchsorted(hits / count, _RECALL)
        values.append(np.append(envelope, 0.)[indices].mean())
    return np.asarray(values)


def average_precision(truth, predicted, categories, *, max_detections=500):
    """Apply one per-frame budget across classes, then macro-average supported classes.

    Inputs match metrics(). Values are fractions. A stratum without GT is null.
    Out-of-range unmatched detections and matches to out-of-range GT are ignored.
    """
    if type(max_detections) is not int or max_detections < 1:
        raise ValueError("max_detections must be a positive integer")
    if truth.keys() != predicted.keys():
        raise ValueError("Mismatched ground-truth and prediction image IDs")
    ranked = {key: sorted(ds, key=lambda d: -d.score)[:max_detections] for key, ds in predicted.items()}
    strata = {"all": lambda box: True,
              "small": lambda box: (box[2] - box[0]) * (box[3] - box[1]) < 1024}
    for lo, hi in _HEIGHTS:
        label = f"{lo}-{hi}" if hi != float("inf") else f"{lo}+"
        strata[label] = lambda box, a=lo, b=hi: a <= box[3] - box[1] < b
    results = {name: [] for name in strata}
    for c in categories:
        frames = []
        for key in sorted(truth):
            gt = [b for cid, b in truth[key] if cid == c.category_id]
            ds = [d for d in ranked[key] if d.category_id == c.category_id]
            overlaps = [[(value, i) for i, b in enumerate(gt) if (value := iou(d.xyxy, b)) >= 0.5]
                        for d in ds]
            frames.append((gt, ds, overlaps))
        for name, eligible in strata.items():
            value = _class_ap(frames, eligible)
            if value is not None:
                results[name].append(value)

    def mean(name, *, first=False):
        if not results[name]:
            return None
        values = np.asarray(results[name])
        return float(np.mean(values[:, 0] if first else values))

    return dict(max_detections=max_detections, ap=mean("all"), ap50=mean("all", first=True),
                ap_small=mean("small"), ap50_small=mean("small", first=True),
                ap_by_height={k: mean(k) for k in strata if k not in ("all", "small")})
