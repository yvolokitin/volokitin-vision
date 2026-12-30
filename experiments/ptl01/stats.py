"""Paired image bootstrap of COCO box AP from two COCOeval objects.

Images are resampled with replacement and both detectors see the same draw.
Matching is kept from the full evaluation, so only the accumulation repeats.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

GRID = np.linspace(0, 1, 101)


def pack(ev, area=0):
    """Per category: image index, matches [T, D] and ignore flags of score-ordered detections."""
    ids = ev.params.imgIds
    n, areas = len(ids), len(ev.params.areaRng)
    where = {k: i for i, k in enumerate(ids)}
    out = []
    for c in range(len(ev.params.catIds)):
        block = ev.evalImgs[(c * areas + area) * n : (c * areas + area + 1) * n]
        good = np.zeros(n)
        score, image, match, skip = [], [], [], []
        for e in block:
            if e is None:
                continue
            i = where[e["image_id"]]
            good[i] = np.sum(np.asarray(e["gtIgnore"]) == 0)
            m = np.asarray(e["dtMatches"])
            score.append(np.asarray(e["dtScores"], float))
            image.append(np.full(m.shape[1], i))
            match.append(m > 0)
            skip.append(np.asarray(e["dtIgnore"], bool))
        if not score or not good.sum():
            out.append(None)
            continue
        order = np.argsort(-np.concatenate(score), kind="mergesort")
        m = np.concatenate(match, 1)[:, order]
        s = np.concatenate(skip, 1)[:, order]
        out.append((np.concatenate(image)[order], m & ~s, ~m & ~s, good))
    return out


def ap(packed, count=None):
    """Mean AP in points for image multiplicities `count`. None means every image once."""
    values = []
    for row in packed:
        if row is None:
            continue
        image, hit, miss, good = row
        w = np.ones(len(good)) if count is None else count
        total = float(good @ w)
        if total == 0:
            continue
        d = w[image]
        tp, fp = np.cumsum(hit * d, 1), np.cumsum(miss * d, 1)
        recall = tp / total
        precision = tp / np.maximum(tp + fp, 1e-12)
        precision = np.maximum.accumulate(precision[:, ::-1], 1)[:, ::-1]
        for r, p in zip(recall, precision, strict=True):
            at = np.searchsorted(r, GRID, side="left")
            values.append(np.where(at < len(p), p[np.minimum(at, len(p) - 1)], 0).mean() if len(p) else 0)
    return 100 * float(np.mean(values))


def _draws(job):
    a, b, seeds = job
    n = len(next(r for r in a if r is not None)[3])
    out = []
    for s in seeds:
        w = np.bincount(np.random.default_rng(s).integers(0, n, n), minlength=n).astype(float)
        out.append(ap(b, w) - ap(a, w))
    return out


def paired(first, second, draws=600, workers=10, area=0):
    """Difference second − first in points and its 95% percentile interval over images."""
    a, b = pack(first, area), pack(second, area)
    if first.params.imgIds != second.params.imgIds:
        raise ValueError("Different image lists")
    seeds = np.array_split(np.arange(draws), workers)
    with ProcessPoolExecutor(workers) as pool:
        d = np.concatenate(list(pool.map(_draws, [(a, b, s) for s in seeds])))
    return {
        "delta": ap(b) - ap(a),
        "low": float(np.percentile(d, 2.5)),
        "high": float(np.percentile(d, 97.5)),
        "draws": draws,
    }


def _means(job):
    a, b, seeds = job
    n = len(next(r for r in a[0] if r is not None)[3])
    out = []
    for s in seeds:
        w = np.bincount(np.random.default_rng(s).integers(0, n, n), minlength=n).astype(float)
        out.append(np.mean([ap(p, w) for p in b]) - np.mean([ap(p, w) for p in a]))
    return out


def averaged(firsts, seconds, draws=600, workers=6):
    """Like `paired` for the mean over training seeds. Every fit sees the same image draw."""
    if any(e.params.imgIds != firsts[0].params.imgIds for e in (*firsts, *seconds)):
        raise ValueError("Different image lists")
    a, b = [pack(e) for e in firsts], [pack(e) for e in seconds]
    with ProcessPoolExecutor(workers) as pool:
        d = np.concatenate(list(pool.map(_means, [(a, b, s) for s in np.array_split(np.arange(draws), workers)])))
    delta = np.mean([ap(p) for p in b]) - np.mean([ap(p) for p in a])
    return dict(delta=float(delta), low=float(np.percentile(d, 2.5)), high=float(np.percentile(d, 97.5)), draws=draws)
