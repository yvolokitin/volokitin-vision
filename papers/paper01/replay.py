"""Recompute three post hoc Songdo comparisons from saved M4 predictions.

The original controls ZIP supplies the 1024-pixel proposals, preview maps
and labels. The separate 1280-pixel proposals cover the evaluation split.
No inference or timing is performed. Only numerical data are read from ZIPs.
"""

import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
from zipfile import Path as ZipPath
from zipfile import ZipFile

import numpy as np


PRIMARY_SHA256 = "e41783195b23a108bd5ec2579dab0532a1f87fceb79510665a844d0b70f6b01e"
CONTROLS_SHA256 = "53f99dff0a79ce3e6904c0ea49bf6754a1ac48dec93bd919beec461929e88c22"
WIDE_SHA256 = "e7f6040622ed82990e2710a10198b2728aa102546e12e93b77a21ee95710fe3b"
GRID = [(x, y) for y in (0, 832, 1136) for x in (0, 832, 1664, 2496, 2816)]
WIDE = [(x, y) for y in (0, 880) for x in (0, 1040, 2080, 2560)]
WIDTH, HEIGHT = 3840, 2160


def _read_wide(folder, ids):
    """Hash array values in a fixed order, independent of NPZ compression."""
    digest = hashlib.sha256()
    names = [f"1280_{x}_{y}" for x, y in WIDE]
    frames = {}
    for frame in sorted(ids):
        digest.update(frame.to_bytes(4, "little"))
        raw = (folder / f"{frame:05}.npz").read_bytes()
        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            if sorted(data.files) != sorted(names):
                raise ValueError(f"Unexpected 1280 tile keys in frame {frame}")
            boxes = [data[name] for name in names]
        for rows in boxes:
            if rows.dtype != "<f8" or rows.ndim != 2 or rows.shape[1] != 5:
                raise ValueError(f"Expected float64 xyxy-score rows in frame {frame}")
            digest.update(len(rows).to_bytes(4, "little"))
            digest.update(rows.tobytes())
        frames[frame] = np.vstack(boxes)
    if digest.hexdigest() != WIDE_SHA256:
        raise ValueError("1280-pixel proposals differ from the original score > 0.25 subset")
    return frames


def _preview_layout(heat):
    # Keep the original float64 reduction order even for near-tied tile masses.
    h, w = heat.shape
    x = (np.arange(w) + 0.5) * WIDTH / w
    y = (np.arange(h)[:, None] + 0.5) * HEIGHT / h
    cells = [(x >= l) & (x < l + 1024) & (y >= t) & (y < t + 1024) for l, t in GRID]
    mass = np.clip((heat.astype(float) - 0.003) / 0.08, 0, 1) ** 0.6
    selected = np.zeros(len(GRID), bool)
    for _ in range(8):
        scores = [mass[c].sum() if not selected[j] else -1 for j, c in enumerate(cells)]
        best = np.argmax(scores)
        selected[best] = True
        mass[cells[best]] *= 0.01
    return selected


def _area(boxes):
    return (boxes[:, 2:4] - boxes[:, :2]).prod(axis=1)


def _intersection(a, b):
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    return np.maximum(hi - lo, 0).prod(axis=2)


def _merge(boxes, tiles, layouts, origins, side):
    """Each column tracks one layout, including its own eligible seam edges."""
    order = np.argsort(-boxes[:, 4], kind="stable")
    p = boxes[order]
    live = layouts[tiles[order]]
    area = _area(p)
    overlap = _intersection(p, p)
    iou = overlap / (area[:, None] + area[None, :] - overlap)
    for first, later in zip(*np.where(np.triu(iou > 0.5, 1))):
        live[later] &= ~live[first]

    # Every seam decision uses the same post-NMS boxes.
    keep = live.copy()
    pairs = ((area[:, None] < area[None, :]) & (overlap >= 0.8 * area[:, None])
             & (p[:, 4, None] <= p[None, :, 4]))
    for small, large in zip(*np.where(pairs)):
        for j, (x, y) in enumerate(origins):
            for edge, line in enumerate((x, y, x + side, y + side)):
                axis = edge % 2
                other = 1 - axis
                if not 0 < line < (WIDTH, HEIGHT)[axis] or abs(p[small, edge] - line) > 4:
                    continue
                if not p[large, axis] < line < p[large, axis + 2]:
                    continue
                start = (x, y)[other]
                if (min(p[small, other + 2], p[large, other + 2]) > start
                        and max(p[small, other], p[large, other]) < start + side):
                    keep[small] &= ~(live[large] & layouts[j])
    return p, keep


def _match(p, gt, keep):
    """Greedy one-to-one matching in score order, breaking IoU ties by label index."""
    overlap = _intersection(p, gt)
    iou = overlap / (_area(p)[:, None] + _area(gt)[None, :] - overlap)
    matched = np.zeros((len(gt), keep.shape[1]), bool)
    for j in np.flatnonzero((iou >= 0.5).any(axis=1)):
        free = keep[j].copy()
        for k in np.argsort(-iou[j], kind="stable"):
            if iou[j, k] < 0.5:
                break
            take = free & ~matched[k]
            matched[k] |= take
            free &= ~take
    return matched


def _frames(archive, ids):
    for frame in ids:
        with np.load(io.BytesIO(archive.read(f"inputs/{frame:05}.npz")), allow_pickle=False) as data:
            gt = data["xywh"]
            gt[:, 2:] += gt[:, :2]
            yield frame, gt, data["candidates"], data["tile"], data["heat"]


def _fixed_layout(frames):
    # All 6,435 choices, in lexicographic order. Lower scores cannot suppress
    # a box above 0.25, so the search only needs proposals above this threshold.
    choices = np.array(list(combinations(range(15), 8)))
    layouts = np.zeros((15, len(choices)), bool)
    layouts[choices.T, np.arange(len(choices))] = True
    hits = np.zeros(len(choices), int)
    counts = np.zeros_like(hits)
    for _, gt, boxes, tiles, _ in frames:
        high = boxes[:, 4] > 0.25
        p, keep = _merge(boxes[high], tiles[high], layouts, GRID, 1024)
        hits += _match(p, gt, keep).sum(axis=0)
        counts += keep.sum(axis=0)
    # At equal TP, minimizing the number of predictions minimizes FP.
    return layouts[:, np.lexsort((counts, -hits))[0]]


def _quota(p, full, heat):
    high = full & (p[:, 4] > 0.25)
    weak = np.flatnonzero(full & ~high)
    k = np.count_nonzero(p[weak, 4] > float(np.float32(0.225)))
    x, y = ((p[weak, :2] + p[weak, 2:4]) * (60 / WIDTH, 34 / HEIGHT)).astype(int).T
    padded = np.pad(heat, 1)
    support = np.logical_or.reduce([padded[y + j, x + i] >= 0.05 for j in range(3) for i in range(3)])
    # Selection changes membership only. The masks preserve the detector order.
    score = high.copy()
    priority = high.copy()
    score[weak[:k]] = True
    priority[weak[np.argsort(~support, kind="stable")[:k]]] = True
    return high, score, priority


def replay(controls: Path | ZipPath, wide: Path | ZipPath) -> dict[int, dict[str, int]]:
    """Return one row per evaluation frame after selection on validation only."""
    raw = controls.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONTROLS_SHA256:
        raise ValueError("Unexpected SHA-256 for the Songdo controls archive")
    results = {}
    with ZipFile(io.BytesIO(raw)) as archive:
        items = json.loads(archive.read("inputs/index.json"))["items"]
        validation = [r["id"] for r in items if r["split"] == "validation"]
        evaluation = [r["id"] for r in items if r["split"] == "evaluation"]
        wide_boxes = _read_wide(wide, evaluation)
        fixed = _fixed_layout(_frames(archive, validation))
        for frame, gt, boxes, tiles, heat in _frames(archive, evaluation):
            layouts = np.column_stack((fixed, _preview_layout(heat), np.ones(15, bool)))
            p, keep = _merge(boxes, tiles, layouts, GRID, 1024)
            high, score, priority = _quota(p, keep[:, 2], heat)
            placement = keep[:, :2] & (p[:, 4, None] > 0.25)
            masks = np.column_stack((placement, high, score, priority))
            baseline, adaptive, shared, ranked, supported = _match(p, gt, masks).T

            # All eight wide tiles are active in the only wide layout.
            rows = wide_boxes[frame]
            wp, wk = _merge(rows, np.zeros(len(rows), int), np.ones((8, 1), bool), WIDE, 1280)
            broad = _match(wp, gt, wk)[:, 0]
            row = dict(
                gt=len(gt),
                fixed_tp=baseline.sum(), fixed_fp=placement[:, 0].sum() - baseline.sum(),
                map_tp=adaptive.sum(), map_fp=placement[:, 1].sum() - adaptive.sum(),
                map_gain=(adaptive & ~baseline).sum(), map_loss=(baseline & ~adaptive).sum(),
                wide_tp=broad.sum(), wide_fp=wk.sum() - broad.sum(),
                wide_gain=(broad & ~adaptive).sum(), wide_loss=(adaptive & ~broad).sum(),
                strong=high.sum(), strong_tp=shared.sum(), quota=score.sum() - high.sum(),
                score_weak_tp=ranked.sum() - shared.sum(), map_weak_tp=supported.sum() - shared.sum(),
                weak_gain=(supported & ~ranked).sum(), weak_loss=(ranked & ~supported).sum(),
            )
            results[frame] = {key: int(value) for key, value in row.items()}
    return results


def rebuild(folder: Path | ZipPath) -> dict[int, dict]:
    """Rematch primary detections, retain measured timings and replay controls."""
    data = (folder / "primary.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != PRIMARY_SHA256:
        raise ValueError("Unexpected SHA-256 for primary detections and timings")
    rows = replay(folder / "controls.zip", folder / "wide")
    primary = json.loads(data)
    if len(primary) != len(rows) or {r["id"] for r in primary} != rows.keys():
        raise ValueError("Primary and control frame IDs differ")
    for frame in primary:
        row = rows[frame["id"]]
        row["group"] = frame["group"]
        gt = np.array(frame["xywh"], dtype=float)
        if len(gt) != row["gt"]:
            raise ValueError("Different annotation counts for the same frame")
        gt[:, 2:] += gt[:, :2]
        for device in ("m4", "rtx"):
            for method in ("grid", "fixed", "dynamic"):
                key = f"{device}_{method}"
                ms, boxes = frame[key]
                # The final boxes already follow the detector's stable score order.
                p = np.asarray(boxes, dtype=float).reshape(-1, 5)
                tp = int(_match(p, gt, np.ones((len(p), 1), bool)).sum())
                row[key + "_tp"] = tp
                row[key + "_fp"] = len(p) - tp
                row[key + "_ms"] = ms
    return rows
