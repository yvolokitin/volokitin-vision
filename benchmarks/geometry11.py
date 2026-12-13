"""Pilot 11 full-population geometry, on the same controls as Pilot 10.

Pass the tuple from geometry10.infer(model, pixels) once per frame. Coverage
is nonexclusive. Only the diagnostic substitutions use the true box geometry.
"""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean, median

import numpy as np

from . import geometry10 as geo


def _central_iou(box, prediction):
    x, y, r, b = box
    l, t, u, v = prediction
    inter = max(0., min(r, u)-max(l, x))*max(0., min(b, v)-max(t, y))
    if not inter:
        return 0.
    return inter/((r-x)*(b-y)+(u-l)*(v-t)-inter)


def _offsets(box, width):
    """Check the periodic positions against an explicit list of valid translations."""
    values = geo.offsets(box, width)
    l, _, r, _ = box
    valid = range(math.ceil(-l/4)*4, math.floor((width-r)/4)*4+1, 4)
    origin = valid.index(0)
    for shift, dx in zip(geo.SHIFTS, values, strict=True):
        if dx != valid[(origin+shift//4) % len(valid)] or l+dx < 0 or r+dx > width:
            raise ValueError("Invalid horizontal control")
        yield shift, dx


def measure(frame, inference):
    """Return all shifted stage flags and one geometry row per unshifted GT."""
    grid, reach, arrays, _ = inference
    extent = frame.width, frame.height
    if grid.shape != (math.ceil(frame.height/4), math.ceil(frame.width/4), 4):
        raise ValueError("Grid does not cover this frame at stride 4")
    if len(arrays) != len(geo.STAGES)-1 or not np.isfinite(grid).all() or (grid[..., 2:] <= 0).any():
        raise ValueError("Invalid inference")
    dense = geo.clipped(grid[..., :2], grid[..., 2:], extent)
    checks, geometry = [], []
    for ann, (_, box) in zip(frame.annotation_ids, frame.boxes, strict=True):
        key = dict(frame=frame.image_id, group=dict(frame.groups)["group_id"], annotation=ann)
        l, t, r, b = box
        for shift, dx in _offsets(box, frame.width):
            target = l+dx, t, r+dx, b
            flags = [geo.covered(target, geo.nearby(dense, target, reach))]
            flags.extend(geo.covered(target, arr) for arr in arrays)
            if flags != sorted(flags, reverse=True):
                raise ValueError("Coverage increased after filtering")
            hits = dict(zip(geo.STAGES, flags, strict=True))
            checks.append(dict(**key, shift=shift, dx=dx, **hits))
            if shift == 0:
                row = geo.diagnose(grid, box, extent)
                i, j = math.floor((l+r)/8), math.floor((t+b)/8)
                iou = _central_iou(box, dense[j, i])
                if iou >= .5 and not hits["dense"]:
                    raise ValueError("Missing hit in the central cell")
                dw = abs(math.log(row["width_ratio"]))
                dh = abs(math.log(row["height_ratio"]))
                geometry.append(dict(**key, **row, center_error=math.hypot(row["dx"], row["dy"]),
                                     center_iou=iou, abs_log_width=dw, abs_log_height=dh,
                                     log_size_error=(dw+dh)/2, **hits))
    return checks, geometry


def _key(row):
    return row["frame"], row["group"], row["annotation"]


def _index(checks, geometry):
    indexed = defaultdict(dict)
    for row in checks:
        indexed[_key(row)][row["shift"]] = row
    if (not geometry or len(indexed) != len(geometry) or len(checks) != len(geometry)*len(geo.SHIFTS)
            or len({_key(r) for r in geometry}) != len(geometry)):
        raise ValueError("Missing or repeated annotations or shifts")
    for row in geometry:
        controls = indexed[_key(row)]
        if (set(controls) != set(geo.SHIFTS) or any(row[k] != controls[0][k] for k in geo.STAGES)
                or len({c["dx"] for c in controls.values()}) != len(geo.SHIFTS)
                or controls[0]["dx"] != 0):
            raise ValueError("Inconsistent controls")
    return indexed


def save(out, checks, geometry):
    """Write all records and group summaries. Medians use every GT in the stratum."""
    indexed = _index(checks, geometry)
    totals, summaries = [], []
    for group in ["all", *sorted({r["group"] for r in geometry})]:
        for band in ("all", "lt12"):
            sample = [r for r in geometry if group in ("all", r["group"]) and band in ("all", r["band"])]
            if not sample:
                continue
            key = dict(group=group, band=band, gt=len(sample))
            counts = {s: {k: sum(indexed[_key(r)][s][k] for r in sample) for k in geo.STAGES}
                      for s in geo.SHIFTS}
            totals.extend(dict(**key, shift=s, **hits) for s, hits in counts.items())
            controls = {"control_"+k: mean(counts[s][k] for s in geo.SHIFTS if s) for k in geo.STAGES}
            medians = {"median_"+k: median(r[k] for r in sample)
                       for k in ("width_ratio", "height_ratio", "center_error", "center_iou",
                                 "abs_log_width", "abs_log_height", "log_size_error")}
            missed = [r for r in sample if not r["dense"]]
            repairs = {k: sum(r["repair"] == k for r in missed)
                       for k in ("center_only", "size_only", "either", "neither")}
            summaries.append(dict(**key, **counts[0], **controls, **medians, misses=len(missed), **repairs))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("by-gt", checks), ("geometry", geometry), ("totals", totals), ("summary", summaries)):
        geo.save(out/(name+".csv"), rows)
