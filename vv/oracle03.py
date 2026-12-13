"""Pilot 03 geometric audit. Only the oracle sees annotations when choosing windows.

The objective counts each ground-truth box once if fully visible in any crop.
It does not estimate detector Recall. Coordinates follow vv.dynamic.plan, including
the last legal origin on each axis. The selector's margin only affects its search.
"""
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path

from .dynamic import Policy, choose_crops, plan


BUDGETS = (4, 5, 6, 7, 8, 10, 12)
PILOT02 = Policy(side=1088, step=32, margin=64, min_windows=4, max_windows=8,
                 min_gain=3.5, weak_mass=12.)
MAX_NODES = 20_000  # Per image and budget. Deterministic limit, independent of CPU speed.


def _candidates(boxes, width, height, side, step):
    """Map each maximal bitset of visible boxes to one representative origin."""
    def axis(dim, length):
        last = max(0, length - side)
        positions = {}
        for p in [*range(0, last, step), last]:
            mask = sum(1 << i for i, b in enumerate(boxes)
                       if p <= b[dim] and b[dim] + b[dim+2] <= p + side)
            positions.setdefault(mask, p)
        return positions

    xs, ys = axis(0, width), axis(1, height)
    options = {}
    for ymask, y in ys.items():
        for xmask, x in xs.items():
            options.setdefault(xmask & ymask, (x, y))
    # Replacing a crop by a superset cannot decrease union coverage.
    maximal = {}
    for m in sorted(options, key=int.bit_count, reverse=True):
        if m and not any(m & other == m for other in maximal):
            maximal[m] = options[m]
    return maximal


def _covered(boxes, origins, side):
    return sum(any(x <= a and a+w <= x+side and y <= b and b+h <= y+side
                   for x, y in origins) for a, b, w, h in boxes)


def _solve(options, budget, max_nodes=MAX_NODES):
    """Maximum coverage by at most budget crops. Return a witness and a certified bound."""
    universe = 0
    for m in options:
        universe |= m
    remaining = universe
    chosen = []
    while remaining and len(chosen) < budget:
        m = max(options, key=lambda a: (a & remaining).bit_count())
        chosen.append(options[m])
        remaining &= ~m
    best = universe.bit_count() - remaining.bit_count()
    if not remaining:
        return best, best, chosen, 0

    # First decide boxes with the fewest possible crops. Every optimum either
    # takes one of these crops or excludes this box from the final union.
    order = [(1 << i, [m for m in options if m & (1 << i)])
             for i in range(universe.bit_length()) if universe & (1 << i)]
    order.sort(key=lambda pair: len(pair[1]))
    nodes = unresolved = 0

    def visit(open_bits, excluded, score, path):
        nonlocal best, chosen, nodes, unresolved
        if score > best:
            best, chosen = score, path
        slots = budget - len(path)
        upper = score + open_bits.bit_count()
        if not slots or upper <= best:
            return
        if nodes >= max_nodes:
            unresolved = max(unresolved, upper)
            return
        nodes += 1
        if slots == 1:
            m = max((a for a in options if not a & excluded),
                    key=lambda a: (a & open_bits).bit_count(), default=0)
            if m and score + (m & open_bits).bit_count() > best:
                best, chosen = score + (m & open_bits).bit_count(), path + [options[m]]
            return
        # Sum of the largest marginal gains ignores overlaps and is an upper bound.
        if upper > best + 3:
            gains = sorted(((m & open_bits).bit_count() for m in options if not m & excluded),
                           reverse=True)
            if score + sum(gains[:slots]) <= best:
                return
        bit, choices = next(pair for pair in order if pair[0] & open_bits)
        seen = []
        for m in choices:
            gain = m & open_bits
            if m & excluded or any(gain & other == gain for other in seen):
                continue
            seen.append(gain)
            visit(open_bits ^ gain, excluded, score + gain.bit_count(), path + [options[m]])
            if upper <= best:
                return
        visit(open_bits ^ bit, excluded | bit, score, path)

    visit(universe, 0, 0, [])
    return best, max(best, unresolved), chosen, nodes


def _metrics(gt, selector, oracle, upper):
    return dict(gt=gt, selector_covered=selector, oracle_covered=oracle, oracle_upper=upper,
                selector_coverage=selector/gt if gt else None, oracle_coverage=oracle/gt if gt else None,
                oracle_upper_coverage=upper/gt if gt else None, bound_gap=upper-oracle,
                gap_pp=100*(oracle-selector)/gt if gt else None)


def _frame(source, heat):
    width, height, boxes = source["width"], source["height"], source["boxes"]
    # Freeze all network choices before doing any geometric scoring.
    plans = []
    for k in BUDGETS:
        policy = replace(PILOT02, min_windows=k, max_windows=k, weak_mass=0)
        origins = plan(heat, width, height, policy)
        if len(origins) != k:
            raise ValueError(f"Image {source['id']} cannot fit {k} distinct candidates")
        plans.append(("fixed", policy.side, origins))
    plans.append(("pilot02", *choose_crops(heat, width, height, PILOT02)))
    candidates, solved = {}, {}
    for mode, side, origins in plans:
        k = len(origins)
        if side not in candidates:
            candidates[side] = _candidates(boxes, width, height, side, PILOT02.step)
        if (side, k) not in solved:
            solved[side, k] = _solve(candidates[side], k)
        oracle, upper, witness, nodes = solved[side, k]
        selector = _covered(boxes, origins, side)
        # The observed selector is itself feasible, including the 1152-stride fallback.
        if selector > oracle:
            oracle, witness = selector, origins
        if oracle > upper or _covered(boxes, witness, side) != oracle:
            raise RuntimeError(f"Invalid coverage certificate for {source['id']}")
        yield dict(id=source["id"], file_name=source["file_name"], split=source["split"],
                   mode=mode, windows=k, side=side, fallback=side != PILOT02.side,
                   **_metrics(len(boxes), selector, oracle, upper), exact=oracle == upper, nodes=nodes,
                   selector_origins=json.dumps(origins), oracle_origins=json.dumps(witness))


def _aggregate(rows):
    def total(key):
        return sum(row[key] for row in rows)

    return dict(frames=len(rows), mean_windows=total("windows")/len(rows),
                exact_frames=total("exact"), fallback_frames=total("fallback"),
                **_metrics(total("gt"), total("selector_covered"),
                           total("oracle_covered"), total("oracle_upper")))


def run(sources, heats, out):
    """Write frames.csv and summary.json into a new directory and return the summary."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    by_split, ids = {}, set()
    for source in sources:
        i, split = source["id"], source["split"]
        if i in ids or split not in ("validation", "evaluation"):
            raise ValueError(f"Unexpected split or repeated frame {i}")
        ids.add(i)
        by_split.setdefault(split, []).extend(_frame(source, heats[i]))
    if not ids:
        raise ValueError("No frames to audit")
    summary = dict(metric="Full-box coverage pooled over GT, not detector recall",
                   oracle="Maximum coverage on the aligned grid, at most K crops. "
                          "A positive bound_gap means a lower bound with an unresolved gap in boxes.",
                   policy=asdict(PILOT02), budgets=list(BUDGETS), max_nodes=MAX_NODES, splits={})
    for split, rows in by_split.items():
        fixed = {str(k): _aggregate([r for r in rows if r["mode"] == "fixed" and r["windows"] == k])
                 for k in BUDGETS}
        summary["splits"][split] = dict(fixed=fixed, pilot02=_aggregate(
            [r for r in rows if r["mode"] == "pilot02"]))
    out.mkdir(parents=True, exist_ok=False)
    with (out / "frames.csv").open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=next(iter(by_split.values()))[0].keys())
        writer.writeheader()
        for rows in by_split.values():
            writer.writerows(rows)
    with (out / "summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, allow_nan=False)
    return summary
