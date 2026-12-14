"""Measure multi-view agreement on the VV Field training holdout.

Run python -m benchmarks.field32_consensus --help. Collection is CPU-only.
Each transformed image contributes at most one supporting prediction per
hypothesis. Neither collection nor selection opens validation or native data.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision.detectors.field import consensus, decode, net

from . import vismetric17
from .field32_decode import rows
from .field32_eval import select


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write(path, obj):
    with path.open("x", encoding="utf-8") as out:
        out.write(_json(obj) + "\n")


def _panel(root):
    frames = select(root, "balanced", None)
    if len(frames) != 70 or len({f.name.split("_")[0] for f in frames}) != 10:
        raise ValueError("Expected 70 held-out training frames from ten prefixes")
    identity = [[f.name, net.digest(f.path), f.rows] for f in frames]
    return frames, hashlib.sha256(_json(identity).encode()).hexdigest()


def _views(recipe):
    recipe = decode.checked(recipe)
    views = recipe["views"]
    if (
        len(views) != 4
        or len({v for v, _ in views}) != 2
        or any(sorted(m for u, m in views if u == v) != [0, 1] for v, _ in views)
    ):
        raise ValueError("Expected two scales with both orientations per scale")
    return recipe


def collect(root, checkpoint, recipe_path, cache):
    """Cache per-view proposals, preserving view identity and native coordinates."""
    torch.set_num_threads(2)
    frames, panel_hash = _panel(root)
    source = json.loads(recipe_path.read_text())
    sha = net.digest(checkpoint)
    if source["sha256"] != sha:
        raise ValueError("Recipe does not belong to this checkpoint")
    recipe = _views(source["quality"])
    model, step = net.restore(checkpoint, "cpu")
    if tuple(model.names) != vismetric17.CLASSES:
        raise ValueError("Expected the ten VisDrone classes")
    model.to(memory_format=torch.channels_last)
    cache.mkdir(parents=True, exist_ok=True)
    identity = {
        "checkpoint": sha,
        "panel": panel_hash,
        "recipe": recipe,
        "step": step,
        "decoder_sha256": net.digest(decode.__file__),
        "network_sha256": net.digest(net.__file__),
        "device": "cpu",
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "pillow": Image.__version__,
    }
    plan = cache / "plan.json"
    if plan.exists():
        if json.loads(plan.read_text()) != identity:
            raise ValueError("Cannot reuse a different checkpoint, panel or decoder")
    else:
        _write(plan, identity)
    started = time.monotonic()
    for i, f in enumerate(frames):
        dest = cache / (f.name + ".npz")
        info = dest.with_suffix(".json")
        if info.exists():
            if json.loads(info.read_text())["sha256"] != net.digest(dest):
                raise ValueError("Changed cached proposals for " + f.name)
            continue
        with Image.open(f.path) as im:
            image = im.convert("RGB")
        t0 = time.monotonic()
        values = [decode.proposals(model, image, v, flip=m) for v, m in recipe["views"]]
        seconds = time.monotonic() - t0
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            path = Path(tmp) / dest.name
            np.savez(path, *values)
            os.replace(path, dest)
            record = {
                "size": image.size,
                "sha256": net.digest(dest),
                "seconds": seconds,
                "count": [len(a) for a in values],
            }
            manifest = path.with_suffix(".json")
            _write(manifest, record)
            os.replace(manifest, info)
        print(
            f"{i + 1}/{len(frames)} {f.name} {sum(record['count'])} rows "
            f"{seconds:.2f} s, total {time.monotonic() - started:.1f} s",
            flush=True,
        )


def variants():
    """Two geometries, two suppression schedules and nine ranking rules."""
    scores = [("base", 0.0)]
    for name in ("mirror", "scale", "second", "mean"):
        scores.extend((name, alpha) for alpha in (0.35, 0.70))
    for equalize in (False, True):
        for again in (False, True):
            for signal, alpha in scores:
                yield {
                    "signal": signal,
                    "alpha": alpha,
                    "equalize": equalize,
                    "again": again,
                }


def soft_variants():
    """Exploratory follow-up. Retain the tails that a second NMS would delete."""
    control = next(variants())
    yield {**control, "soft_iou": 0.0, "power": 1}
    for signal, alpha in (("base", 0.0), ("second", 0.35)):
        for threshold in (0.45, 0.55, 0.65):
            for power in (1, 2):
                yield {
                    **control,
                    "signal": signal,
                    "alpha": alpha,
                    "soft_iou": threshold,
                    "power": power,
                }


def partition(frames):
    """Hold back three of ten prefixes, stratifying by number of frames alone."""
    groups = {}
    for frame in frames:
        groups.setdefault(frame.name.split("_")[0], []).append(frame.name)
    if len(groups) != 10:
        raise ValueError("Expected ten training prefixes")
    order = sorted(groups, key=lambda k: (-len(groups[k]), k))
    check = [key for i in (1, 4, 7) for key in groups[order[i]]]
    tune = [name for key in groups if key not in order[1::3] for name in groups[key]]
    return sorted(tune), sorted(check)


def _support(anchors, pool, recipe):
    """Compute one confidence and one coordinate vote per class and view.

    Evidence uses the best aligned proposal, never a sum over neighboring
    cells. A view's box is its weighted centroid. Its final weight depends
    on the single strongest agreeing prediction rather than proposal count.
    """
    strengths = np.zeros((len(anchors), 4), dtype=np.float32)
    centers = np.zeros((len(anchors), 4, 4), dtype=np.float32)
    weights = np.zeros_like(strengths)
    for idx, view, strength, ov, score, group in consensus.witnesses(
        anchors, pool, 4, recipe["quality"]
    ):
        strengths[idx, view] = strength
        votes = (ov >= recipe["vote"]) * np.power(score, recipe["power"])
        mass = votes.sum(axis=1, keepdims=True)
        center = votes @ group[:, :4] / np.maximum(mass, 1e-20)
        centers[idx, view] = center
        weights[idx, view] = np.where(mass[:, 0] > 0, strength**2, 0.0)
    norm = weights.sum(axis=1, keepdims=True)
    total = (centers * weights[:, :, None]).sum(axis=1)
    fused = np.where(norm > 0, total / np.maximum(norm, 1e-20), anchors[:, :4])
    return strengths, fused


def _signals(strengths, views):
    """Distinguish a reflected partner from support at a different scale."""
    order = sorted(range(4), key=lambda k: tuple(views[k]))
    x = strengths[:, order].reshape(-1, 2, 2)
    mirror = x.min(axis=2).max(axis=1)
    scale = x.max(axis=2).min(axis=1)
    return {
        "mirror": mirror,
        "scale": scale,
        "second": consensus.second(strengths),
        "mean": np.sort(strengths, axis=1)[:, :3].mean(axis=1),
    }


def evidence(arrays, recipe):
    """Replicate the deployed pre-NMS cap and attach independent view IDs."""
    recipe = _views(recipe)
    if len(arrays) != 4:
        raise ValueError("Expected four proposal arrays")
    anchors, pool = consensus.prepare_views(arrays, recipe)
    strengths, fused = _support(anchors, pool, recipe)
    return anchors, fused, _signals(strengths, recipe["views"])


def rerank(
    features, size, iou, *, signal, alpha, equalize, again, soft_iou=0.0, power=1
):
    """Conservative shrinkage toward corroborated confidence, then optional NMS."""
    anchors, fused, signals = features
    if equalize:
        anchors = anchors.copy()
        anchors[:, :4] = fused
    out = consensus.rank(
        anchors,
        size,
        None if signal == "base" else signals[signal],
        alpha=alpha,
        threshold=soft_iou,
        power=power,
    )
    if again:
        # Keep the new score unchanged while suppressing same-class duplicates.
        ones = np.ones((len(out), 1), dtype=out.dtype)
        return decode.suppress(np.concatenate((out, ones), axis=1), iou=iou)
    return out


def _events(truth, pred, sizes):
    """Class-aware micro TP/FP events at IoU 0.50 with DET ignore rules."""
    events = []
    for key in sorted(truth):
        gt, dt = vismetric17._filter(
            vismetric17._rows(truth[key], True),
            vismetric17._rows(pred[key], False),
            sizes[key],
        )
        dt = dt[:500]
        for cls in np.unique(dt[:, 5]):
            boxes = dt[dt[:, 5] == cls]
            labels = gt[gt[:, 5] == cls]
            status = vismetric17._match(labels, boxes)[:, 0]
            valid = status >= 0
            events.append(np.column_stack((boxes[valid, 4], status[valid])))
    if not events:
        return np.empty((0, 2), dtype=np.float64)
    all_events = np.concatenate(events)
    return all_events[np.argsort(-all_events[:, 0], kind="stable")]


def _counts(events, target, budget):
    """Compare equal TP counts without splitting tied scores."""
    values = events[:, 0]
    hits = events[:, 1].astype(np.int64)
    fixed = values > 0.25
    tp = int(hits[fixed].sum())
    fp = int(fixed.sum()) - tp
    if target is None:
        target = tp
    matched = 0 if target == 0 else None
    if target > 0:
        k = np.searchsorted(np.cumsum(hits), target)
        if k < len(hits):
            # A tie that skips the exact target is not an equal-recall result.
            selected = values >= values[k]
            if hits[selected].sum() == target:
                matched = int(selected.sum()) - target
    misses = values[hits == 0]
    threshold = float(misses[budget]) if len(misses) > budget else 0.0
    return {
        "tp025": tp,
        "fp025": fp,
        "target_tp": target,
        "matched_fp": matched,
        "tp_budget": int(hits[values > threshold].sum()),
    }


def measure(frames, output, sizes, target=None):
    truth = {f.name: f.rows for f in frames}
    predictions = {key: rows(output[key]) for key in truth}
    result = vismetric17.score(truth, predictions, image_sizes=sizes)
    counts = _counts(_events(truth, predictions, sizes), target, len(frames) // 2)
    return dict(
        ap=result["ap"],
        ap50=result["ap50"],
        ap75=result["ap75"],
        macro_ap=result["macro_ap"],
        ar500=result["ar500"],
        pedestrian=result["per_class"]["1"]["ap"],
        **counts,
    )


def choose(results):
    """Control is the first recipe. Ties retain the earlier declaration."""
    control = results[0]["matched_fp"]
    if control is None:
        raise ValueError("Unreachable control operating point")
    eligible = (
        r for r in results if r["matched_fp"] is not None and r["matched_fp"] <= control
    )
    return max(eligible, key=lambda r: r["ap"])


def _cached(cache, frame):
    key = frame.name
    record = json.loads((cache / (key + ".json")).read_text())
    path = cache / (key + ".npz")
    if net.digest(path) != record["sha256"]:
        raise ValueError("Changed cached proposals for " + key)
    with Image.open(frame.path) as im:
        size = im.size
    if list(size) != record["size"]:
        raise ValueError("Changed frame size")
    with np.load(path, allow_pickle=False) as archive:
        arrays = [archive[f"arr_{i}"] for i in range(4)]
    if [len(x) for x in arrays] != record["count"]:
        raise ValueError("Wrong number of proposals")
    for x in arrays:
        if (
            x.ndim != 2
            or x.shape[1] != 7
            or x.dtype != np.float32
            or not np.isfinite(x).all()
            or (x[:, :2] < 0).any()
            or (x[:, 2:4] > size).any()
            or (x[:, 2:4] <= x[:, :2]).any()
            or not np.isin(x[:, 4], np.arange(10)).all()
            or (x[:, 5:] < 0).any()
            or (x[:, 5:] > 1).any()
        ):
            raise ValueError("Invalid cached proposal")
    return arrays, size


def search(root, cache, output, *, soft=False):
    torch.set_num_threads(1)
    frames, panel_hash = _panel(root)
    info = json.loads((cache / "plan.json").read_text())
    if (
        info["panel"] != panel_hash
        or info["decoder_sha256"] != net.digest(decode.__file__)
        or info["network_sha256"] != net.digest(net.__file__)
    ):
        raise ValueError("Different holdout or detection code")
    recipe = _views(info["recipe"])
    tune, check = partition(frames)
    rules = list(soft_variants() if soft else variants())
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "source": info,
        "experiment": "exploratory soft decay" if soft else "primary",
        "tune": tune,
        "check": check,
        "variants": rules,
        "code_sha256": net.digest(__file__),
        "consensus_sha256": net.digest(consensus.__file__),
        "selection": "Highest tune AP at no more FP than control for its TP above 0.25. "
        "Ties by earliest index. Check and all frames scored only after selection.",
    }
    _write(output / "plan.json", plan)
    by_name = {f.name: f for f in frames}
    sizes, elapsed, inventory = {}, {}, {}
    decisions = [{} for _ in rules]

    def process(names):
        for name in names:
            arrays, sizes[name] = _cached(cache, by_name[name])
            inventory[name] = net.digest(cache / (name + ".json"))
            t0 = time.perf_counter()
            feats = evidence(arrays, recipe)
            elapsed[name] = time.perf_counter() - t0
            for values, params in zip(decisions, rules, strict=True):
                values[name] = rerank(feats, sizes[name], recipe["iou"], **params)

    def evaluate(names, stage):
        results = []
        sample = [by_name[k] for k in names]
        target = None
        with (output / (stage + ".csv")).open(
            "x", encoding="utf-8", newline=""
        ) as file:
            for i, values in enumerate(decisions):
                m = measure(sample, values, sizes, target)
                if i == 0:
                    target = m["tp025"]
                result = dict(index=i, **rules[i], **m)
                if not i:
                    writer = csv.DictWriter(
                        file, fieldnames=result, lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(result)
                file.flush()
                results.append(result)
        return results

    process(tune)
    train = evaluate(tune, "tune")
    best = choose(train)["index"]
    _write(output / "selected.json", train[best])
    print("Selected on seven prefixes", train[best], flush=True)
    process(check)
    held = evaluate(check, "check")
    full = evaluate(sorted(by_name), "all")
    report = {
        "selected": best,
        "seconds": elapsed,
        "frame_manifests": inventory,
        "results": {
            label: {"control": table[0], "selected": table[best]}
            for label, table in (("tune", train), ("check", held), ("all", full))
        },
    }
    _write(output / "report.json", report)
    print(_json(report["results"]), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="action", required=True)
    collect_args = steps.add_parser("collect", help="Run the four saved views on CPU")
    score_args = steps.add_parser(
        "search", help="Replay proposals and evaluate agreement"
    )
    for sub in (collect_args, score_args):
        sub.add_argument(
            "--root", type=Path, required=True, help="VisDrone extraction directory"
        )
        sub.add_argument(
            "--cache", type=Path, required=True, help="Local proposal directory"
        )
    collect_args.add_argument("--checkpoint", type=Path, required=True)
    collect_args.add_argument("--recipe", type=Path, required=True)
    score_args.add_argument("--output", type=Path, required=True)
    score_args.add_argument(
        "--soft", action="store_true", help="Run the separate soft-decay follow-up"
    )
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.root, args.checkpoint, args.recipe, args.cache)
    else:
        search(args.root, args.cache, args.output, soft=args.soft)


if __name__ == "__main__":
    main()
