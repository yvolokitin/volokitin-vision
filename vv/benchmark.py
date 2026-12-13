"""Paired Songdo runs with a fixed RF-DETR Small and a CPU window selector."""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import platform
from statistics import mean
from time import perf_counter

import numpy as np
from PIL import Image

from .compare import load_selector, matches, summary
from .dynamic import Policy
from .infer import GRID, STRIDE, THRESHOLD, SUPPORT, detect, device_sync
from .paths import DATA
from .selector import training_rows
from .train import _name


MODES = ("grid", "dynamic")
DATASETS = dict(pilot="pilot1024", holdout="holdout60", replication="replication101")


def evaluation_frames(data, subset, meta):
    """Select the original 8 + 18 or the new frames, independently of the fitted selector."""
    if subset == "pilot":
        original = {s["id"] for s in training_rows(data["sources"], 250)}
        frames = [s for s in data["sources"] if s["id"] not in original]
    elif subset in ("holdout", "replication"):
        frames = [s for s in data["sources"] if s["split"] == "valid"]
    else:
        raise ValueError("Unknown subset")
    ids, scenes = set(meta["ids"]), set(meta["scenes"])
    if not frames or len({s["id"] for s in frames}) != len(frames):
        raise ValueError("Missing or repeated frames")
    if any(s["id"] in ids or s["scene"] in scenes for s in frames):
        raise ValueError("Selector training overlaps the evaluation set")
    return frames


def measure(image, model, selector, policy, support, repeats, index, sync, support_grid=False, retry=False):
    # Alternate which mode is first both within a frame and across frames.
    observations = {key: [] for key in MODES}
    first = {}
    for rep in range(repeats):
        for mode in (MODES[::-1] if (index + rep) % 2 else MODES):
            net = selector if mode == "dynamic" or support_grid else None
            sync()
            start = perf_counter()
            result = detect(model, image, net, policy, support, grid=mode == "grid",
                            retry=retry and mode == "dynamic")
            sync()
            observations[mode].append(perf_counter() - start)
            if mode not in first:
                first[mode] = result
            elif (result[1:] != first[mode][1:] or result[0].shape != first[mode][0].shape
                  or not np.allclose(result[0], first[mode][0], atol=1e-4)):
                raise ValueError(f"Inconsistent repeated predictions for {mode} at frame {index}")
    return first, observations


def evaluate(source, predictions, timings):
    frame = dict(id=source["id"], file_name=source["file_name"], gt=len(source["boxes"]))
    for mode, (preds, side, origins, calls, extra) in predictions.items():
        crops = [(x, y, side) for x, y in origins] + extra
        covered = sum(any(x <= a and a+w <= x+size and y <= b and b+h <= y+size
                          for x, y, size in crops) for a, b, w, h in source["boxes"])
        frame[mode] = dict(tile=side, origins=origins, extra_xy_side=extra, calls=calls, covered=covered,
                           seconds=mean(timings[mode]), timings=timings[mode], xyxy_score=preds.tolist(),
                           tp=matches(preds, source["boxes"]))
        strict = preds[preds[:, 4] > THRESHOLD]
        frame[mode]["strict_tp"] = matches(strict, source["boxes"])
        frame[mode]["strict_count"] = len(strict)
    return frame


def aggregate(frames):
    totals = summary(frames, MODES)
    gt = sum(f["gt"] for f in frames)
    for mode in MODES:
        items = [f[mode] for f in frames]
        calls = [r["calls"] for r in items]
        tp = sum(r["strict_tp"] for r in items)
        count = sum(r["strict_count"] for r in items)
        totals[mode].update(mean_calls=mean(calls), min_calls=min(calls), max_calls=max(calls),
                            strict=dict(tp=tp, fp=count-tp, fn=gt-tp, recall=tp/gt if gt else None,
                                        precision=tp/count if count else None))
    grid, dynamic = totals["grid"], totals["dynamic"]
    speedup = grid["mean_seconds"] / dynamic["mean_seconds"]
    delta = (dynamic["tp"] - grid["tp"]) * 100 / gt if gt else None
    return dict(summary=totals, speedup=speedup, recall_delta_pp=delta,
                target_met=delta is not None and speedup >= 2 and delta >= -2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=_name, required=True)
    parser.add_argument("--selector", type=_name, required=True)
    parser.add_argument("--subset", choices=DATASETS, required=True)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="0 = all frames")
    parser.add_argument("--side", type=int, default=Policy.side)
    parser.add_argument("--min-gain", type=float, default=Policy.min_gain)
    parser.add_argument("--weak-mass", type=float, default=Policy.weak_mass,
                        help="Use six 1536 crops below this total heat. 0 disables the fallback")
    controls = parser.add_mutually_exclusive_group()
    controls.add_argument("--support-grid", action="store_true", help="Use selector support on the full grid too")
    controls.add_argument("--revisit", action="store_true", help="Experimental second pass for dense regions")
    controls.add_argument("--strict", action="store_true", help="Use raw score > 0.25 for both modes")
    args = parser.parse_args()
    if args.repeats < 1 or args.limit < 0 or not 128 < args.side <= 2160:
        parser.error("Check repeats, limit and side")
    try:
        policy = Policy(side=args.side, min_gain=args.min_gain, weak_mass=args.weak_mass)
    except ValueError as error:
        parser.error(str(error))
    support = None if args.strict else SUPPORT
    out = DATA / "comparisons" / args.run
    if out.exists() or out.is_symlink() or out.parent.is_symlink():
        parser.error(f"Choose a new run directory. Cannot use {out}")
    dataset = DATASETS[args.subset]
    data = json.loads((DATA / "prepared" / dataset / "manifest.json").read_bytes())
    folder = DATA / "runs" / args.selector
    meta = json.loads((folder / "selector.json").read_bytes())
    train = json.loads((DATA / "prepared" / _name(meta["dataset"]) / "manifest.json").read_bytes())
    frames = evaluation_frames(data, args.subset, meta)[:args.limit or None]

    sync = device_sync(args.device)
    import torch
    from rfdetr import RFDETRSmall

    selector = load_selector(folder, train)
    model = RFDETRSmall(device=args.device)
    report = dict(dataset=dataset, subset=args.subset, source_sha256=data["source_sha256"],
                  model="RFDETRSmall-COCO", device=args.device, tile=GRID, stride=STRIDE,
                  threshold=THRESHOLD, support=support, support_grid=args.support_grid,
                  policy=asdict(policy), seams=True, revisit=args.revisit,
                  nms_iou_grid=.5, match_iou=.5, selector=args.selector, repeats=args.repeats,
                  selector_sha256=hashlib.sha256((folder / "selector.pt").read_bytes()).hexdigest(),
                  train_source_sha256=meta["source_sha256"], python=platform.python_version(),
                  versions={p: version(p) for p in ("torch", "torchvision", "rfdetr", "numpy", "Pillow")},
                  threads=torch.get_num_threads(), frames=[])
    out.mkdir(parents=True, exist_ok=False)
    for i, source in enumerate(frames):
        with Image.open(DATA / "songdo-v2/train/images" / source["file_name"]) as im:
            image = im.convert("RGB")
        if image.size != (source["width"], source["height"]):
            raise ValueError(f"Image size mismatch: {source['file_name']}")
        if i == 0:
            for mode in MODES:
                net = selector if mode == "dynamic" or args.support_grid else None
                detect(model, image, net, policy, support, grid=mode == "grid",
                       retry=args.revisit and mode == "dynamic")
                sync()
        predictions, timings = measure(image, model, selector, policy, support, args.repeats, i, sync,
                                       args.support_grid, args.revisit)
        row = evaluate(source, predictions, timings)
        report["frames"].append(row)
        print(f"{i+1}/{len(frames)} {source['file_name']}  {row['dynamic']['calls']} windows", flush=True)

    result = aggregate(report["frames"])
    report.update(result)
    with (out / "report.json").open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
