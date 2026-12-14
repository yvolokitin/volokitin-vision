"""Audit paired VisDrone jobs and restored native-frame jobs from saved predictions.

Invoke vis for a complete set of jobs or native for a complete set of transfer
variants. Native AP is recomputed with pycocotools. Output AP values are points.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics

from PIL import Image

from . import data17, detail09, full14, geometry10, rtx09, transfer19, vision17, vismetric17
from volokitin_vision.datasets.coco import _load_split
from volokitin_vision.detectors import Detection
from volokitin_vision.detectors.spatial import digest, restore


def read(path):
    return json.loads(path.read_bytes())


def check(value, message):
    if not value:
        raise ValueError(message)


def check_model(path, fit, categories):
    model, labels = restore(path)
    check(labels == categories and model.mode == fit["mode"]
          and sum(p.numel() for p in model.parameters()) == fit["parameters"]
          and digest(path) == fit["checkpoint_sha256"], f"Wrong checkpoint at {path}")


def vis_run(folder, frames, hashes, fingerprint):
    report = read(folder/"eval/report.json")
    fit = read(folder/"fit/report.json")
    path = folder/"eval/predictions.jsonl"
    check_model(folder/"fit/model.pt", fit, vision17.CATEGORIES)
    check(fit["checkpoint_sha256"] == report["checkpoint_sha256"]
          and all(report[k] == fit[k] for k in ("seed", "mode"))
          and report["frames"] == len(frames) and digest(path) == report["predictions_sha256"]
          and report["evaluation_sha256"] == fingerprint, f"Incorrect job record at {folder}")
    predictions, sizes = {}, {}
    with path.open() as stream:
        for frame, line in zip(frames, stream, strict=True):
            row = json.loads(line)
            pred = row["detections"]
            size = row["width"], row["height"]
            with Image.open(frame.path) as source:
                check(source.size == size, f"Wrong dimensions for {frame.name}")
            check(row["name"] == frame.name and hashes[frame.name] == row["sha256"]
                  and len(pred) <= 500 and pred == sorted(pred, key=lambda a: -a[4])
                  and all(0 < d[4] <= 1 and 1 <= d[5] <= 10 and d[0] >= 0 and d[1] >= 0
                          and d[0]+d[2] <= size[0]+1e-5 and d[1]+d[3] <= size[1]+1e-5 for d in pred),
                  f"Invalid VisDrone frame: {frame.name}")
            sizes[frame.name] = size
            predictions[frame.name] = pred
    scores = vismetric17.score({f.name: f.rows for f in frames}, predictions, image_sizes=sizes)
    check(scores == report["metrics"], f"VisDrone scoring differs for {folder}")
    return fit, scores


def vis(root, folder, output, preview=False):
    frames = data17.read_split(root, "val")
    fingerprint, hashes = vision17.identity(frames)
    training = data17.read_split(root, "train")
    train_hash, images = vision17.identity(training)
    check(not set(images.values()).intersection(hashes.values()), "Cross-split JPEG duplicate")
    check((len(frames), len(training)) == ((64, 256) if preview else (548, 6471)), "Unexpected data")
    rows = []
    for seed in ((42,) if preview else transfer19.SEEDS):
        controls = set()
        for mode in ("appearance", "detail"):
            fit, scores = vis_run(folder/f"{mode}-{seed}", frames, hashes, fingerprint)
            check(fit["mode"] == mode and fit["seed"] == seed and fit["train_sha256"] == train_hash
                  and fit["steps"] == (1200 if preview else 6471) and fit["batch"] == 8
                  and fit["visits"] == fit["steps"]*2
                  and fit["frames"] == fit["seen"] == len(training), "Incomplete training")
            controls.add((fit["batches_sha256"], fit["parameters"]))
            row = {k: v for k, v in scores.items() if k != "per_class"}
            row.update({r["name"]: r["ap"] for r in scores["per_class"].values()})
            rows.append(dict(mode=mode, seed=seed, **row))
        check(len(controls) == 1, "Training pairs differ")
    output.mkdir(parents=True, exist_ok=False)
    geometry10.save(output/"scores.csv", rows)
    deltas = [dict(seed=b["seed"], **{k: b[k]-a[k] for k in b if k not in ("seed", "mode")})
              for a, b in zip(rows[::2], rows[1::2], strict=True)]
    geometry10.save(output/"pairs.csv", deltas)
    decision = dict(average_delta=statistics.mean(r["ap"] for r in deltas),
                    pedestrian_delta=statistics.mean(r["pedestrian"] for r in deltas),
                    wins=sum(r["ap"] > 0 for r in deltas), preview=preview)
    decision["passed"] = None if preview else (
        decision["average_delta"] > 0 and decision["pedestrian_delta"] >= 0 and decision["wins"] >= 2)
    vision17.write(output/"decision.json", decision)
    return decision


def verify_training(fit, summary, draw, parent):
    fields = ("checkpoint_sha256", "origin", "seed", "steps", "batch", "batches_sha256",
              "task", "frames", "source_sha256", "image_ids", "parent_sha256")
    check(summary == {key: fit[key] for key in fields} and fit["mode"] == "detail"
          and fit["steps"] == 1000 and fit["batch"] == 6
          and fit["parent_sha256"] == parent and all(fit[k] == v for k, v in draw.items()),
          "Training record mismatch")


def verify_groups(frames, data, cats, groups):
    predicted = {r["image_id"]: [Detection(**d) for d in r["detections"]] for r in data}
    for frame in frames:
        rows = predicted[frame.image_id]
        check(len(rows) <= 500 and rows == sorted(rows, key=lambda a: -a.score)
              and all((d.name, d.category_id) == ("person", 1) and 0 < d.score <= 1
                      and 0 <= d.xyxy[0] < d.xyxy[2] <= frame.width
                      and 0 <= d.xyxy[1] < d.xyxy[3] <= frame.height for d in rows),
              f"Invalid native rows for {frame.image_id}")
    check(full14.summarize(frames, predicted, cats) == groups, "Incorrect aggregate or group scores")


def native(root, folder, models, output, origins, vis_models=None, coco_models=None):
    check(len(set(origins)) == len(origins) > 0 and set(origins) <= {"scratch", "coco", "vis"},
          "Invalid origins")
    parents = {}
    for origin in origins:
        for seed in transfer19.SEEDS:
            path = None
            if origin == "vis":
                check(vis_models is not None, "Supply --vis-models")
                path = vis_models/f"detail-{seed}/fit/model.pt"
            if origin == "coco":
                check(coco_models is not None, "Supply --coco-models")
                path = coco_models/f"coco-{seed}/model.pt"
            _, actual, parents[origin, seed] = transfer19.parent_info(path, seed)
            check(actual == origin, "Wrong parent model")
    controls = defaultdict(set)
    draws = {}
    scores, grouped = [], []
    for domain in ("uav", "sea", "native8"):
        cats, frames = _load_split(root/domain/"valid")
        identity = detail09._identity(frames)
        check(cats == transfer19.PERSON, "Unexpected category")
        subsets = [("uav", 5), ("sea", 2), ("sea", 10), ("sea", 50)]
        if domain == "native8":
            subsets = [subsets[0], subsets[-1]]
        else:
            subsets = [v for v in subsets if v[0] == domain]
        for task, count in subsets:
            for seed in transfer19.SEEDS:
                sets = []
                if (task, count, seed) not in draws:
                    draws[task, count, seed] = transfer19.target_data(root, task, seed, count)[1]
                draw = draws[task, count, seed]
                check(not set(draw["groups"]).intersection(dict(f.groups)["group_id"] for f in frames),
                      "Training group reused in validation")
                for origin in origins:
                    name = f"{origin}-{task}-{count}-{seed}"
                    job = folder/name/domain
                    report = read(job/"report.json")
                    fit = read(models/name/"report.json")
                    path = job/"predictions.jsonl"
                    verify_training(fit, report["fit"], draw, parents[origin, seed])
                    check_model(models/name/"model.pt", fit, cats)
                    check((fit["task"], fit["frames"], fit["seed"], fit["origin"]) == (task, count, seed, origin)
                          and report["evaluation_sha256"] == identity and domain == report["domain"]
                          and digest(path) == report["predictions_sha256"], name)
                    with path.open() as stream:
                        data = list(map(json.loads, stream))
                    matches = all((r["image_id"], r["pixel_sha256"], r["width"], r["height"])
                                  == (f.image_id, f.pixel_sha256, f.width, f.height)
                                  for r, f in zip(data, frames, strict=True))
                    check(matches, "Unexpected native observations")
                    verify_groups(frames, data, cats, report["groups"])
                    labels = read(root/domain/"valid/_annotations.coco.json")
                    verify = rtx09.quality(labels, data)
                    agg = report["groups"]["all"]
                    rtx09._verify_quality(verify, agg)
                    check(verify["short_top500"] == agg["short_hits"], "Short matches differ")
                    sets.append((fit["source_sha256"], fit["batches_sha256"], fit["steps"], fit["batch"]))
                    for group, metrics in report["groups"].items():
                        row = dict(task=task, frames=count, domain=domain, origin=origin, seed=seed, group=group,
                                   ap=None if metrics["ap"] is None else metrics["ap"]*100,
                                   ap_small=None if metrics["ap_small"] is None
                                   else metrics["ap_small"]*100,
                                   short=metrics["short_hits"], budget=metrics["matched"]["small_tp"],
                                   unmatched=metrics["matched"]["fp"])
                        row.update({k: metrics["fixed"][k] for k in ("gt", "tp", "fp", "fn", "small_tp")})
                        grouped.append(row)
                        if group == "all":
                            scores.append(row)
                            controls[task, count, domain, origin].add(seed)
                check(len(set(sets)) == 1, "Inconsistent target draws or training crops")
    means = []
    for (task, count, domain, origin), seeds in controls.items():
        check(seeds == set(transfer19.SEEDS), "Missing seed")
        info = dict(task=task, frames=count, domain=domain, origin=origin)
        runs = [r for r in scores if all(r[k] == v for k, v in info.items())]
        means.append(dict(**info, **{k: statistics.mean(r[k] for r in runs)
                                    for k in runs[0] if k not in (*info, "seed", "group")},
                          small_sd=statistics.stdev(r["ap_small"] for r in runs)))
    check(all(math.isfinite(r["ap"]) for r in means), "Invalid AP")
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("means", means), ("scores", scores), ("groups", grouped)):
        geometry10.save(output/f"{name}.csv", table)
    return dict(verified=len(scores))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("vis", "native"):
        sub = actions.add_parser(action)
        for key in ("root", "folder", "output"):
            sub.add_argument("--"+key, type=Path, required=True)
        if action == "vis":
            sub.add_argument("--preview", action="store_true")
        else:
            sub.add_argument("--models", type=Path, required=True)
            sub.add_argument("--vis-models", type=Path)
            sub.add_argument("--coco-models", type=Path)
            sub.add_argument("--origins", nargs="+", default=["scratch", "coco", "vis"])
    args = vars(parser.parse_args())
    fn = vis if args.pop("action") == "vis" else native
    print(fn(**args))
