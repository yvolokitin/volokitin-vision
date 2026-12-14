"""Lock a Field recipe on held-out training frames and evaluate it in a fresh process."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision.detectors.field.decode import (
    checked,
    decoder,
    finish,
    infer,
    proposals,
)
from volokitin_vision.detectors.field.net import digest, restore

from . import vismetric17
from .field32_decode import rows, variants
from .field32_eval import select


def view_set(scales, mirrors):
    return [(v, flip) for v in scales for flip in range(1 + mirrors)]


def families():
    scales = (0.75, 1.0, 1.4, 1.9)
    for count in range(1, len(scales) + 1):
        for group in itertools.combinations(scales, count):
            for mirror in (False, True):
                yield view_set(group, mirror)


def write(folder, name, obj):
    with (folder / name).open("x") as out:
        json.dump(obj, out, indent=2, allow_nan=False)


def distill(report):
    return {k: v for k, v in report.items() if k != "per_class"} | {
        "pedestrian": report["per_class"]["1"]["ap"]
    }


def choose(root, model, sha, folder, sweep):
    """Rank by weighted DET AP. The fast mode costs one native-scale pass."""
    split = select(root, "balanced", None)
    truth = {f.name: f.rows for f in split}
    chosen = json.loads((sweep / "selected.json").read_text())
    params = decoder(chosen)
    with (sweep / "metrics.csv").open() as f:
        ranking = list(csv.DictReader(f))
    settings = list(variants())
    if len(ranking) != len(settings) or any(
        int(r["index"]) != i
        or decoder(r) != settings[i]
        or not 0 <= float(r["ap"]) <= 100
        for i, r in enumerate(ranking)
    ):
        raise ValueError("Incomplete decoder search")
    winner = max(ranking, key=lambda r: float(r["ap"]))
    if any(float(chosen[k]) != float(v) for k, v in winner.items()):
        raise ValueError("Winner differs from ranking")
    plan = json.loads((sweep / "plan.json").read_text())
    if (
        plan["checkpoint"] != sha
        or plan["frames"] != sorted(truth)
        or plan["variants"] != settings
    ):
        raise ValueError("Wrong sweep or selection set")
    views = list(families())
    write(
        folder,
        "plan.json",
        {
            "sha256": sha,
            "frames": sorted(truth),
            "decoder": params,
            "selection": "highest DET AP, ties to lowest pixel cost then index",
            "variants": views,
        },
    )
    sizes = {}
    all_views = views[-1]
    predictions = [{} for v in views]
    for i, f in enumerate(split):
        with Image.open(f.path) as im:
            image = im.convert("RGB")
        sizes[f.name] = image.size
        raw = {
            view: proposals(model, image, view[0], flip=view[1]) for view in all_views
        }
        for v, p in zip(views, predictions, strict=True):
            p[f.name] = rows(finish(np.concatenate([raw[key] for key in v]), **params))
        if (i + 1) % 10 == 0:
            print("views", i + 1, len(split), flush=True)
    records = []
    with (folder / "search.csv").open("x") as log:
        for i, (v, p) in enumerate(zip(views, predictions, strict=True)):
            record = dict(
                index=i,
                pixels=sum(s * s for s, _ in v),
                views=json.dumps(v),
                **distill(vismetric17.score(truth, p, image_sizes=sizes)),
            )
            if i == 0:
                writer = csv.DictWriter(
                    log, fieldnames=record.keys(), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(record)
            log.flush()
            records.append(record)
            print(i, round(record["ap"], 3), flush=True)
    best = max(records, key=lambda r: (r["ap"], -r["pixels"]))
    recipes = {}
    for mode, v in [("fast", [(1.0, 0)]), ("quality", views[best["index"]])]:
        recipes[mode] = dict(views=v, **params)
    write(folder, "recipe.json", dict(sha256=sha, **recipes))
    print("chosen", best, flush=True)


def disjoint(root, frames):
    train = {
        f.stem.split("_")[0]
        for f in (root / "VisDrone2019-DET-train" / "images").glob("*.jpg")
    }
    if not train:
        raise ValueError("No training image prefixes")
    return [f for f in frames if f.name.split("_")[0] not in train]


def validation(root, model, folder, recipe):
    frames = select(root, "val", None)
    if len(frames) != 548:
        raise ValueError("Expected complete VisDrone2019-DET validation")
    if model.names != tuple(vismetric17.CLASSES):
        raise ValueError("Expected ten VisDrone classes")
    sizes = {}
    pred = {}
    timings = []
    with (folder / "predictions.jsonl").open("x") as out:
        for i, f in enumerate(frames):
            with Image.open(f.path) as im:
                image = im.convert("RGB")
            sizes[f.name] = image.size
            start = time.monotonic()
            pred[f.name] = rows(infer(model, image, recipe))
            timings.append(time.monotonic() - start)
            print(
                json.dumps(
                    {
                        "name": f.name,
                        "size": image.size,
                        "rows": pred[f.name],
                        "seconds": timings[-1],
                    },
                    allow_nan=False,
                ),
                file=out,
            )
            if (i + 1) % 25 == 0:
                print("vis", i + 1, round(sum(timings), 1), flush=True)
    result = {"seconds": sum(timings)}
    for name, panel in [("val", frames), ("disjoint", disjoint(root, frames))]:
        scores = vismetric17.score(
            {f.name: f.rows for f in panel},
            {f.name: pred[f.name] for f in panel},
            image_sizes=sizes,
        )
        result[name] = dict(frames=len(panel), **scores)
        print(name, len(panel), distill(scores), flush=True)
    return result


def native(root, model, folder, recipe):
    from volokitin_vision.datasets.coco import read_frame
    from volokitin_vision.detectors import Detection

    from . import evidence31

    if model.names not in (tuple(vismetric17.CLASSES), ("person",)):
        raise ValueError("Unexpected person class mapping")
    datasets = evidence31.cohorts(root)
    predictions = {}
    timings = {}
    for domain, data in datasets.items():
        dest = predictions[domain] = {}
        timings[domain] = []
        for f in data.valid:
            image = read_frame(f.path)
            start = time.monotonic()
            boxes = infer(model, image, recipe, person=True)
            timings[domain].append(time.monotonic() - start)
            dest[f.image_id] = [
                Detection(1, "person", s, (x, y, r, b), 0, (0, 0, *image.size))
                for x, y, r, b, k, s in boxes.tolist()
                if s > 0
            ]
            print(
                domain,
                f.image_id,
                len(boxes),
                round(timings[domain][-1], 3),
                flush=True,
            )
    raw = evidence31.pack(datasets, predictions)
    (folder / "predictions.bin").write_bytes(raw)
    scores = evidence31.summarize(datasets, raw)
    print(json.dumps(scores), flush=True)
    return {"seconds": timings, "native": scores}


def run(args):
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    sha = digest(args.checkpoint)
    model, step = restore(args.checkpoint, args.device)
    model.to(memory_format=torch.channels_last)
    if args.task == "choose":
        if model.names != tuple(vismetric17.CLASSES):
            raise ValueError("Expected VisDrone classes")
        return choose(args.root, model, sha, folder, args.sweep)
    options = json.loads(args.recipe.read_text())
    if options["sha256"] != sha:
        raise ValueError("Checkpoint mismatch")
    recipe = checked(options[args.mode])
    manifest = {
        "sha256": sha,
        "step": step,
        "device": args.device,
        "mode": args.mode,
        "recipe": recipe,
        "parameters": sum(p.numel() for p in model.parameters()),
        "task": args.task,
    }
    write(folder, "plan.json", manifest)
    measure = validation if args.task == "val" else native
    result = measure(args.root, model, folder, recipe)
    raw = folder / ("predictions.jsonl" if args.task == "val" else "predictions.bin")
    result["predictions_sha256"] = digest(raw)
    write(folder, "report.json", dict(**manifest, **result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("choose", "val", "native"))
    for key in ("root", "output", "checkpoint", "recipe", "sweep"):
        parser.add_argument(
            "--" + key, type=Path, required=key not in ("recipe", "sweep")
        )
    parser.add_argument("--device", default="mps")
    parser.add_argument("--mode", choices=("fast", "quality"), default="fast")
    torch.set_num_threads(2)
    run(parser.parse_args())
