"""One fixed-budget continuation and post-export evaluation of VV Field Wide-Rank."""

from __future__ import annotations

import copy
import fcntl
import json
import math
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from tools import fieldnext_kit as kit
from tools import fieldnext_split as split
from tools.cocolab_results import pack_predictions
from tools.field_runtime import now, read, save, sha
from volokitin_vision import load_model
from volokitin_vision.detectors.field import net

from . import field32_all, field32_coco, field32_person, field32_speed
from . import fieldnext_loss as objective
from .fit_field32 import average_weights, dump


def update(model, samples, opt, variant, bf16):
    device = next(model.parameters()).device
    pixels, target = [
        torch.from_numpy(np.stack(arr)).to(device) for arr in zip(*samples)
    ]
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        out = model(pixels.permute(0, 3, 1, 2))
    loss = objective.loss(out, target, variant)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 5.0, error_if_nonfinite=True, foreach=False
    )
    opt.step()
    value = float(loss.detach())
    if not math.isfinite(value):
        raise ValueError("Non-finite training loss")
    return value


def probe(app, device, folder):
    """Two updates at full GPU shape and a portable reload before starting the queue."""
    from pycocotools import mask
    from pycocotools.cocoeval import COCOeval

    boxes = [[0.0, 0.0, 12.0, 16.0]]
    if (
        mask.iou(boxes, boxes, [0])[0, 0] != 1
        or COCOeval(iouType="bbox").params.maxDets[-1] != 100
    ):
        raise ValueError("COCO API probe failed")
    torch.manual_seed(5107)
    record = kit.parent(app)
    model = net.build(record).to(device, memory_format=torch.channels_last).train()
    model.stem.requires_grad_(False).eval()
    cuda = device == "cuda"
    side, batch = (640, 10) if cuda else (160, 2)
    data = np.array([[79, 8, 7, side - 4, side - 4], [0, 20, 20, 44, 51]], np.float32)
    pixels = np.random.default_rng(42).integers(
        0, 256, (batch, side, side, 3), dtype=np.uint8
    )
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-4,
        fused=cuda,
        foreach=False,
    )
    losses = []
    for variant in ("base", "fusion"):
        y = objective.encoder(model, variant)(data, [], side, 80, (0, 0, side, side))
        losses.append(update(model, [(p, y) for p in pixels], opt, variant, cuda))
    record.update(state=model.cpu().state_dict(), step=record["step"] + 2)
    dump(folder / "probe.pt", record)
    out = folder / "model.zip"
    restored = kit.portable(app, record, sha(folder / "probe.pt"), out)
    dump(folder / "portable.pt", restored)
    detector = load_model("field", checkpoint=folder / "portable.pt", device=device)
    preds = detector.adapter.predict_frame(Image.fromarray(pixels[0]), 0.0)
    if not preds:
        raise ValueError("COCO probe produced no detections")
    return {
        "loss": losses,
        "detections": len(preds),
        "portable_bytes": out.stat().st_size,
    }


def _fit(model, groups, options, args, folder, resume):
    device = args.device
    model.to(device, memory_format=torch.channels_last).train()
    model.stem.requires_grad_(False).eval()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    levels = [[], []]
    for k, p in model.named_parameters():
        if p.requires_grad:
            levels[int(not k.startswith(("mid.", "deep.")))].append(p)
    opt = torch.optim.AdamW(
        [{"params": part} for part in levels],
        lr=args.lr,
        weight_decay=0.01,
        foreach=False,
        fused=args.bf16 and device == "cuda",
    )
    start, elapsed = 0, 0.0
    log_path = folder / "loss.jsonl"
    if resume:
        last = torch.load(folder / "resume.pt", map_location="cpu", weights_only=True)
        if last["options"] != options:
            raise ValueError("Changed Field Next snapshot configuration")
        start = last["step"]
        if type(start) is not int or not 1 <= start <= args.steps:
            raise ValueError("Invalid training step")
        model.load_state_dict(last["state"])
        ema.load_state_dict(last["ema"])
        opt.load_state_dict(last["opt"])
        del last
        elapsed = field32_person._resume_log(log_path, start)
    encode = objective.encoder(model, args.variant)
    begin = time.monotonic()
    with log_path.open("a") as log:
        source = objective.batches(args, groups, encode, start)
        for i, samples in enumerate(source, start):
            step = i + 1
            base = (
                args.lr
                * min(1.0, 0.1 + step / min(200, args.steps * 0.1))
                * (0.12 + 0.88 * (1 + math.cos(math.pi * i / args.steps)) / 2)
            )
            for g, m in zip(opt.param_groups, (0.18, 1.0), strict=True):
                g["lr"] = base * m
            value = update(model, samples, opt, args.variant, args.bf16)
            if step % 4 == 0 or step == args.steps:
                average_weights(ema, model, 0.96 * (1 - math.exp(-step / 160)))
            saving = step % args.save == 0 or step == args.steps
            if saving or step % 25 == 0 or step == start + 1:
                row = json.dumps(
                    {
                        "step": step,
                        "loss": value,
                        "lr": base,
                        "seconds": elapsed + time.monotonic() - begin,
                    },
                    allow_nan=False,
                )
                print(row, file=log, flush=True)
                print(row, flush=True)
            if saving:
                os.fsync(log.fileno())
                dump(
                    folder / "resume.pt",
                    {
                        "options": options,
                        "step": step,
                        "state": model.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                    },
                )
    return ema.state_dict()


def fit(app, work, data, job, device, *, smoke=False):
    stage, variant = job
    args = SimpleNamespace(
        **split.schedule(stage, variant, smoke),
        root=data,
        coco=data / "train2017",
        subset=None,
        cache=None,
        smoke=smoke,
        coco_crops="paired",
        device=device,
        trial_id=kit.trial_id(sha(app), job),
    )
    torch.manual_seed(args.seed)
    record = kit.parent(app)
    source = work / "parent.pt"
    if source.exists():
        existing = net.load_record(source)
        if (
            existing.keys() != record.keys()
            or existing["state"].keys() != record["state"].keys()
            or any(existing[k] != v for k, v in record.items() if k != "state")
            or any(
                not torch.equal(existing["state"][k], v)
                for k, v in record["state"].items()
            )
        ):
            raise ValueError("Different initial weights")
        del existing
    else:
        dump(source, record)
    labels = data / "annotations" / "instances_train2017.json"
    if sha(labels) != split.TRAIN_SHA256 or field32_person.DEMO_IDS != split.DEMO_IDS:
        raise ValueError("Unexpected training data")
    selection = split.holdout_ids(read(labels))
    excluded = set(split.DEMO_IDS)
    if stage == "screen":
        excluded.update(selection)
    groups, names, ids = field32_all.read(args, excluded)
    frames = groups["coco80"]
    if (
        names != tuple(record["names"])
        or ids != list(record["category_ids"])
        or (not smoke and len(frames) != 118287 - len(excluded))
    ):
        raise ValueError("Unexpected COCO vocabulary or split")
    folder = work / "fit"
    settings = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k != "workers"
    }
    options = dict(
        **settings,
        sha256=sha(source),
        training={"coco80": [len(frames), sum(len(f.boxes) for f in frames)]},
        heldout=selection if stage == "screen" else [],
        names=list(names),
        category_ids=ids,
        manifest=field32_person.fingerprint(groups, args),
    )
    resume = (folder / "resume.pt").is_file()
    if not resume and folder.exists() and not (folder / "recipe.json").exists():
        folder.rename(work / f"interrupted-{time.time_ns()}")
    if folder.exists():
        if read(folder / "options.json") != options:
            raise ValueError("Different training configuration")
    else:
        folder.mkdir()
        save(folder / "options.json", options)
    path = folder / f"step-{args.steps}.pt"
    if not (folder / "recipe.json").exists():
        weights = _fit(net.build(record), groups, options, args, folder, resume)
        dump(
            path,
            {
                "format": record["format"],
                "names": names,
                "category_ids": ids,
                "step": record["step"] + args.steps,
                "state": weights,
                "parent_sha256": options["sha256"],
                "trial_id": args.trial_id,
            },
        )
        save(folder / "recipe.json", dict(sha256=sha(path), **kit.RECIPES))
    if (
        sha(path) != read(folder / "recipe.json")["sha256"]
        or net.load_record(path).get("trial_id") != args.trial_id
    ):
        raise ValueError("Invalid trained model")
    return path, selection


def _screen(model, data, ids, checkpoint, path, smoke):
    """The evaluator sees only development images and their annotations."""
    from pycocotools.coco import COCO

    labels = data / "annotations" / "instances_train2017.json"
    info = read(labels)
    subset = set(ids)
    coco = COCO()
    coco.dataset = {
        "images": [im for im in info["images"] if im["id"] in subset],
        "annotations": [r for r in info["annotations"] if r["image_id"] in subset],
        "categories": info["categories"],
    }
    del info
    coco.createIndex()
    if set(coco.imgs) != subset:
        raise ValueError("Incomplete screening cohort")
    predictions = []
    with path.open("x") as stream:
        for i, key in enumerate(ids, 1):
            item = coco.imgs[key]
            with Image.open(data / "train2017" / item["file_name"]) as im:
                image = im.convert("RGB")
            if image.size != (item["width"], item["height"]):
                raise ValueError("Unexpected COCO image size")
            rows = []
            for det in model.adapter.predict_frame(image, 0.0)[:100]:
                x, y, r, b = det.xyxy
                rows.append(
                    {
                        "image_id": key,
                        "category_id": model.categories[det.head_index].category_id,
                        "bbox": [x, y, r - x, b - y],
                        "score": det.score,
                    }
                )
            predictions.extend(rows)
            print(json.dumps({"id": key, "rows": rows}, allow_nan=False), file=stream)
            if i % 100 == 0:
                print("train2017-holdout", i, flush=True)
    categories = []
    metrics = field32_coco.score(coco, predictions, None, breakdown=categories)
    if not smoke and (
        len(categories) != 80 or any(c["ap"] is None for c in categories)
    ):
        raise ValueError("Missing classes in development split")
    return {
        "checkpoint_sha256": sha(checkpoint),
        "labels_sha256": sha(labels),
        "frames": len(ids),
        "category": "COCO-80",
        "maxDets": 100,
        "device": model.adapter.device,
        "recipe": model.adapter.recipe,
        "by_category": categories,
        "metrics": metrics,
        "predictions_sha256": sha(path),
        "split": "smoke" if smoke else "train2017-holdout",
        "selection_sha256": None if smoke else split.SELECTION_SHA256,
    }


def trial(app, work, data, job, device, *, smoke=False):
    stage, variant = job
    start = now()
    post_fit = (work / "fit" / "recipe.json").is_file()
    resumed = (work / "fit" / "resume.pt").is_file() and not post_fit
    checkpoint, selection = fit(app, work, data, job, device, smoke=smoke)
    source = sha(checkpoint)
    record = net.load_record(checkpoint)
    steps = split.schedule(stage, variant, smoke)["steps"]
    if (
        record["step"] != 226000 + steps
        or record["format"] != "vv-field-wide/1"
        or record["parent_sha256"] != sha(work / "parent.pt")
    ):
        raise ValueError("Unexpected training chain")
    peak = (
        torch.cuda.max_memory_allocated() if device == "cuda" and not post_fit else None
    )
    with tempfile.TemporaryDirectory(dir=work) as directory:
        stage_dir = Path(directory)
        model = stage_dir / f"VV-COCO-{variant}.zip"
        boxes = stage_dir / f"VV-COCO-{variant}.bin"
        saved = stage_dir / "portable.pt"
        dump(saved, kit.portable(app, record, source, model))
        loaded = load_model("field", checkpoint=saved, device=device)
        parameters = sum(p.numel() for p in loaded.adapter.net.parameters())
        if smoke:
            timing = sorted((data / "train2017").glob("*.jpg"))[:2]
            selection = [int(p.stem) for p in timing]
        elif stage == "screen":
            timing = [data / "train2017" / f"{k:012d}.jpg" for k in selection[:128]]
        else:
            timing = sorted((data / "val2017").glob("*.jpg"))[:128]
        speed = field32_speed.measure(
            loaded.adapter, timing, 1 if smoke else 4, 2, 0.25
        )
        scoring = stage_dir / "val"
        predictions = scoring / "predictions.jsonl"
        artifacts = [model, saved, predictions]
        binary = None
        with (work.parent / "evaluate.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if stage == "screen" or smoke:
                scoring.mkdir()
                report = _screen(loaded, data, selection, saved, predictions, smoke)
            else:
                del loaded
                field32_coco.run(
                    SimpleNamespace(
                        root=data,
                        checkpoint=saved,
                        device=device,
                        output=scoring,
                        per_category=True,
                    )
                )
                report = read(scoring / "report.json")
                report["split"] = "val2017"
                binary = pack_predictions(predictions, boxes)
                artifacts.append(boxes)
        files = {p.name: sha(p) for p in artifacts}
        for path in artifacts:
            os.replace(path, work / path.name)
        save(work / "speed.json", speed)
        return {
            "attempt_start": start,
            "finish": now(),
            "source_sha256": source,
            "parameters": parameters,
            "trial_id": record["trial_id"],
            "post_fit": post_fit,
            "resumed": resumed,
            "speed_sha256": sha(work / "speed.json"),
            "options_sha256": sha(work / "fit" / "options.json"),
            "peak_allocated_bytes": peak,
            "checkpoint_step": record["step"],
            "files": files,
            "speed": speed["summary"],
            "evaluation": report,
            "transport": binary,
        }
