"""Matched Wide-Rank continuations with optional frozen DINOv2-S/14 supervision.

Only train2017 enters this module. The final EMA detector in each arm is a
regular VV Field model. Neither the projection nor the teacher is exported.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.fieldnext_split import TRAIN_SHA256
from tools.night09 import read, save, sha
from tools.pack_cocolab import MANIFEST
from volokitin_vision.detectors.field import multi, net

from . import field32_all, field32_person
from .fit_field32 import average_weights, dump

PARENT = "777991c5ec4273ffa0a0a4fb9cfc7be3d33ec94added161d08820c273b3fcf2a"
DINO = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
CONFIG = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"


def load_teacher(folder, device):
    if (
        not folder
        or sha(folder / "model.safetensors") != DINO
        or sha(folder / "config.json") != CONFIG
    ):
        raise ValueError(
            "Expected the pinned local DINOv2-S/14 weights and configuration"
        )
    from transformers import Dinov2Model

    teacher = Dinov2Model.from_pretrained(
        folder, local_files_only=True, use_safetensors=True, trust_remote_code=False
    )
    return teacher.eval().requires_grad_(False).to(device)


@torch.no_grad()
def teacher_map(teacher, model, pixels):
    """Align the center of patch (i,j) to student cell (i,j) in input coordinates."""
    h, w = pixels.shape[-2:]
    if h % 16 or w % 16:
        raise ValueError("Input must align to the stride-16 grid")
    rows, cols = h // 16, w // 16
    normalized = (pixels.float() - model.mean) / model.std
    x = F.interpolate(
        normalized, size=(14 * rows, 14 * cols), mode="bilinear", align_corners=False
    )
    tokens = teacher(pixel_values=x).last_hidden_state
    if tuple(tokens.shape) != (len(x), rows * cols + 1, 384):
        raise ValueError("Expected CLS and one 384-D token per patch")
    return tokens[:, 1:].transpose(1, 2).reshape(len(x), 384, rows, cols)


def encode(boxes, ignored, side, classes, valid):
    dense = multi.targets(
        boxes,
        ignored,
        side,
        classes,
        valid,
        steps=multi.Wide.steps,
        bands=multi.Wide.bands,
        compact=True,
    )
    # Weight a cell by its actual area of unpadded pixels. Discard cells whose
    # centers are outside the photograph or masked by crowd/fragment regions.
    n = side // 16
    start = (side // 4) ** 2 + (side // 8) ** 2
    valid_grid = dense[7, start : start + n * n].reshape(n, n)
    lo = np.arange(n, dtype=np.float32) * 16

    def extent(left, right):
        return np.maximum(0, np.minimum(lo + 16, right) - np.maximum(lo, left))

    real = (
        valid_grid
        * np.outer(extent(valid[1], valid[3]), extent(valid[0], valid[2]))
        / 256
    )
    foreground = np.zeros_like(real)
    for _, x, y, r, b in boxes:
        # Keep small annotations represented even below a quarter of a patch.
        area = np.outer(extent(y, b), extent(x, r))
        foreground[(area >= 64) | (area >= 0.25 * (r - x) * (b - y))] = 1
    return dense, np.stack((real, foreground))


def balanced(values, valid, foreground):
    """Average foreground/background separately per image. Empty strata have zero mass."""
    weights = torch.stack((valid * foreground, valid * (1 - foreground)), 1)
    totals = weights.sum((2, 3))
    parts = (values[:, None] * weights).sum((2, 3)) / totals.clamp(min=1e-6)
    return (parts.sum(1) / (totals > 0).float().sum(1).clamp(min=1)).mean()


def alignment(projected, reference, masks):
    """Match patch appearance and the change in similarity across local edges."""
    if (
        projected.ndim != 4
        or projected.shape != reference.shape
        or masks.shape != (len(projected), 2, *projected.shape[-2:])
    ):
        raise ValueError("Expected equal NCHW features and two masks per image")
    valid, fg = masks.unbind(1)
    src = F.normalize(projected.float(), dim=1, eps=1e-6)
    dst = F.normalize(reference.detach().float(), dim=1, eps=1e-6)
    appearance = balanced(1 - (src * dst).sum(1), valid, fg)
    local = []
    for axis in (-1, -2):

        def neighbors(x, axis=axis):
            return x.narrow(axis, 0, x.size(axis) - 1), x.narrow(
                axis, 1, x.size(axis) - 1
            )

        def similarity(x, neighbors=neighbors):
            a, b = neighbors(x)
            return (a * b).sum(1)

        delta = F.smooth_l1_loss(
            similarity(src), similarity(dst), beta=0.15, reduction="none"
        )
        local.append(
            balanced(
                delta, torch.minimum(*neighbors(valid)), torch.maximum(*neighbors(fg))
            )
        )
    return appearance + 0.125 * (local[0] + local[1])


def batches(frames, args, start):
    """Shuffle without replacement and seed each augmentation by global step."""

    def order():
        epoch, at = divmod(start * args.batch, len(frames))
        while True:
            items = list(frames)
            random.Random(args.seed * 10_000_000 + epoch).shuffle(items)
            yield from items[at:]
            epoch += 1
            at = 0

    def make(i, subset):
        rng = random.Random(args.seed * 1_000_000_000 + i)
        items = []
        for j, frame in enumerate(subset):
            policy = "whole" if (j + i) % 2 else "visible"
            rgb, (y, mask) = field32_all.augment(
                frame, args.side, rng, encode, policy=policy
            )
            items.append((rgb, y, mask))
        return tuple(np.stack(col) for col in zip(*items))

    stream = order()
    pending = deque()
    with ThreadPoolExecutor(args.workers) as pool:
        for i in range(start, args.steps):
            pending.append(
                pool.submit(make, i, [next(stream) for _ in range(args.batch)])
            )
            if len(pending) > args.workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def schedule(step, steps, lr, strength):
    """Cosine decay and gradual entry of teacher gradients after projection warmup."""
    if not 1 <= step <= steps:
        raise ValueError("Invalid training step")
    phase = (step - 1) / steps
    rate = (
        lr
        * min(1.0, 0.1 + step / min(100, steps * 0.1))
        * (0.1 + 0.45 * (1 + math.cos(math.pi * phase)))
    )
    weight = strength * min(1.0, step / min(200, steps * 0.2))
    return rate, weight


def update(model, teacher, projection, opt, batch, weight):
    device = next(model.parameters()).device
    pixels, target, masks = [torch.from_numpy(a).to(device) for a in batch]
    pixels = pixels.permute(0, 3, 1, 2)
    opt.zero_grad(set_to_none=True)
    ref = teacher_map(teacher, model, pixels) if teacher is not None else None
    levels = model.features(pixels)
    outputs = [head(x) for head, x in zip(model.heads, levels, strict=True)]
    detection = multi.loss(outputs, target, 1.0, compact=True, rank_mix=0.65)
    auxiliary = detection.new_zeros(())
    if ref is not None:
        auxiliary = alignment(projection(levels[2]), ref, masks)
    value = detection + weight * auxiliary
    value.backward()
    nn.utils.clip_grad_norm_(
        model.parameters(), 5.0, error_if_nonfinite=True, foreach=False
    )
    if ref is not None:
        nn.utils.clip_grad_norm_(
            projection.parameters(), 1.0, error_if_nonfinite=True, foreach=False
        )
    opt.step()
    losses = torch.stack((value, detection, auxiliary)).detach().cpu().tolist()
    if not all(math.isfinite(x) for x in losses):
        raise ValueError("Non-finite training loss")
    return losses


def fit(args, record, frames, plan, arm):
    folder = args.output / arm
    folder.mkdir(exist_ok=args.resume)
    report = folder / "report.json"
    dest = folder / "model.pt"
    log = folder / "loss.jsonl"
    snapshot = folder / "resume.pt"
    local = dict(plan, arm=arm)
    if report.is_file():
        saved = read(report)
        if saved["plan"] != local or sha(dest) != saved["sha256"]:
            raise ValueError("Completed arm changed")
        return saved
    torch.manual_seed(args.seed)
    model = net.build(record).to(args.device, memory_format=torch.channels_last).train()
    model.stem.requires_grad_(False).eval()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    levels = [[], []]
    for k, p in model.named_parameters():
        if p.requires_grad:
            levels[int(not k.startswith(("mid.", "deep.")))].append(p)
    projection = teacher = None
    if arm == "teacher":
        projection = nn.Conv2d(96, 384, 1).to(args.device)
        levels.append(list(projection.parameters()))
        teacher = load_teacher(args.teacher, args.device)
    opt = torch.optim.AdamW(
        [{"params": p} for p in levels], lr=args.lr, weight_decay=0.01, foreach=False
    )
    start, elapsed, chain = 0, 0.0, bytes(32)
    if args.resume and snapshot.is_file():
        previous = torch.load(snapshot, map_location="cpu", weights_only=True)
        if previous["plan"] != local or not 1 <= previous["step"] <= args.steps:
            raise ValueError("Mismatched distillation snapshot")
        model.load_state_dict(previous["state"])
        ema.load_state_dict(previous["ema"])
        if projection is not None:
            projection.load_state_dict(previous["projection"])
        opt.load_state_dict(previous["optimizer"])
        start = previous["step"]
        chain = bytes.fromhex(previous["samples"])
        del previous
    if args.resume:
        elapsed = field32_person._resume_log(log, start)
    begin = time.monotonic()
    with log.open("a") as out:
        for step, batch in enumerate(batches(frames, args, start), start + 1):
            # Include every transformed pixel, assignment and distillation mask.
            digest = hashlib.sha256(chain)
            for x in batch:
                digest.update(x)
            chain = digest.digest()
            lr, weight = schedule(
                step,
                args.steps,
                args.lr,
                args.strength if projection is not None else 0.0,
            )
            for group, factor in zip(opt.param_groups, (0.18, 1.0, 15.0)):
                group["lr"] = lr * factor
            total, detect, kd = update(model, teacher, projection, opt, batch, weight)
            if step % 4 == 0 or step == args.steps:
                average_weights(ema, model, 0.96 * (1 - math.exp(-step / 160)))
            saving = step % args.save == 0 or step == args.steps
            if step == start + 1 or step % 25 == 0 or saving:
                row = {
                    "step": step,
                    "lr": lr,
                    "loss": total,
                    "detection": detect,
                    "alignment": kd,
                    "weight": weight,
                    "samples": chain.hex(),
                    "seconds": elapsed + time.monotonic() - begin,
                }
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(
                    arm,
                    step,
                    args.steps,
                    round(total, 4),
                    round(row["seconds"], 2),
                    flush=True,
                )
            if saving:
                os.fsync(out.fileno())
                dump(
                    snapshot,
                    {
                        "plan": local,
                        "step": step,
                        "samples": chain.hex(),
                        "optimizer": opt.state_dict(),
                        "state": model.state_dict(),
                        "ema": ema.state_dict(),
                        "projection": projection.state_dict()
                        if projection is not None
                        else None,
                    },
                )
    export = {
        k: record[k] for k in ("format", "names", "category_ids", "recipe", "person")
    }
    export.update(
        state=ema.cpu().state_dict(),
        step=record["step"] + args.steps,
        parent_sha256=PARENT,
    )
    dump(dest, export)
    restored = net.build(net.load_record(dest))
    report_data = {
        "plan": local,
        "sha256": sha(dest),
        "samples_sha256": chain.hex(),
        "seconds": elapsed + time.monotonic() - begin,
        "log_sha256": sha(log),
        "parameters": sum(p.numel() for p in restored.parameters()),
        "training_projection": sum(p.numel() for p in projection.parameters())
        if projection is not None
        else 0,
    }
    save(report, report_data)
    return report_data


def run(args):
    if (
        args.steps < 1
        or args.workers < 1
        or args.batch < 1
        or args.save < 1
        or not 128 <= args.side <= 640
        or args.side % 32
        or not 0 < args.lr <= 0.01
        or not 0 < args.strength <= 1
        or args.seed < 0
        or (args.smoke and args.steps > 20)
    ):
        raise ValueError("Invalid distillation schedule")
    if args.mode != "base" and args.teacher is None:
        raise ValueError("--teacher is required for distillation")
    if (
        sha(args.checkpoint) != PARENT
        or sha(args.root / "annotations/instances_train2017.json") != TRAIN_SHA256
    ):
        raise ValueError(
            "Expected the pinned Wide-Rank export and train2017 annotations"
        )
    record = net.load_record(args.checkpoint)
    data = SimpleNamespace(
        root=args.root,
        coco=args.train,
        subset=None,
        cache=None,
        smoke=args.smoke,
        steps=args.steps,
    )
    groups, names, ids = field32_all.read(data, field32_person.DEMO_IDS)
    frames = groups["coco80"]
    if tuple(record["names"]) != names or list(record["category_ids"]) != ids:
        raise ValueError("Different COCO vocabulary")
    fingerprint = field32_person.fingerprint(groups, data)
    if not args.smoke and (len(frames) != 118253 or fingerprint != MANIFEST):
        raise ValueError(
            "Expected the complete verified train2017 split without the 34 demo sources"
        )
    print("verified train2017", len(frames), fingerprint, flush=True)
    plan = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("output", "resume", "workers", "teacher")
    }
    plan.update(
        source_sha256=sha(Path(__file__)),
        parent_sha256=PARENT,
        training_manifest=fingerprint,
        training_count=len(frames),
        teacher_sha256=DINO if args.mode != "base" else None,
        teacher_config=CONFIG if args.mode != "base" else None,
        torch=str(torch.__version__),
    )
    args.output.mkdir(parents=True, exist_ok=args.resume)
    path = args.output / "plan.json"
    if args.resume:
        if read(path) != plan:
            raise ValueError("Different experiment plan")
    else:
        save(path, plan)
    reports = {}
    for arm in ("base", "teacher") if args.mode == "pair" else (args.mode,):
        reports[arm] = fit(args, record, frames, plan, arm)
    if len({item["samples_sha256"] for item in reports.values()}) != 1:
        raise ValueError("Different training samples across arms")
    save(args.output / "summary.json", reports)
    print("complete", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "train", "output", "checkpoint", "teacher"):
        parser.add_argument("--" + key, type=Path, required=key != "teacher")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--mode", choices=("base", "teacher", "pair"), default="pair")
    for key, value in {
        "steps": 2000,
        "side": 384,
        "batch": 4,
        "seed": 5119,
        "workers": 2,
        "save": 500,
    }.items():
        parser.add_argument("--" + key, type=int, default=value)
    parser.add_argument("--lr", type=float, default=0.000075)
    parser.add_argument("--strength", type=float, default=0.3)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Local train2017 subset, at most 20 updates per arm",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
