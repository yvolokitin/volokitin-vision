"""Reproducible Field training. Split by numeric sequence on training images only."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.detectors.field.net import FORMAT, Field, digest, labels
from volokitin_vision.detectors.field.sample import sample

from . import data17, vismetric17


def heldout(frame):
    ident = frame.name.split("_")[0]
    return (
        int(hashlib.sha256(("field-32/" + ident).encode()).hexdigest()[:8], 16) % 25
        == 0
    )


def batches(frames, side, batch, cache, seed, steps, start, workers, encoder=labels):
    def make(index):
        rng = random.Random(seed * 1000000000 + index)
        samples = [
            sample(rng.choice(frames), side, rng, cache, encoder=encoder)
            for _ in range(batch)
        ]
        return [torch.from_numpy(np.stack(arr)) for arr in zip(*samples)]

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        ahead = workers + 2
        q = {i: pool.submit(make, i) for i in range(start, min(steps, start + ahead))}
        for i in range(start, steps):
            yield q.pop(i).result()
            if i + ahead < steps:
                q[i + ahead] = pool.submit(make, i + ahead)


def dump(path, record):
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    os.replace(tmp, path)


def identity(frames, cache):
    total = hashlib.sha256()
    for frame in frames:
        content = digest(frame.path)
        cached = digest(cache / (frame.name + ".npy")) if cache else None
        total.update(
            json.dumps(
                [frame.name, frame.rows, content, cached], separators=(",", ":")
            ).encode()
        )
    return total.hexdigest()


@torch.no_grad()
def average_weights(ema, net, momentum):
    params = dict(net.named_parameters())
    for key, p in ema.named_parameters():
        if params[key].requires_grad:
            p.lerp_(params[key], 1 - momentum)
    buffers = dict(net.named_buffers())
    for key, p in ema.named_buffers():
        p.copy_(buffers[key])


def train(args):
    import copy

    from volokitin_vision.detectors.field import multi as field32_multi
    from volokitin_vision.detectors.field.net import build, load_record, objective

    if (
        min(args.steps, args.batch, args.side, args.warmup, args.save, args.workers) < 1
        or args.side % 32
        or args.side < 64
        or not math.isfinite(args.lr)
        or args.lr <= 0
    ):
        raise ValueError("Expected positive schedule and image size multiple of 32")
    torch.manual_seed(args.seed)
    path = args.output
    path.mkdir(parents=True, exist_ok=True)
    opt = {
        k: str(v) if isinstance(v, Path) else v
        for k, v in vars(args).items()
        if k not in ("resume", "workers") and v is not None
    }
    frames = data17.read_split(args.root, "train")
    fitting = [f for f in frames if not heldout(f)]
    split_sha = hashlib.sha256("\n".join(f.name for f in fitting).encode()).hexdigest()
    opt.update(
        training_frames=len(fitting),
        split_sha=split_sha,
        content_sha=identity(fitting, args.cache),
    )
    names = vismetric17.CLASSES
    constructor = field32_multi.Multi if args.multi else Field
    encoder = field32_multi.targets if args.multi else labels
    previous = 0
    if args.initial is not None:
        record = load_record(args.initial)
        net = build(record)
        if not isinstance(net, constructor) or net.names != tuple(names):
            raise ValueError(
                "Initial checkpoint uses a different architecture or vocabulary"
            )
        opt["initial_sha256"] = digest(args.initial)
        previous = record["step"]
    else:
        net = constructor(names, args.backbone)
    net = net.to(args.device, memory_format=torch.channels_last)
    net.stem.requires_grad_(False)
    net.train()
    net.stem.eval()
    ema = copy.deepcopy(net).eval().requires_grad_(False) if args.ema else None
    groups = [
        {
            "params": [
                p
                for k, p in net.named_parameters()
                if p.requires_grad and k.startswith(("mid.", "deep."))
            ]
        },
        {
            "params": [
                p
                for k, p in net.named_parameters()
                if p.requires_grad and not k.startswith(("mid.", "deep."))
            ]
        },
    ]
    optim = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01, foreach=False)
    start = 0
    if args.resume:
        record = torch.load(path / "resume.pt", map_location="cpu", weights_only=True)
        if record["options"] != opt:
            raise ValueError("Changed training options")
        net.load_state_dict(record["state"])
        optim.load_state_dict(record["opt"])
        if ema is not None:
            ema.load_state_dict(record["ema"])
        start = record["step"]
    else:
        with (path / "options.json").open("x") as out:
            json.dump(opt, out, indent=2)
    print(
        json.dumps(
            dict(
                **opt,
                params=sum(p.numel() for p in net.parameters()),
                heldout=len(frames) - len(fitting),
            )
        ),
        flush=True,
    )
    t0 = time.monotonic()
    with (path / "loss.jsonl").open("a") as log:
        source = batches(
            fitting,
            args.side,
            args.batch,
            args.cache,
            args.seed,
            args.steps,
            start,
            args.workers,
            encoder,
        )
        for i, (rgb, tgt) in enumerate(source, start):
            scale = min(1.0, 0.04 + (i + 1) / args.warmup) * (
                0.08 + 0.92 * (1 + math.cos(math.pi * i / args.steps)) / 2
            )
            for g, m in zip(optim.param_groups, (0.16, 1.0)):
                g["lr"] = args.lr * scale * m
            optim.zero_grad(set_to_none=True)
            out = net(rgb.to(args.device).permute(0, 3, 1, 2))
            y = tgt.to(args.device)
            loss = (
                field32_multi.loss(out, y, min(1.0, (i + previous) / 2000))
                if args.multi
                else objective(out, y)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, foreach=False)
            optim.step()
            step = i + 1
            if ema is not None and (step % 8 == 0 or step == args.steps):
                average_weights(ema, net, 0.975 * (1 - math.exp(-step / 500)))
            if (step - start) <= 3 or step % 25 == 0 or step == args.steps:
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError("Nonfinite loss")
                elapsed = time.monotonic() - t0
                row = json.dumps(
                    {
                        "step": step,
                        "loss": round(value, 5),
                        "seconds": round(elapsed, 2),
                        "ips": round((step - start) * args.batch / elapsed, 2),
                        "lr": optim.param_groups[1]["lr"],
                    }
                )
                print(row, file=log, flush=True)
                print(row, flush=True)
            if step % args.save == 0 or step == args.steps or step in (100, 500):
                # Unaligned diagnostic saves use the online state. Never
                # label a lagged EMA snapshot with an unseen step number.
                aligned = step % 8 == 0 or step == args.steps
                snapshot = ema if ema is not None and aligned else net
                ck = {
                    "format": field32_multi.FORMAT if args.multi else FORMAT,
                    "names": names,
                    "state": snapshot.state_dict(),
                    "step": step + previous,
                }
                dump(path / f"step-{step}.pt", ck)
                dump(
                    path / "resume.pt",
                    {
                        "state": net.state_dict(),
                        "step": step,
                        "ema": ema.state_dict() if ema else None,
                        "opt": optim.state_dict(),
                        "options": opt,
                    },
                )
    print("done", digest(path / f"step-{args.steps}.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    init = p.add_mutually_exclusive_group(required=True)
    init.add_argument(
        "--initial",
        type=Path,
        help="Start a new training schedule from a VV Field detector",
    )
    init.add_argument(
        "--backbone", type=Path, help="ImageNet trunk for the first training schedule"
    )
    for name in ("root", "output", "cache"):
        p.add_argument("--" + name, type=Path, required=name != "cache")
    for name, val in {
        "steps": 14000,
        "side": 384,
        "batch": 10,
        "seed": 42,
        "workers": 3,
        "warmup": 500,
        "save": 1000,
    }.items():
        p.add_argument("--" + name, type=int, default=val)
    p.add_argument("--device", default="mps")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--multi", action="store_true")
    p.add_argument("--ema", action="store_true")
    train(p.parse_args())
