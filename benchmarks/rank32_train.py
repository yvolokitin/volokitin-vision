"""Fit Rank 32 on frozen VisDrone-train proposals, without reading deployment images."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import rank32 as rank
from .rank32_cache import digest, validation


def table(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    rows = manifest["rows"]
    seen = set()
    for r in rows:
        name = r["name"]
        if (
            name in seen
            or r["split"] != ("select" if validation(name) else "fit")
            or Path(name).name != name
            or r["filename"] != name + ".npz"
            or not 0 <= r["count"] <= 500
        ):
            raise ValueError("Invalid split, filename or cardinality in Rank 32 input")
        seen.add(name)
    return rows


def examples(folder, rows):
    for r in rows:
        path = folder / r["filename"]
        if digest(path) != r["digest"]:
            raise ValueError("Changed Rank 32 patches")
        with np.load(path, allow_pickle=False) as data:
            yield r, data


def inputs(folder, rows, *, local=False):
    n = sum(r["count"] for r in rows)
    # Copy each training patch once. Bound memory rather than concatenating chunks.
    x = torch.empty((n, 32, 24, 3 if local else 6), dtype=torch.uint8)
    p = torch.empty((n, 5))
    y = torch.empty((n, 5))
    i = 0
    for r, d in examples(folder, rows):
        j = i + r["count"]
        for target, key in ((x, "patches"), (p, "proposals"), (y, "labels")):
            value = torch.from_numpy(d[key])
            if local and key == "patches" and value.shape == (r["count"], 32, 24, 6):
                value = value[..., :3]
            if value.dtype != target.dtype or value.shape != target[i:j].shape:
                raise ValueError("Rank 32 training patch mismatch")
            target[i:j].copy_(value)
        i = j
    return x, rank.attrs(p), y


def train(
    folder, output, mode="dual", seed=42, steps=12000, batch=128, threads=3, frames=None
):
    if min(batch, threads, steps) < 1:
        raise ValueError("Expected positive batch, thread and update counts")
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 50001)
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    rows = [r for r in table(folder) if r["split"] == "fit"][:frames]
    if not rows or not sum(r["count"] for r in rows):
        raise ValueError("No training data")
    x, features, y = inputs(folder, rows, local=mode == "local")
    net = rank.Refiner(mode).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
    record = {
        "mode": mode,
        "seed": seed,
        "frames": len(rows),
        "examples": len(x),
        "batch": batch,
        "parameters": sum(p.numel() for p in net.parameters()),
        "steps": steps,
        "input_sha256": digest(folder / "manifest.json"),
        "torch": str(torch.__version__),
        "device": "cpu",
        "threads": threads,
        "history": [],
        "checkpoints": [],
    }
    print(
        "start",
        {k: v for k, v in record.items() if k != "history"},
        "loaded",
        round(time.perf_counter() - start, 3),
        flush=True,
    )
    total = torch.zeros(4)
    draws = hashlib.sha256()
    for i in range(steps):
        warmup = min(300, steps // 10)
        ramp = min(1.0, (i + 1) / max(1, warmup))
        progress = max(0, i - warmup) / (steps - warmup)
        lr = 0.002 * ramp * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
        opt.param_groups[0]["lr"] = lr
        idx = torch.randint(len(x), (batch,), generator=gen)
        draws.update(idx.numpy().tobytes())
        crop, target = rank.augment(x[idx], y[idx], gen)
        result = net(crop, features[idx])
        loss = rank.objective(result, target)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            overlap = rank.overlap(target[:, 1:], result[-1])
            pos = target[:, 0] >= 0.25
            total += torch.stack(
                (loss, target[pos, 0].sum(), overlap[pos].sum(), pos.sum().float())
            )
        if (i + 1) % 250 == 0 or i + 1 == steps:
            entry = {
                "step": i + 1,
                "lr": lr,
                "mean_loss": float(total[0] / (i % 250 + 1)),
                "raw_positive_iou": float(total[1] / total[3].clamp(min=1)),
                "refined_positive_iou": float(total[2] / total[3].clamp(min=1)),
                "elapsed": time.perf_counter() - start,
                "draws": draws.hexdigest(),
            }
            print(
                i + 1,
                *(
                    round(entry[k], 4)
                    for k in (
                        "mean_loss",
                        "raw_positive_iou",
                        "refined_positive_iou",
                        "elapsed",
                    )
                ),
                flush=True,
            )
            record["history"].append(entry)
            total.zero_()
        if i + 1 in (steps // 3, 2 * steps // 3, steps):
            path = output / f"step-{i + 1}.npz"
            rank.save(path, net)
            record["checkpoints"].append(
                {"step": i + 1, "filename": path.name, "digest": digest(path)}
            )
            (output / "fit.json").write_text(
                json.dumps(record, indent=2, allow_nan=False)
            )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--mode", choices=rank.MODES, default="dual")
    for key, default in [
        ("seed", 42),
        ("batch", 128),
        ("steps", 12000),
        ("threads", 3),
        ("frames", None),
    ]:
        parser.add_argument("--" + key, type=int, default=default)
    train(**vars(parser.parse_args()))
