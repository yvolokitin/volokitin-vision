"""One independent VV Pyramid training trial and its predeclared evaluation."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO

import numpy as np
import torch

from benchmarks import search32_data as data
from benchmarks import search32_net as net
from benchmarks import vision17
from tools.night09 import now, save, sha


def _batches(frames, hashes, spec, seed, start, steps):
    """Bounded CPU prefetch. The order and RNG never depend on thread scheduling."""
    items = iter(data.draws(frames, seed, start, steps))
    with ThreadPoolExecutor(max_workers=2) as pool:
        queue = deque()
        while True:
            while len(queue) < 4:
                group = next(items, None)
                if group is None:
                    break
                queue.append(pool.submit(data.prepare, group, hashes, spec))
            if not queue:
                return
            yield queue.popleft().result()


def _atomic(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(raw)
    os.replace(out.name, path)


def _resume(path, identity):
    # The caller only resumes a private local working directory, never a return ZIP.
    if path.is_symlink():
        raise ValueError("Unexpected resume link")
    if not path.exists():
        return None
    raw = path.read_bytes()
    if hashlib.sha256(raw[32:]).digest() != raw[:32]:
        raise ValueError("Corrupt training checkpoint")
    checkpoint = torch.load(BytesIO(raw[32:]), weights_only=True, map_location="cpu")
    if (
        checkpoint["identity"] != identity
        or not 1 <= checkpoint["step"] <= identity["job"]["steps"]
        or checkpoint["history"][-1]["step"] != checkpoint["step"]
    ):
        raise ValueError("Wrong training checkpoint")
    return checkpoint


def _persist(path, identity, model, ema, optimizer, step, history):
    buf = BytesIO()
    torch.save(
        {
            "identity": identity,
            "weights": model.state_dict(),
            "average": ema.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "history": history,
        },
        buf,
    )
    raw = buf.getvalue()
    _atomic(path, hashlib.sha256(raw).digest() + raw)


def lr(step, steps):
    warm = min(512, max(1, steps // 10))
    if step <= warm:
        return 0.0015 * step / warm
    return 0.0015 * (
        0.035 + 0.965 * (0.5 + 0.5 * math.cos(math.pi * (step - warm) / (steps - warm)))
    )


@torch.no_grad()
def _average(model, ema, step):
    blend = max(0.01, 8 / (step + 8))
    # Update the frozen copy every eight steps. Keep its BN counters in sync.
    actual, smooth = [], []
    for src, dst in zip(
        model.state_dict().values(), ema.state_dict().values(), strict=True
    ):
        if src.is_floating_point():
            actual.append(src)
            smooth.append(dst)
        else:
            dst.copy_(src)
    torch._foreach_lerp_(smooth, actual, float(blend))


def train(work, identity, frames, hashes, device, *, interval=512, probe_pause=False):
    job = identity["job"]
    spec, seed, steps = job["config"], job["seed"], job["steps"]
    torch.random.default_generator.manual_seed(seed)
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.manual_seed(seed)
    model = net.Pyramid(spec).to(device)
    if cuda:
        model.to(memory_format=torch.channels_last)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0015, weight_decay=0.0005, fused=cuda
    )
    start, history = 0, []
    resume = work / "training.pt"
    previous = _resume(resume, identity)
    if previous:
        model.load_state_dict(previous["weights"], strict=True)
        ema.load_state_dict(previous["average"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        start, history = previous["step"], previous["history"]
        print("Resuming", start, "of", steps, flush=True)
        del previous
    batches = _batches(frames, hashes, spec, seed, start, steps)
    total = torch.zeros((), device=device)
    since = start
    clock = time.monotonic()
    save(
        work / "progress.json",
        {"phase": "train", "step": start, "steps": steps, "updated": now()},
    )
    for step, (pixels, labels) in enumerate(batches, start + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr(step, steps)
        rgb = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device)
        target = torch.from_numpy(labels).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
            output = model(rgb)
        loss = net.objective(output, target, spec)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        optimizer.step()
        if step % 8 == 0 or step == steps:
            _average(model, ema, step)
        total += loss.detach()
        if step % 64 == 0 or step == steps:
            if cuda:
                torch.cuda.synchronize(device)
            rate = (step - start) / max(time.monotonic() - clock, 1.0e-6)
            save(
                work / "progress.json",
                {
                    "phase": "train",
                    "step": step,
                    "steps": steps,
                    "updated": now(),
                    "steps_per_second": rate,
                },
            )
        if step % interval == 0 or step == steps:
            value = total.item() / (step - since)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Nonfinite objective at step {step}")
            history.append({"step": step, "loss": value, "lr": lr(step, steps)})
            total.zero_()
            since = step
            print(f"Step {step}/{steps}  loss {value:.5g}", flush=True)
            _persist(resume, identity, model, ema, optimizer, step, history)
            if probe_pause:
                # The preflight resumes the second update from the exact optimizer state on disk.
                return
    if not history or history[-1]["step"] != steps:
        raise ValueError("Incomplete fit")
    path = work / "model.pt"
    net.write_state(
        path,
        {
            "format": "vv-pyramid/1",
            "weights": ema.state_dict(),
            "spec": spec,
            "classes": list(net.CLASSES),
            "training": identity,
        },
    )
    restored = net.load(path)
    blob = net.portable(restored)
    weight_hash = hashlib.sha256(blob).hexdigest()
    if net.portable(net.restore(blob, spec, weight_hash)) != blob:
        raise ValueError("Weight round-trip failed")
    if job["stage"] == 3:
        _atomic(work / "model.bin", blob)
    return {
        "train_frames": len(frames),
        "parameters": sum(p.numel() for p in restored.parameters()),
        "weights_sha256": weight_hash,
        "checkpoint_sha256": sha(path),
        "history": history,
    }


def evaluate(model, frames, hashes):
    raw = bytearray()
    for i, frame in enumerate(frames):
        pixels = vision17.pixels(frame, hashes)
        detections = net.predict(model, pixels)
        raw.extend(data.pack_boxes(detections, pixels.shape[1], pixels.shape[0]))
        if (i + 1) % 64 == 0:
            print("VisDrone", i + 1, "/", len(frames), flush=True)
    raw = bytes(raw)
    return raw, data.score_wire(frames, raw)


def native(model, cohorts):
    from benchmarks import detail09, evidence31

    predictions = {}
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    timing = {}
    for domain, ds in cohorts.items():
        # Measure a decoded RGB frame through final NMS and device-to-host copies.
        # The independent worker may be sharing host resources with other GPUs.
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        net.predict(model, detail09._pixels(ds.valid[0]), people=True)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        predictions[domain] = {}
        for frame in ds.valid:
            rgb = detail09._pixels(frame)
            if cuda:
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            detections = net.predict(model, rgb, people=True)
            if cuda:
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - started) * 1000)
            predictions[domain][frame.image_id] = detections
        timing[domain] = {
            "warmup": 1,
            "ms": times,
            "image_ids": [f.image_id for f in ds.valid],
            "p50_ms": float(np.quantile(times, 0.5)),
            "p95_ms": float(np.quantile(times, 0.95)),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)
            if cuda
            else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)
            if cuda
            else None,
        }
        print(domain, len(predictions[domain]), "frames", flush=True)
    blob = evidence31.pack(cohorts, predictions)
    metrics = evidence31.summarize(cohorts, blob)
    return blob, metrics, timing


def trial(root, work, kit, identity, indices, device):
    job = identity["job"]
    stage = job["stage"]
    frames, hashes = data.read_index(root, "train", indices["train"])
    fit, final, panels = data.partitions(frames, hashes)
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    report = train(work, identity, final if stage == 3 else fit, hashes, device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
        report.update(
            last_fit_seconds=time.perf_counter() - started,
            peak_fit_bytes=torch.cuda.max_memory_allocated(device),
        )

    def progress(phase):
        state = {
            "phase": phase,
            "step": job["steps"],
            "steps": job["steps"],
            "updated": now(),
        }
        save(work / "progress.json", state)

    progress("visdrone")
    if stage == 3:
        panel, hashes = data.read_index(root, "val", indices["val"])
    else:
        panel = panels[stage]
    model = net.load(work / "model.pt", device)
    raw, metrics = evaluate(model, panel, hashes)
    _atomic(work / "vis.bin", raw)
    report.update(
        vis_frames=len(panel), metrics=metrics, vis_sha256=sha(work / "vis.bin")
    )
    if stage == 3:
        from benchmarks import evidence31

        progress("native")
        datasets = evidence31.cohorts(kit / "data")
        blob, scores, timing = native(model, datasets)
        _atomic(work / "native.bin", blob)
        report.update(
            native=scores, native_timing=timing, native_sha256=sha(work / "native.bin")
        )
    return report


def probe(work, device, spec):
    """No downloaded or synthetic checkpoints. Test the actual train/eval path on CPU or CUDA."""
    frames, hashes = [], {}
    for i in range(2):
        rgb = np.random.default_rng(i).integers(0, 256, (360, 384, 3), dtype=np.uint8)
        path = work / f"probe-{i}.png"
        with data.Image.fromarray(rgb) as image:
            image.save(path)
        frame = data.data17.Frame(
            str(i),
            path,
            ((70, 60, 15, 24, 1, 1, 0, 0),),
            ((1, (70, 60, 85, 84)),),
            (),
            (),
        )
        frames.append(frame)
        hashes[frame.name] = sha(path)
    job = {"config": spec, "stage": 0, "seed": 42, "steps": 2}
    train(work, {"job": job}, frames, hashes, device, interval=1, probe_pause=True)
    if _resume(work / "training.pt", {"job": job})["step"] != 1:
        raise ValueError("Incomplete resume probe")
    report = train(work, {"job": job}, frames, hashes, device, interval=1)
    model = net.load(work / "model.pt", device)
    blob, _ = evaluate(model, frames, hashes)
    if len(blob) <= 4:
        raise ValueError("No outputs in evaluation probe")
    return {"loss": report["history"][-1]["loss"], "parameters": report["parameters"]}
