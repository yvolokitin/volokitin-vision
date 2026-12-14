"""Continue a warm VV Field R50 with optional parallel convolutions and export a plain Multi."""

from __future__ import annotations

import math
import time
from copy import deepcopy

import torch
from torch import nn

from benchmarks import fieldlab_data as data
from benchmarks.search32 import _persist, _resume
from tools.night09 import now, save
from volokitin_vision.detectors.field import VIS_NAMES, multi
from volokitin_vision.detectors.field.net import build


class Parallel(nn.Module):
    """Add zero-initialized trainable filters before the shared BN, preserving the initial function."""

    def __init__(self, base, mode):
        super().__init__()
        if (
            base.kernel_size != (3, 3)
            or base.padding != (1, 1)
            or base.stride != (1, 1)
            or base.groups != 1
            or base.bias is not None
        ):
            raise ValueError("Expected 3x3 dense convolutions")
        self.base = base
        self.extra = nn.ModuleList()
        shapes = {"center": [(1, 1)], "axial": [(1, 3), (3, 1)]}[mode]
        for h, w in shapes:
            layer = nn.Conv2d(
                base.in_channels,
                base.out_channels,
                (h, w),
                padding=(h // 2, w // 2),
                bias=False,
            )
            nn.init.zeros_(layer.weight)
            self.extra.append(layer)

    def forward(self, x):
        out = self.base(x)
        for layer in self.extra:
            out = out + layer(x)
        return out

    def fold(self):
        weight = self.base.weight.detach().clone()
        for layer in self.extra:
            h, w = layer.kernel_size
            a, b = (3 - h) // 2, (3 - w) // 2
            weight[:, :, a : a + h, b : b + w].add_(layer.weight.detach())
        return weight


def expand(net, mode):
    if mode == "plain":
        return net
    sites = [net.context[1], net.join4[1], net.join8[1], net.join16[1]]
    for head in net.heads:
        sites.extend([head.detect[0], head.geom[0]])
    for site in sites:
        site[0] = Parallel(site[0], mode)
    return net


def folded(net, step):
    state = net.state_dict()
    for path, layer in net.named_modules():
        if isinstance(layer, Parallel):
            for key in layer.state_dict():
                del state[path + "." + key]
            state[path + ".weight"] = layer.fold()
    return {
        "format": multi.FORMAT,
        "step": step,
        "names": VIS_NAMES,
        "state": {k: v.detach().cpu().contiguous() for k, v in state.items()},
    }


def mean_record(records):
    """Average four aligned continuations. All start with the same warm weights."""
    records = iter(records)
    result = next(records)
    build(result)
    count = 1
    for other in records:
        if (result["format"], result["step"], result["names"]) != (
            other["format"],
            other["step"],
            other["names"],
        ):
            raise ValueError("Incompatible checkpoint metadata")
        build(other)
        count += 1
        for key, tensor in result["state"].items():
            v = other["state"][key]
            if tensor.is_floating_point():
                tensor.lerp_(v, 1.0 / count)
            else:
                tensor.copy_(torch.maximum(tensor, v))
    if count != 4:
        raise ValueError("Expected all four continuation seeds")
    return result


def objective(pred, target, improved):
    if not improved:
        return multi.loss(pred, target, 1.0)
    # Retain the soft overlap label with a stronger positive floor. Add DIoU's
    # scale-normalized center distance to the existing GIoU and Smooth L1.
    value = multi.loss(pred, target, 0.825)
    boxes = torch.cat([z.flatten(2) for _, z in pred], dim=2).float()
    truth = target[:, -6:-2]
    half = boxes[:, 2:4].clamp(-5, 5).exp() * 3.0
    expected = truth[:, 2:4].clamp(-5, 5).exp() * 3.0
    p, q = boxes[:, :2], truth[:, :2]
    extent = torch.maximum(p + half, q + expected) - torch.minimum(
        p - half, q - expected
    )
    distance = (p - q).square().sum(1) / extent.square().sum(1).clamp_min(1.0e-6)
    mass = target[:, -2]
    return value + 0.75 * (mass * distance).sum() / mass.sum().clamp_min(1.0)


def rate(step, job):
    warm = min(512, max(1, job["steps"] // 12))
    progress = max(0, step - warm) / max(job["steps"] - warm, 1)
    return (
        job["config"]["lr"]
        * min(1.0, 0.05 + step / warm)
        * (0.04 + 0.96 * (0.5 + 0.5 * math.cos(math.pi * progress)))
    )


@torch.no_grad()
def track(net, ema, step):
    sources, destinations = [], []
    for a, b in zip(net.parameters(), ema.parameters(), strict=True):
        if a.requires_grad:
            sources.append(a)
            destinations.append(b)
    torch._foreach_lerp_(
        destinations, sources, 1.0 - 0.98 * (1.0 - math.exp(-step / 500))
    )
    for a, b in zip(net.buffers(), ema.buffers(), strict=True):
        b.copy_(a)


def fit(
    record, work, identity, frames, hashes, device, *, interval=1024, probe_pause=False
):
    """Every candidate restarts from the declared parent. Save complete AdamW and EMA state."""
    job = identity["job"]
    steps, seed, spec = job["steps"], job["seed"], job["config"]
    cuda = torch.device(device).type == "cuda"
    torch.random.default_generator.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats(device)
    model = build(record)
    if not isinstance(model, multi.Multi) or model.names != VIS_NAMES:
        raise ValueError("Expected ten-class VV Field R50")
    base_count = sum(p.numel() for p in model.parameters())
    model = (
        expand(model, spec["branch"])
        .train()
        .to(device, memory_format=torch.channels_last)
    )
    model.stem.requires_grad_(False).eval()
    ema = deepcopy(model).eval().requires_grad_(False)
    groups = [[], []]
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups[0 if name.startswith(("mid.", "deep.")) else 1].append(parameter)
    optimizer = torch.optim.AdamW(
        [{"params": g} for g in groups], lr=spec["lr"], weight_decay=0.01, fused=cuda
    )
    start, history = 0, []
    path = work / "training.pt"
    previous = _resume(path, identity)
    if previous:
        model.load_state_dict(previous["weights"], strict=True)
        ema.load_state_dict(previous["average"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        start, history = previous["step"], previous["history"]
        if [r["step"] for r in history] != list(range(interval, start + 1, interval)):
            raise ValueError("Unexpected checkpoint boundary")
        del previous
        print("Resuming", start, "of", steps, flush=True)
    save(
        work / "progress.json",
        {"phase": "fit", "step": start, "steps": steps, "updated": now()},
    )
    total = torch.zeros((), device=device)
    since, clock = start, time.monotonic()
    stream = data.batches(frames, hashes, job, start, workers=2 if cuda else 1)
    for step, (pixels, labels) in enumerate(stream, start + 1):
        for group, scale in zip(
            optimizer.param_groups, (spec["trunk"], 1.0), strict=True
        ):
            group["lr"] = rate(step, job) * scale
        rgb = torch.from_numpy(pixels).to(device).permute(0, 3, 1, 2)
        y = torch.from_numpy(labels).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=cuda):
            output = model(rgb)
        loss = objective(output, y, spec["diou"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % 8 == 0 or step == steps:
            track(model, ema, step)
        total += loss.detach()
        if step % 64 == 0 or step % interval == 0 or step == steps:
            value = float(total.item() / (step - since))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Bad objective at step {step}")
            speed = (step - start) / max(time.monotonic() - clock, 1.0e-6)
            save(
                work / "progress.json",
                {
                    "phase": "fit",
                    "step": step,
                    "steps": steps,
                    "loss": value,
                    "steps_per_second": speed,
                    "updated": now(),
                },
            )
        if step % interval == 0 or step == steps:
            event = {"step": step, "loss": value, "lr": rate(step, job)}
            print(
                now(),
                "step",
                step,
                "/",
                steps,
                "loss",
                value,
                "steps/s",
                speed,
                flush=True,
            )
            history.append(event)
            total.zero_()
            since = step
            _persist(path, identity, model, ema, optimizer, step, history)
            if probe_pause:
                return None
    if not history or history[-1]["step"] != steps:
        raise ValueError("Incomplete continuation")
    result = folded(ema, record["step"] + steps)
    build(result)
    report = {
        "history": history,
        "parameters": base_count,
        "training_parameters": sum(p.numel() for p in model.parameters()),
        "resume_step": start,
        "last_fit_seconds": time.monotonic() - clock,
        "train_frames": len(frames),
        "peak_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
    }
    return result, report
