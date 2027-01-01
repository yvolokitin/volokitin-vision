"""Paired training of the set decoder in joint.py. Works on XPU, CUDA and CPU.

usage: python -m experiments.ptl01.joint_train ARM STEPS START.pt OUT [--batch 8] [--lr 2e-4] [--seed 1] [--cycles 1]
       torchrun --nproc_per_node 4 -m experiments.ptl01.joint_train ...
       python -m experiments.ptl01.joint_train score NAME WEIGHTS.pt SPLIT
       python -m experiments.ptl01.joint_train pair SPLIT FIRST SECOND     names from `score`, or NAME-dense

ARM  joint   the decoder losses also reach the neck and the backbone
     frozen  the same decoder on the same images, the dense detector never changes
START.pt is a state of the dense FieldNet. OUT is a folder under runs. `--batch` is per process.
With several cycles the averaged weights are also kept at the end of each one.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

from . import distill, joint, lab
from .splits import split


def pick_device(rank):
    for kind in ("cuda", "xpu"):
        if getattr(torch, kind).is_available():
            return torch.device(kind, rank)
    return torch.device("cpu")


def predict(net, px, y):
    """Outputs for canvases of `distill.stream`. Row zero of the annotation matrix holds the place of the picture."""
    return net(px.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last), y[:, 0, 1:5])


def train(a):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cpu") if a.device == "cpu" else pick_device(int(os.environ.get("LOCAL_RANK", 0)))
    if world > 1:
        dist.init_process_group({"cuda": "nccl", "xpu": "xccl"}.get(device.type, "gloo"))
    out = lab.DATA / "runs" / a.out
    out.mkdir(parents=True, exist_ok=True)
    saved = out / "resume.pt"
    if (out / "ema.pt").exists():
        raise SystemExit("This arm is finished")
    ids, boxes = split("fit")[: a.images or None], distill.annotations()
    torch.manual_seed(a.seed)
    base = lab.network(torch.load(a.start, weights_only=True), device)
    net = joint.Joint(base, detach=a.arm == "frozen").to(device).eval()
    trunk = [p for k, p in net.base.named_parameters() if k.startswith("trunk")]
    rest = [p for k, p in net.base.named_parameters() if not k.startswith("trunk")]
    groups = [dict(params=net.new(), scale=1.0)]
    if a.arm == "joint":
        for p in trunk + rest:
            p.requires_grad_(True)
        groups += [dict(params=rest, scale=a.old), dict(params=trunk, scale=a.old * 0.35)]
    groups = [dict(params=[p for p in g["params"] if (p.ndim > 1) == wide], scale=g["scale"], weight_decay=0.01 * wide)
              for g in groups for wide in (True, False)]
    opt = torch.optim.AdamW(groups, lr=a.lr, fused=device.type != "cpu")
    ema, points = distill.Average(net), distill.anchors(device)
    amp = {"f16": torch.float16, "bf16": torch.bfloat16}.get(a.amp)
    scaler = torch.amp.GradScaler(device.type, enabled=a.amp == "f16", init_scale=1024.0)
    live, first = [p for g in groups for p in g["params"]], 0
    # The decoder and the dense detector are clipped apart, so that neither drowns the other.
    clipped = [net.new()] + ([trunk + rest] if a.arm == "joint" else [])
    if saved.exists():
        row = torch.load(saved, map_location="cpu", weights_only=True)
        if row["args"] != json.dumps(vars(a)):
            raise ValueError("Different settings in resume.pt")
        net.load_state_dict(row["net"])
        ema.net.load_state_dict(row["ema"])
        opt.load_state_dict(row["opt"])
        scaler.load_state_dict(row["scaler"])
        ema.step = first = row["step"]
    log = (out / "log.jsonl").open("a") if rank == 0 else None
    total, t = np.zeros(2 + 2 * joint.DEPTH), time.time()
    feed = distill.stream(ids, boxes, None, a.batch, a.steps, a.seed, first=first, whole=True, rank=rank, world=world)
    for step, parts in enumerate(feed, first):
        for g in opt.param_groups:
            g["lr"] = distill.pace(step, a.steps, a.lr, a.cycles) * g["scale"]
        px, mask, pos, _, y = [v.to(device, non_blocking=True) for v in parts]
        side = px.shape[1]
        with torch.autocast(device.type, amp or torch.bfloat16, enabled=amp is not None):
            dense, found = predict(net, px, y)
        value, pairs = joint.loss(found[1:], y, side)
        c = r = 0.0
        if a.arm == "joint":
            old, (c, r) = distill.loss(dense, mask, pos, None, points)
            value = value + old
        numbers = np.array([c, r, *sum(pairs, ())])
        if not np.isfinite(numbers).all():
            raise ValueError(f"Nonfinite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(value).backward()
        if world > 1:
            # Before unscaling, so that an overflow in one process makes every process skip the step.
            for p in live:
                p.grad = torch.zeros_like(p) if p.grad is None else p.grad
            grads = torch.cat([p.grad.flatten() for p in live])
            dist.all_reduce(grads)
            for p, g in zip(live, (grads / world).split([p.numel() for p in live]), strict=True):
                p.grad.copy_(g.view_as(p))
        scaler.unscale_(opt)
        norms = [float(torch.nn.utils.clip_grad_norm_(part, 10.0)) for part in clipped]
        if a.amp == "f16" or all(map(math.isfinite, norms)):
            scaler.step(opt)
        scaler.update()
        ema.update(net)
        total += numbers
        if rank == 0 and (step + 1) % a.log == 0:
            m = (total / a.log).round(4).tolist()
            row = dict(step=step + 1, dense=m[:2], cls=m[2::2], box=m[3::2], norm=[round(v, 2) for v in norms], lr=opt.param_groups[0]["lr"],
                       rate=round(a.batch * world * (step + 1 - first) / (time.time() - t), 2))
            log.write(json.dumps(row) + "\n")
            log.flush()
            total[:] = 0
            if (step + 1) % (5 * a.log) == 0 or step + 1 == a.log:
                print(a.arm, row, flush=True)
        if rank == 0 and (step + 1) % a.save_every == 0 and step + 1 < a.steps:
            part = out / "resume.tmp"
            torch.save(dict(args=json.dumps(vars(a)), step=step + 1, net=net.state_dict(), ema=ema.net.state_dict(),
                            opt=opt.state_dict(), scaler=scaler.state_dict()), part)
            part.replace(saved)
        if rank == 0 and (step + 1) % (a.steps // a.cycles) == 0 and step + 1 < a.steps:
            torch.save({k: v.detach().cpu() for k, v in ema.net.state_dict().items()}, out / f"ema-{step + 1}.pt")
    if rank == 0:
        torch.save({k: v.detach().cpu() for k, v in ema.net.state_dict().items()}, out / "ema.pt")
        print("done", a.arm, round(time.time() - t), "s", flush=True)
    if world > 1:
        dist.destroy_process_group()


@torch.inference_mode()
def proposals(net, name, batch=8, count=None):
    """Final rows of the decoder for a cached input list, shape [N, 100, 6]."""
    images, sizes, ids = lab.inputs(name)
    device = next(net.parameters()).device
    out = np.empty((count or len(ids), 100, 6), np.float32)
    for i in range(0, len(out), batch):
        rows = slice(i, min(i + batch, len(out)))
        size = torch.tensor(sizes[rows, :2], dtype=torch.float32, device=device)
        got = joint.decode(net(lab.pixels(images, rows, device), size)[1], images.shape[1])
        got[:, :, :4] = torch.minimum(got[:, :, :4].clamp_min(0), size.repeat(1, 2)[:, None])
        out[rows] = got.cpu().numpy()
    return out


def score(name, weights, part):
    """AP of the decoder and of the dense heads of the same weights, both without a new threshold."""
    state = torch.load(lab.DATA / weights, map_location="cpu", weights_only=True)
    dense = {k.removeprefix("base."): v for k, v in state.items() if k.startswith("base.")}
    net = joint.Joint(lab.network(dense)).to(lab.DEVICE).eval()
    net.load_state_dict(state)
    np.save(lab.CACHE / f"{name}-{part}-f32.npy", proposals(net, part))
    np.save(lab.CACHE / f"{name}-dense-{part}-f32.npy", lab.proposals(net.base, part))
    for case in (name, f"{name}-dense"):
        lab.record("joint", split=part, case=case, metrics=evaluator(case, part)[0])


def evaluator(case, part):
    """Decoder rows are final. Rows of the dense heads need suppression and the coordinate vote."""
    from . import setrank

    post = lab.vote if case.endswith("-dense") else setrank.final
    return lab.evaluate(lab.detections(np.load(lab.CACHE / f"{case}-{part}-f32.npy"), part, post=post), part)


def pair(part, first, second, draws=300):
    """Paired image bootstrap of two scored cases."""
    from . import stats

    (a, x), (b, y) = evaluator(first, part), evaluator(second, part)
    lab.record("joint pair", split=part, first=first, second=second, ap=[round(m["AP"], 3) for m in (a, b)],
               small=[round(m["AP_S"], 3) for m in (a, b)], ap75=[round(m["AP75"], 3) for m in (a, b)],
               **{k: round(v, 3) for k, v in stats.paired(x, y, draws=int(draws)).items()})


if __name__ == "__main__":
    if sys.argv[1:2] in (["score"], ["pair"]):
        {"score": score, "pair": pair}[sys.argv[1]](*sys.argv[2:])
    else:
        p = argparse.ArgumentParser()
        p.add_argument("arm", choices=("joint", "frozen"))
        p.add_argument("steps", type=int)
        p.add_argument("start")
        p.add_argument("out")
        p.add_argument("--images", type=int, default=0)
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--lr", type=float, default=2e-4)
        p.add_argument("--old", type=float, default=0.5, help="learning rate share of the dense detector")
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--amp", default="f16")
        p.add_argument("--device", default="auto")
        p.add_argument("--log", type=int, default=100)
        p.add_argument("--save-every", type=int, default=250)
        p.add_argument("--cycles", type=int, default=1, help="repeat the learning rate curve")
        a = p.parse_args()
        if a.steps % a.cycles:
            p.error("STEPS must be a multiple of --cycles")
        train(a)
