"""PTL01-F: one arm of the paired continuation.

usage: python -m experiments.ptl01.train ARM STEPS START.pt OUT [--images N] [--amp f16|bf16|none] [--lr 4e-5] [--seed 1]
ARM is `label` or `teacher`. Both arms read the same teacher file, so the I/O path is equal.
Without a teacher file `label` trains on the whole `fit` list. Works on one XPU or CUDA device,
with the B1 network of v0.4.0 and the dense B2 network of E60. The weights decide which.
`extra` trains on unlabeled2017 images with the teacher's boxes as labels and the release loss.
`both` mixes them with the labeled `fit` images, whose own labels stay unchanged.
`feature` keeps the labels and adds a pull toward the encoder maps of D-FINE-L, see feature.py.
--teacher takes several files separated by commas.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from . import distill, feature, lab
from .splits import split

p = argparse.ArgumentParser()
p.add_argument("arm", choices=("label", "teacher", "extra", "both", "feature"))
p.add_argument("steps", type=int)
p.add_argument("start")
p.add_argument("out")
p.add_argument("--teacher", default="")
p.add_argument("--images", type=int, default=0)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--amp", default="f16")
p.add_argument("--lr", type=float, default=4e-5)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--blend", type=float, default=0.5)
p.add_argument("--save-every", type=int, default=250)
p.add_argument("--pull", type=float, default=0.5, help="share of the detection gradient at the maps")
p.add_argument("--keep", type=int, default=0, help="also keep the averaged weights every KEEP steps")
p.add_argument("--cycles", type=int, default=1, help="repeat the learning rate curve")
a = p.parse_args()
if a.keep % a.save_every or a.steps % a.cycles:
    p.error("--keep must be a multiple of --save-every and STEPS a multiple of --cycles")
if not a.teacher and a.arm != "label":
    p.error("This arm needs --teacher")
device = lab.DEVICE

out = lab.DATA / "runs" / "ptl01" / a.out
out.mkdir(parents=True, exist_ok=True)
saved = out / "resume.pt"
if (out / "ema.pt").exists():
    raise SystemExit("This arm is finished")
(out / "args.json").write_text(json.dumps(vars(a)))
rows, extra = None, frozenset()
if a.teacher:
    packs = [np.load(f) for f in a.teacher.split(",")]
    ids = np.concatenate([q["ids"] for q in packs]).tolist()[: a.images or None]
    found = np.concatenate([q["rows"] for q in packs])[: len(ids)]
    rows = dict(zip(ids, found, strict=True))
else:
    ids = list(split("fit")[: a.images or None])
boxes = distill.annotations()
if a.arm in ("extra", "both"):
    cut = distill.cuts(found)
    fresh = {k: distill.pseudo(r, cut) for k, r in rows.items()}
    extra, rows = frozenset(ids), None
    if extra & set(split("fit")) or extra != extra & set(split("extra")):
        raise ValueError("Expected teacher rows of unlabeled images")
    boxes |= fresh
    sure = np.concatenate(list(fresh.values()))[:, 5] == 0
    print(len(ids), "new images,", round(sure.sum() / len(ids), 2), "labels and", round((~sure).sum() / len(ids), 2),
          "ignored per image, cuts", np.percentile(cut, [0, 25, 50, 75, 100]).round(2).tolist(), flush=True)
    if a.arm == "both":
        # Near copies of scored images, found by `overlap`, never enter the long run.
        seen = json.loads((lab.CACHE / "overlap.json").read_text())
        if seen["count"] != len(split("extra")):
            raise ValueError("Run overlap on the whole unlabeled list first")
        copies = {q[0] for q in seen["pairs"]}
        ids = [k for k in ids if k not in copies] + list(split("fit"))
        print("dropped", len(extra & copies), "near copies,", len(ids), "images in one epoch", flush=True)
torch.manual_seed(a.seed)
net = lab.network(lab.state(a.start), device).requires_grad_(True).eval()
trunk = [q for k, q in net.named_parameters() if k.startswith("trunk")]
rest = [q for k, q in net.named_parameters() if not k.startswith("trunk")]
groups = []
for part, scale in ((trunk, 0.35), (rest, 1.0)):
    groups.append(dict(params=[q for q in part if q.ndim > 1], scale=scale, weight_decay=0.01))
    groups.append(dict(params=[q for q in part if q.ndim <= 1], scale=scale, weight_decay=0.0))
layers, teacher, pull = None, None, 0.0
if a.arm == "feature":
    layers, teacher = feature.adapters().to(device), feature.Teacher(device)
    groups.append(dict(params=list(layers.parameters()), scale=1e-3 / a.lr, weight_decay=0.0))
opt = torch.optim.AdamW(groups, lr=a.lr, fused=True)
ema = distill.Average(net)
points = distill.anchors(device)
dtype = {"f16": torch.float16, "bf16": torch.bfloat16}.get(a.amp)
scaler = torch.amp.GradScaler(device, enabled=a.amp == "f16", init_scale=1024.0, growth_interval=2000)
first = 0
if a.arm == "feature" and not saved.exists():
    # The translators learn first on another image order, then the weight is fixed once.
    solo, sums = torch.optim.AdamW(layers.parameters(), lr=1e-3, weight_decay=0.0), [0.0, 0.0]
    for step, parts in enumerate(distill.stream(ids, boxes, rows, a.batch, 340, a.seed + 100)):
        px, mask, pos, _ = [v.to(device, non_blocking=True) for v in parts]
        pixels = px.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last)
        with torch.no_grad(), torch.autocast(device, dtype or torch.float16, enabled=dtype is not None):
            maps = net.features(pixels)
        maps = [m.float().requires_grad_() for m in maps]
        value = feature.cost(maps, layers, teacher(pixels))
        if step < 300:
            for g in solo.param_groups:
                g["lr"] = 1e-3 * min(1, (step + 1) / 30) * (1 - 0.9 * step / 300)
            solo.zero_grad(set_to_none=True)
            value.backward()
            solo.step()
        else:
            y = [head(m) for head, m in zip(net.heads, maps, strict=True)]
            sums[0] += feature.share(distill.loss(y, mask, pos, None, points)[0], maps)
            sums[1] += feature.share(value, maps)
        if step % 50 == 0 or step == 339:
            print("translators", step, round(float(value), 4), flush=True)
    pull = a.pull * sums[0] / sums[1]
    print("gradient norms", [round(v / 40, 4) for v in sums], "weight", round(pull, 3), flush=True)
    del solo, maps, value, y
if saved.exists():
    row = torch.load(saved, map_location="cpu", weights_only=True)
    if row["args"] != json.dumps(vars(a)):
        raise ValueError("Different settings in resume.pt")
    net.load_state_dict(row["net"])
    ema.net.load_state_dict(row["ema"])
    opt.load_state_dict(row["opt"])
    scaler.load_state_dict(row["scaler"])
    ema.step = first = row["step"]
    if layers is not None:
        layers.load_state_dict(row["layers"])
        pull = row["pull"]
    print("resumed at", first, flush=True)
log, total, t = (out / "log.jsonl").open("a"), torch.zeros(4), time.time()
every = min(100, a.save_every)
for step, parts in enumerate(distill.stream(ids, boxes, rows, a.batch, a.steps, a.seed, first=first, extra=extra), first):
    lr = distill.pace(step, a.steps, a.lr, a.cycles)
    for g in opt.param_groups:
        g["lr"] = lr * g["scale"]
    px, mask, pos, teach = [v.to(device, non_blocking=True) for v in parts]
    pixels = px.permute(0, 3, 1, 2).float().contiguous(memory_format=torch.channels_last)
    with torch.autocast(device, dtype or torch.float16, enabled=dtype is not None):
        maps = net.features(pixels)
        y = [head(m) for head, m in zip(net.heads, maps, strict=True)]
    value, (c, r) = distill.loss(y, mask, pos, teach if a.arm == "teacher" else None, points, blend=a.blend)
    far = 0.0
    if layers is not None:
        apart = feature.cost(maps, layers, teacher(pixels))
        value, far = value + pull * apart, float(apart.detach())
    if not math.isfinite(c + r + far):
        raise ValueError(f"Nonfinite loss at step {step}")
    opt.zero_grad(set_to_none=True)
    scaler.scale(value).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
    scaler.step(opt)
    scaler.update()
    ema.update(net)
    total += torch.tensor([c, r, float(norm), far])
    if (step + 1) % every == 0:
        m = (total / every).tolist()
        row = dict(step=step + 1, cls=round(m[0], 4), reg=round(m[1], 4), norm=round(m[2], 2), far=round(m[3], 4), lr=lr,
                   scale=scaler.get_scale(), rate=round(a.batch * (step + 1 - first) / (time.time() - t), 2))
        log.write(json.dumps(row) + "\n")
        log.flush()
        if (step + 1) % (5 * every) == 0 or step + 1 == every:
            print(a.arm, row, flush=True)
        total.zero_()
    if (step + 1) % a.save_every == 0 and step + 1 < a.steps:
        part = out / "resume.tmp"
        torch.save(dict(args=json.dumps(vars(a)), step=step + 1, net=net.state_dict(), ema=ema.net.state_dict(),
                        opt=opt.state_dict(), scaler=scaler.state_dict(), pull=pull,
                        layers=None if layers is None else layers.state_dict()), part)
        part.replace(saved)
        if a.keep and (step + 1) % a.keep == 0:
            torch.save({k: v.detach().cpu() for k, v in ema.net.state_dict().items()}, out / f"ema-{step + 1}.pt")
torch.save({k: v.detach().cpu() for k, v in ema.net.state_dict().items()}, out / "ema.pt")
torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out / "last.pt")
print("done", a.arm, round(time.time() - t), "s", flush=True)
