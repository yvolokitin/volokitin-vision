"""PTL02-X4: does a late head learn better on images its detector has never seen?

python -m experiments.ptl01.setrank cache WEIGHTS PART START COUNT     candidates of a frozen detector
python -m experiments.ptl01.setrank fit ARM SEED [COUNT] [EPOCHS]      ARM is U, S or H, see ARMS
python -m experiments.ptl01.setrank score [U1 S1 ...]                  proposals for holdout and VOC
python -m experiments.ptl01.setrank judge                              the comparisons fixed in the plan

A candidate is a box that survived class-wise suppression and voting. The head reads the
features of its cell, simple facts about it and all other candidates of the image, and adds
a correction to the score logit. Boxes never change and the correction starts at zero.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from volokitin_vision.detectors.field.v04.learn import decode, flat
from volokitin_vision.detectors.field.v04.model import S
from volokitin_vision.detectors.field.v05.decode import _refine

from . import distill, lab
from .splits import DATA, image_path, split

KEEP, WIDE, FACTS, COUNT = 200, 192, 8, 24000
STORE = DATA / "cache" / "setrank"
WEIGHT = DATA / "runs" / "ptl02" / "x4-setrank"
CELLS = [0, *np.cumsum([(640 // s) ** 2 for s in S]).tolist()]
ARMS = {"U": ("extra", "teacher"), "S": ("fit", "teacher"), "H": ("fit", "human")}
GRID = np.arange(0.5, 0.96, 0.05)


def pairs(a, b):
    """IoU of two numpy box lists in corner form."""
    low, high = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    both = (high - low).clip(0).prod(-1)
    area = [(v[:, 2:4] - v[:, :2]).clip(0).prod(-1) for v in (a, b)]
    return both / np.maximum(area[0][:, None] + area[1][None] - both, 1e-9)


def survivors(rows, cells, feats, size):
    """Voted boxes of the first KEEP winners with their cell features and facts."""
    good = rows[:, 5] > 0
    rows, cells, feats = rows[good], cells[good], feats[good]
    raw = torch.from_numpy(rows)
    keep = batched_nms(raw[:, :4], raw[:, 5], raw[:, 4], 0.55)[:KEEP].numpy()
    if not len(keep):
        return None
    voted = _refine(rows, keep)
    iou = pairs(rows[keep], rows) * (rows[keep, 4, None] == rows[None, :, 4])
    near = iou >= 0.55
    mass = near * rows[None, :, 5]
    wh = np.maximum(voted[:, 2:4] - voted[:, :2], 1)
    spread = np.sqrt((mass[..., None] * (rows[None, :, :4] - voted[:, None, :4]) ** 2).sum(1) / mass.sum(1)[:, None])
    p = rows[keep, 5].astype(np.float64)
    facts = np.column_stack([
        np.log(wh / 64), (voted[:, :2] + voted[:, 2:4]) / 2 / np.array(size) - 0.5,
        np.log(near.sum(1)), np.log(mass.sum(1)), (spread / np.tile(wh, 2)).mean(1) * 10, wh.min(1) / 640,
    ])
    level = np.searchsorted(CELLS, cells[keep], side="right") - 1
    return voted[:, :4], rows[keep, 4], np.log(p) - np.log1p(-p), level, facts, feats[keep]


def cache(weights, part, start, count):
    ids = split(part)[start : start + count]
    root = STORE / f"{part}-{start}-{count}"
    root.mkdir(parents=True, exist_ok=True)
    n = len(ids)
    kinds = dict(box=(np.float32, 4), cls=(np.uint8, 0), logit=(np.float32, 0), level=(np.uint8, 0),
                 facts=(np.float32, FACTS), feat=(np.float16, WIDE))
    out = {k: np.lib.format.open_memmap(root / f"{k}.npy", "w+", t, (n, KEEP, w) if w else (n, KEEP))
           for k, (t, w) in kinds.items()}
    number, sizes = np.zeros(n, np.int32), np.zeros((n, 4), np.int32)
    net = lab.network(torch.load(DATA / weights, weights_only=True))
    ready = lab.inputs(part) if part in ("holdout", "voc") else None

    def load(i):
        if ready:
            return ready[0][start + i], ready[1][start + i]
        with Image.open(image_path(part, ids[i])) as im:
            rgb = im.convert("RGB")
        canvas, size = lab.letterbox(rgb)
        return canvas, [*size, *rgb.size]

    def store(i, rows, cells, feats, size):
        found = survivors(rows, cells, feats, size)
        if found is not None:
            number[i] = len(found[0])
            for k, v in zip(kinds, found, strict=True):
                out[k][i, : len(v)] = v

    t, jobs = time.time(), []
    with ThreadPoolExecutor(6) as pool, torch.inference_mode():
        batches = [pool.map(load, range(a, min(a + 8, n))) for a in range(0, min(n, 64), 8)]
        for a in range(0, n, 8):
            canvas, size = zip(*batches.pop(0), strict=True)
            if a + 64 < n:
                batches.append(pool.map(load, range(a + 64, min(a + 72, n))))
            sizes[a : a + len(size)] = size
            wh = [[int(v) for v in s[:2]] for s in size]
            x = torch.from_numpy(np.stack(canvas)).to("xpu").permute(0, 3, 1, 2).float()
            with torch.autocast("xpu", torch.float16):
                z = [head.attend(m) for head, m in zip(net.heads, net.features(x.contiguous(memory_format=torch.channels_last)), strict=True)]
                y = [(head.semantic(m), head.box(m)) for head, m in zip(net.heads, z, strict=True)]
            y = [(p.float(), q.float()) for p, q in y]
            tops = decode(y, wh)
            raw = flat(y)[0]
            grid = torch.cat([torch.stack([torch.arange((640 // s) ** 2, device="xpu") % (640 // s),
                                           torch.arange((640 // s) ** 2, device="xpu") // (640 // s)], 1).float().add(0.5) * s for s in S])
            valid = (grid[None] < grid.new_tensor(wh)[:, None]).all(-1)
            index = raw.masked_fill(~valid[:, :, None], -100.0).flatten(1).topk(tops.shape[1]).indices
            if not torch.equal(index % raw.shape[2], tops[:, :, 4].long()):
                raise ValueError("Cells and decoded rows disagree")
            cell = index // raw.shape[2]
            wide = torch.cat([F.pad(m.float().flatten(2).transpose(1, 2), (0, WIDE - m.shape[1])) for m in z], 1)
            feat = wide.gather(1, cell[..., None].expand(-1, -1, WIDE)).half().cpu().numpy()
            tops, cell = tops.cpu().numpy(), cell.cpu().numpy()
            jobs += [pool.submit(store, a + j, tops[j], cell[j], feat[j], wh[j]) for j in range(len(wh))]
            while sum(not j.done() for j in jobs[-64:]) > 32:
                time.sleep(0.002)
            if a % 8000 == 0 and a:
                print(part, a, round(a / (time.time() - t), 1), "img/s", flush=True)
        for j in jobs:
            j.result()
    for v in out.values():
        v.flush()
    np.savez(root / "meta.npz", ids=np.array(ids), number=number, sizes=sizes)
    print("cached", part, n, "images,", round(number.mean(), 1), "candidates each,", round(time.time() - t), "s", flush=True)


def goal(box, cls, truth, crowd=True):
    """Share of COCO thresholds a candidate passes, one object each. -1 leaves it out.

    A COCO crowd hides every candidate mostly inside it. An uncertain teacher box is a
    single object, so with `crowd` off it hides only candidates that overlap it by IoU.
    """
    out = np.zeros(len(box), np.float32)
    if not len(truth):
        return out
    iou = pairs(box, truth[:, 1:5]) * (cls[:, None] == truth[None, :, 0])
    sure = truth[:, 5] == 0
    free = sure.copy()
    for i in range(len(box)):
        v = np.where(free, iou[i], 0)
        j = v.argmax()
        if v[j] >= 0.5:
            out[i], free[j] = (GRID <= v[j] + 1e-9).mean(), False
    if (~sure).any():
        low, high = np.maximum(box[:, None, :2], truth[None, ~sure, 1:3]), np.minimum(box[:, None, 2:], truth[None, ~sure, 3:5])
        inside = (high - low).clip(0).prod(-1) / np.maximum((box[:, 2:] - box[:, :2]).prod(1), 1e-9)[:, None]
        inside = inside if crowd else iou[:, ~sure]
        hidden = ((inside > 0.5) & (cls[:, None] == truth[None, ~sure, 0])).any(1)
        out[hidden & (out == 0)] = -1
    return out


class SetHead(nn.Module):
    def __init__(self, classes=80, c=128, heads=4, depth=2):
        super().__init__()
        self.heads = heads
        self.read = nn.ModuleList(nn.Linear(WIDE, c) for _ in S)
        self.name = nn.Embedding(classes, c)
        self.facts = nn.Sequential(nn.Linear(FACTS + 1, c), nn.SiLU(), nn.Linear(c, c))
        self.start = nn.LayerNorm(c)
        self.bias = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, heads * depth))
        self.blocks = nn.ModuleList(
            nn.ModuleDict(dict(a=nn.LayerNorm(c), qkv=nn.Linear(c, 3 * c), mix=nn.Linear(c, c), b=nn.LayerNorm(c),
                               ff=nn.Sequential(nn.Linear(c, 2 * c), nn.SiLU(), nn.Dropout(0.1), nn.Linear(2 * c, c))))
            for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 1))
        nn.init.zeros_(self.out[1].weight)
        nn.init.zeros_(self.out[1].bias)

    def forward(self, box, cls, logit, level, facts, feat, live):
        b, n = cls.shape
        read = torch.stack([m(feat) for m in self.read], 2)
        x = read.gather(2, level[:, :, None, None].expand(-1, -1, 1, read.shape[-1])).squeeze(2)
        x = self.start(x + self.name(cls) + self.facts(torch.cat([facts, logit[..., None]], -1)))
        low, high = torch.maximum(box[:, :, None, :2], box[:, None, :, :2]), torch.minimum(box[:, :, None, 2:], box[:, None, :, 2:])
        both = (high - low).clamp_min(0).prod(-1)
        area = (box[..., 2:] - box[..., :2]).clamp_min(0).prod(-1)
        iou = both / (area[:, :, None] + area[:, None] - both).clamp_min(1e-6)
        same = (cls[:, :, None] == cls[:, None]).float()
        lead = (logit[:, None] - logit[:, :, None]).clamp(-4, 4) / 4
        bias = self.bias(torch.stack([iou, iou * same, same, lead], -1)).permute(0, 3, 1, 2)
        bias = bias.masked_fill(~live[:, None, None], -1e4).chunk(len(self.blocks), 1)
        for m, extra in zip(self.blocks, bias, strict=True):
            q, k, v = m["qkv"](m["a"](x)).reshape(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4).unbind()
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=extra)
            x = x + m["mix"](y.transpose(1, 2).reshape(b, n, -1))
            x = x + m["ff"](m["b"](x))
        return logit + self.out(x).squeeze(-1)


def opened(root):
    meta = np.load(root / "meta.npz")
    return {k: np.load(root / f"{k}.npy", mmap_mode="r") for k in ("box", "cls", "logit", "level", "facts", "feat")}, meta


def feed(data, meta, rows):
    order = np.sort(rows)
    out = [torch.from_numpy(np.ascontiguousarray(data[k][order])).to("xpu") for k in data]
    live = torch.arange(KEEP)[None] < torch.from_numpy(meta["number"][order])[:, None]
    box, cls, logit, level, facts, feat = out
    return order, (box, cls.long(), logit, level.long(), facts, feat.float(), live.to("xpu"))


def targets(arm, data, meta):
    """Goals of every candidate. The class cuts always come from the unlabeled images."""
    part, kind = ARMS[arm]
    ids, sizes = meta["ids"].tolist(), meta["sizes"]
    if kind == "human":
        rows = distill.annotations()
    else:
        fresh = [np.load(DATA / "cache" / f"teacher-large-extra-{s}-12000.npz") for s in range(0, 48000, 12000)]
        cut = distill.cuts(np.concatenate([q["rows"] for q in fresh]))
        packs = fresh if part == "extra" else [np.load(DATA / "cache" / "teacher-large-fit-0-48000.npz")]
        rows = {k: distill.pseudo(r, cut) for q in packs for k, r in zip(q["ids"].tolist(), q["rows"], strict=True)}
    out = np.full((len(ids), KEEP), -1, np.float32)
    for i, k in enumerate(ids):
        n, (w, h, ow, oh) = meta["number"][i], sizes[i]
        truth = np.array(rows[k], np.float64).reshape(-1, 6)
        truth[:, 1:5] *= [w / ow, h / oh, w / ow, h / oh]
        out[i, :n] = goal(np.array(data["box"][i, :n], np.float64), data["cls"][i, :n], truth, kind == "human")
    return out


def fit(arm, seed, count=COUNT, epochs=10, batch=64):
    part, _ = ARMS[arm]
    data, meta = opened(STORE / f"{part}-0-{count}")
    path = STORE / f"goal-{arm}-{count}.npy"
    if not path.exists():
        np.save(path, targets(arm, data, meta))
    goals = np.load(path)
    use = np.arange(len(goals))
    if part == "extra":
        copies = {q[0] for q in json.loads((lab.CACHE / "overlap.json").read_text())["pairs"]}
        use = use[[k not in copies for k in meta["ids"].tolist()]]
    print(arm, len(use), "images,", round(float((goals[use] > 0).sum() / len(use)), 2), "matched,",
          round(float((goals[use] == -1).sum() / len(use)), 1), "left out per image", flush=True)
    data = {k: np.array(v) for k, v in data.items()}
    torch.manual_seed(seed)
    net = SetHead().to("xpu").train()
    decay = [p for p in net.parameters() if p.ndim > 1]
    rest = [p for p in net.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=0.01), dict(params=rest, weight_decay=0.0)], lr=1e-3)
    steps = epochs * (len(use) // batch)
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * (0.5 + 0.5 * np.cos(np.pi * s / steps)) + 1e-3)
    rng, t, step, total = np.random.default_rng(seed), time.time(), 0, 0.0
    for epoch in range(epochs):
        order = rng.permutation(use)
        for a in range(0, len(order) - batch + 1, batch):
            rows, x = feed(data, meta, order[a : a + batch])
            q = torch.from_numpy(goals[rows]).to("xpu")
            on = (q >= 0) & x[-1]
            cost = F.binary_cross_entropy_with_logits(net(*x), q.clamp_min(0), reduction="none")
            value = (cost * on).sum() / q.clamp_min(0).sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            step += 1
            if step % 50 == 0:
                total += float(value.detach())
        print(arm, seed, "epoch", epoch + 1, "loss", round(total / max(1, len(order) // batch // 50), 4), round(time.time() - t), "s", flush=True)
        total = 0.0
    WEIGHT.mkdir(parents=True, exist_ok=True)
    name = f"{arm}{seed}" if count == COUNT else f"{arm}{seed}-{count}"
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, WEIGHT / f"{name}.pt")


@torch.inference_mode()
def score(items):
    """Write [n, 100, 6] rows per part. `raw` repeats the detector without a head."""
    for part in ("holdout", "voc"):
        data, meta = opened(STORE / f"{part}-0-{len(split(part))}")
        for name in ("raw", *items):
            net = None
            if name != "raw":
                net = SetHead().to("xpu").eval()
                net.load_state_dict(torch.load(WEIGHT / f"{name}.pt", weights_only=True))
            out = np.zeros((len(meta["ids"]), 100, 6), np.float32)
            for a in range(0, len(out), 32):
                rows, x = feed(data, meta, np.arange(a, min(a + 32, len(out))))
                z = (net(*x) if net else x[2]).masked_fill(~x[-1], -float("inf"))
                top = z.topk(100)
                box = x[0].gather(1, top.indices[..., None].expand(-1, -1, 4))
                out[rows] = torch.cat([box, x[1].gather(1, top.indices)[..., None].float(), top.values.sigmoid()[..., None]], -1).cpu().numpy()
            np.save(lab.CACHE / f"X4{name}-{part}-f32.npy", out)
            print(part, name, "saved", flush=True)


def final(rows, iou=None, cap=100):
    """The rows are final already: no suppression, only empty slots are removed."""
    return rows[rows[:, 5] > 0].astype(np.float64)


def judge(seeds=("1", "2")):
    """Paired comparisons of the plan, averaged over seeds, on holdout and on VOC without copies."""
    from . import stats

    near = {q[0] for q in json.loads((lab.CACHE / "overlap-voc.json").read_text())["pairs"]}
    groups = {"raw": ["raw"]} | {a: [a + s for s in seeds] for a in ARMS}
    for part, draws in (("holdout", 300), ("voc", 1000)):
        ids = sorted(set(split(part)) - near) if part == "voc" else None
        ev = {}
        for name in sum(groups.values(), []):
            tops = np.load(lab.CACHE / f"X4{name}-{part}-f32.npy")
            m, ev[name] = lab.evaluate(lab.detections(tops, part, post=final), part, ids)
            lab.record("X4", split=part, case=name, metrics=m)
        for a, b in (("S", "U"), ("raw", "U"), ("raw", "S"), ("raw", "H"), ("H", "U")):
            r = stats.averaged([ev[k] for k in groups[a]], [ev[k] for k in groups[b]], draws)
            lab.record("X4 pair", split=part, first=a, second=b, **{k: round(v, 3) for k, v in r.items()})


if __name__ == "__main__":
    job, rest = sys.argv[1], sys.argv[2:]
    if job == "cache":
        cache(rest[0], rest[1], int(rest[2]), int(rest[3]))
    elif job == "fit":
        fit(rest[0], *map(int, rest[1:]))
    elif job == "judge":
        judge()
    else:
        score(rest)
