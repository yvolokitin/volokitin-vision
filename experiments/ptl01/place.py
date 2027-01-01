"""Selection of the first 800 pairs inside the graph against the release decoder on the host.

usage: python -m experiments.ptl01.place check DEVICE PRECISION [CONTROL_PRECISION]
       python -m experiments.ptl01.place ap DEVICE
       python -m experiments.ptl01.place time DEVICE PRECISION [GRAPH]

The control is the graph with full maps and `learn.decode`. The variant is `fast.Slim` and `fast.finish`.
Weights, input and device are the same, only the place of the selection differs. Both use 200 fixed holdout
images. `check` compares every pair, then the boxes after NMS. FP32 has to agree within 1e-5 in score and
1e-3 pixels. Pairs may differ only when they tie with the last place. The first other image is saved and ends
the check. `ap` scores the FP16 variant and the FP16 control against FP32 on all 2,500 holdout images,
with a paired bootstrap. `time` needs an idle device: batch one, a warm-up, and the order of the two swaps on every image.
GRAPH is the name of another slim graph in `ir`, for example an INT8 one, which then replaces the variant.
"""
import csv
import hashlib
import sys
import time

import numpy as np
import openvino as ov
import torch
from PIL import Image

from . import fast, lab
from .splits import image_path, order, split

OUT = lab.DATA / "runs" / "ptl03"
SCORE, PIXEL, LIMIT = 1e-5, 1e-3, 800


def chosen(count=200):
    """Rows of the fixed images inside `holdout`."""
    where = {k: i for i, k in enumerate(split("holdout"))}
    return [where[k] for k in order(split("holdout"), "place")[:count]]


def paired(maps):
    maps = [torch.from_numpy(m).float() for m in maps]
    return list(zip(maps[::2], maps[1::2], strict=True))


def on_host(maps, size, limit=LIMIT):
    """Release decoder with the identity and the logit of every pair."""
    pairs, side = paired(maps), maps[0].shape[-1] * fast.S[0]
    rows = fast.decode(pairs, [size], limit)[0].numpy()
    raw = fast.flat(pairs)[0]
    xy = [torch.stack([torch.arange((side // s) ** 2) % (side // s), torch.arange((side // s) ** 2) // (side // s)], 1).add(0.5) * s for s in fast.S]
    valid = (torch.cat(xy) < torch.tensor(size, dtype=torch.float32)).all(-1)
    logit, pair = raw.masked_fill(~valid[None, :, None], -100.0).flatten(1).topk(limit)
    return pair[0].numpy(), logit[0].numpy(), rows


def in_graph(out, size, side=640):
    cell, cls, logit, geo = out
    return cell * 80 + cls, logit, fast.finish(cell, cls, logit, geo, size, side)


def unmatched(a, b, score=SCORE, pixel=PIXEL):
    """Rows of `a` without a partner in `b` of the same class, score and box."""
    free, left = np.ones(len(b), bool), 0
    for r in a:
        ok = free & (b[:, 4] == r[4]) & (np.abs(b[:, 5] - r[5]) <= score) & (np.abs(b[:, :4] - r[:4]).max(1, initial=0) <= pixel)
        if ok.any():
            free[ok.argmax()] = False
        else:
            left += 1
    return left


def difference(want, got):
    """Counts for one image. `outside` are pairs above the last place that only one side has."""
    (pa, la, ra), (pb, lb, rb) = want, got
    last = 1 / (1 + np.exp(-float(la[-1])))
    row = dict(pairs=0, exact_tie=0, near_tie=0, outside=0)
    for pairs, logits, other in ((pa, la, pb), (pb, lb, pa)):
        alone = ~np.isin(pairs, other)
        p = 1 / (1 + np.exp(-logits[alone].astype(np.float64)))
        same = logits[alone] == la[-1]
        near = ~same & (np.abs(p - last) <= SCORE)
        row["pairs"] += int(alone.sum())
        row["exact_tie"] += int(same.sum())
        row["near_tie"] += int(near.sum())
        row["outside"] += int((~same & ~near).sum())
    _, i, j = np.intersect1d(pa, pb, return_indices=True)
    row["score"] = float(np.abs(ra[i, 5] - rb[j, 5]).max(initial=0))
    row["pixel"] = float(np.abs(ra[i, :4] - rb[j, :4]).max(initial=0))
    a, b = lab.suppress(ra), lab.suppress(rb)
    row["boxes"], row["other_boxes"] = len(a), len(b)
    row["after_nms"] = unmatched(a, b) + unmatched(b, a)
    strong = [r[r[:, 5] > 0.25] for r in (a, b)]
    row["strong"], row["strong_changed"] = len(strong[0]), unmatched(*strong, 0.01, 1.0) + unmatched(*strong[::-1], 0.01, 1.0)
    return row, a, b


def engines(device, precision, control=None, hint="LATENCY", graph=None):
    weights = lab.state("v040")
    if graph:
        models = fast.convert(weights), fast.CORE.read_model(lab.DATA / "ir" / f"{graph}.xml")
        return [fast.compiled(m, device, precision, hint) for m in models]
    return [fast.compiled(fast.convert(weights, slim=slim), device, p, hint) for slim, p in ((False, control or precision), (True, precision))]


def feed(images, sizes, i):
    x, size = np.ascontiguousarray(images[i : i + 1]), sizes[i, :2]
    return {0: x}, {0: x, 1: size[None].astype(np.float32)}, size.tolist()


def outputs(request, inputs):
    request.infer(inputs)
    return [np.array(request.get_output_tensor(k).data) for k in range(len(request.model_outputs))]


def check(device, precision, control=None):
    images, sizes, ids = lab.inputs("holdout")
    full, slim = (p.create_infer_request() for p in engines(device, precision, control))
    exact, rows, sums = precision == (control or precision) == "f32", [], [hashlib.sha256(), hashlib.sha256()]
    for i in chosen():
        x, y, size = feed(images, sizes, i)
        maps, out = outputs(full, x), outputs(slim, y)
        row, a, b = difference(on_host(maps, size), in_graph([v[0] for v in out], size))
        rows.append({"image": ids[i], **row})
        for s, v in zip(sums, (a, b), strict=True):
            s.update(np.asarray(v, np.float32).tobytes())
        if exact and (row["outside"] or row["score"] > SCORE or row["pixel"] > PIXEL):
            OUT.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUT / f"first-{device}-{precision}.npz", image=ids[i], size=size, want=a, got=b, **{f"slim{k}": v for k, v in enumerate(out)})
            lab.record("place", state="stopped", device=device, precision=precision, **rows[-1])
            break
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"check-{device}-{precision}-{control or precision}.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)
    total = {k: sum(r[k] for r in rows) for k in ("pairs", "exact_tie", "near_tie", "outside", "boxes", "after_nms", "strong", "strong_changed")}
    lab.record("place", device=device, precision=precision, control=control or precision, images=len(rows), **total,
               score=max(r["score"] for r in rows), pixel=max(r["pixel"] for r in rows), frames_changed=sum(r["after_nms"] > 0 for r in rows),
               sha_control=sums[0].hexdigest(), sha_variant=sums[1].hexdigest())


def precision_ap(device):
    from . import stats

    weights, got = lab.state("v040"), {}
    for name, slim, precision in (("FP32", True, "f32"), ("FP16 control", False, "f16"), ("FP16 variant", True, "f16")):
        program = fast.compiled(fast.convert(weights, slim=slim), device, precision)
        got[name] = lab.evaluate(lab.detections(fast.proposals(program, "holdout"), "holdout"), "holdout")
        lab.record("place ap", device=device, side=name, split="holdout", metrics=got[name][0])
    for a, b in (("FP32", "FP16 variant"), ("FP16 control", "FP16 variant")):
        r = stats.paired(got[a][1], got[b][1], draws=300, workers=4)
        lab.record("place ap pair", device=device, first=a, second=b, **{k: round(v, 3) for k, v in r.items()})


def whole(request, slim, path):
    """From the JPEG file to boxes in the original image."""
    with Image.open(path) as im:
        rgb = im.convert("RGB")
    x, size = lab.letterbox(rgb)
    inputs = {0: x[None], 1: np.array([size], np.float32)} if slim else {0: x[None]}
    out = outputs(request, inputs)
    rows = fast.finish(*(v[0] for v in out), size) if slim else fast.decode(paired(out), [size], LIMIT)[0].numpy()
    kept = lab.suppress(rows)
    return kept[:, :4] * np.array([rgb.width / size[0], rgb.height / size[1]] * 2), kept[:, 4:]


def clock(device, precision, graph=None, warm=30, seconds=15, jobs=4):
    images, sizes, ids = lab.inputs("holdout")
    where, names = chosen(), ("control", "variant")
    requests = [p.create_infer_request() for p in engines(device, precision, graph=graph)]
    feeds = {i: feed(images, sizes, i) for i in where}
    files = {i: image_path("holdout", ids[i]) for i in where}
    for f in files.values():
        f.read_bytes()
    tasks = {"network": lambda k, i: outputs(requests[k], feeds[i][k]), "path": lambda k, i: whole(requests[k], k == 1, files[i])}
    rows = []
    for task, run in tasks.items():
        for n, i in enumerate([*where[:warm], *where]):
            for k in (0, 1) if n % 2 else (1, 0):
                t = time.perf_counter()
                run(k, i)
                if n >= warm:
                    rows.append(dict(task=task, side=names[k], image=ids[i], first=k == (0 if n % 2 else 1), ms=1000 * (time.perf_counter() - t)))
    with (OUT / f"times-{device}-{graph or precision}.csv").open("w", newline="") as stream:
        w = csv.DictWriter(stream, rows[0])
        w.writeheader()
        w.writerows(rows)
    for task in tasks:
        for name in names:
            ms = [r["ms"] for r in rows if r["task"] == task and r["side"] == name]
            lab.record("place time", device=device, precision=precision, graph=graph, task=task, side=name, images=len(ms), mean=round(float(np.mean(ms)), 2),
                       p50=round(float(np.median(ms)), 2), p95=round(float(np.percentile(ms, 95)), 2))
    queues = [ov.AsyncInferQueue(p, jobs) for p in engines(device, precision, hint="THROUGHPUT", graph=graph)]
    for block, k in enumerate((0, 1, 1, 0)):
        queue, done = queues[k], []
        queue.set_callback(lambda request, _: done.append([np.array(request.get_output_tensor(j).data).nbytes for j in range(len(request.model_outputs))]))
        for i in where[:warm]:
            queue.start_async(feeds[i][k])
        queue.wait_all()
        done.clear()
        t, n = time.perf_counter(), 0
        while time.perf_counter() - t < seconds:
            queue.start_async(feeds[where[n % len(where)]][k])
            n += 1
        queue.wait_all()
        lab.record("place rate", device=device, precision=precision, graph=graph, side=names[k], block=block, requests=jobs, images=n,
                   per_s=round(n / (time.perf_counter() - t), 1), bytes_out=sum(done[0]))


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    {"check": check, "ap": precision_ap, "time": clock}[sys.argv[1]](*sys.argv[2:])
