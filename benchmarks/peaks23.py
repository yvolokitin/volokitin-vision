"""Paired VisDrone decoder check on frozen Pilot 17 detail checkpoints.

All three decoders consume the same tensors. The reference must exactly
reproduce the saved Pilot 17 lists before new scores can be published.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gzip
from itertools import islice
import json
import math
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from volokitin_vision.detectors import Detection, spatial, spatial_net as net
from volokitin_vision.tiling import iou, nms
from . import data17, vision17, vismetric17

MODES = ("peak", "geometry", "none")
SEEDS = (42, 17, 91)
VAL_HASH = {64: "f2c58992f9faab4554d776e650d9bae77a549b437eca83ba9b79c5713dc71f3a",
            548: "98fb2ec414b43ca42233c15785cbf0ea0d0b5ef0703cf57db275a5542cf25a70"}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def separated(boxes, a, b):
    """Both boxes must be small, separated and have low overlap before clipping."""
    x, y, w, h = boxes.unbind(1)
    dx, dy = x[a]-x[b], y[a]-y[b]
    area = w*h
    wa = torch.minimum(w[a], w[b])
    ha = torch.minimum(h[a], h[b])
    overlap_w = torch.minimum(wa, .5*(w[a]+w[b])-dx.abs()).clamp(min=0)
    overlap_h = torch.minimum(ha, .5*(h[a]+h[b])-dy.abs()).clamp(min=0)
    intersection = overlap_w*overlap_h
    return ((area[a] < 1024) & (area[b] < 1024) & (dx.square()+dy.square() >= 4)
            & (intersection <= .10*(area[a]+area[b]-intersection)))


def keep(scores, boxes):
    """Every stronger neighbor must satisfy the geometric exception."""
    accepted = torch.ones_like(scores, dtype=torch.bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = (..., slice(None, -dy or None), slice(max(-dx, 0), -max(dx, 0) or None))
        b = (..., slice(dy, None), slice(max(dx, 0), min(dx, 0) or None))
        block = ~separated(boxes, a, b)[:, None]
        accepted[a] &= ~((scores[a] < scores[b]) & block)
        accepted[b] &= ~((scores[b] < scores[a]) & block)
    return accepted


def decode(output, sizes):
    """Retain the original per-block cap and geometry in every treatment."""
    result = {"peak": net.decode(output, sizes)}
    m = net.HALO//net.STRIDE
    logits, geometry = (v[:, :, m:-m, m:-m] for v in output)
    require(torch.isfinite(logits).all() and torch.isfinite(geometry).all(), "Nonfinite decoder input")
    side = net.CORE//net.STRIDE
    axis = torch.arange(side, device=logits.device)
    hw = logits.new_tensor(sizes)
    valid = ((axis[None, None, :]*net.STRIDE < hw[:, 0, None, None])
             & (axis[None, :, None]*net.STRIDE < hw[:, 1, None, None]))
    scores = logits.masked_fill(~valid[:, None], -torch.inf)
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"))
    center = (grid+.5+geometry[:, :2].clamp(-2.5, 2.5))*net.STRIDE
    size = geometry[:, 2:].clamp(-6, 6).exp()*geometry.new_tensor(net.PRIOR)[None, :, None, None]
    boxes = torch.cat((center, size), 1)
    for mode, source in (("geometry", scores.masked_fill(~keep(scores, boxes), -torch.inf)), ("none", scores)):
        values, idx = source.flatten(1).topk(100)
        cell = idx % (side*side)
        local = boxes.flatten(2).gather(2, cell[:, None].expand(-1, 4, -1))
        result[mode] = torch.cat(((idx//(side*side))[:, None], values.sigmoid()[:, None], local), 1).transpose(1, 2)
    return result


@torch.inference_mode()
def predict(model, pixels):
    require(not model.training and model.mode == "detail", "Expected a frozen detail model")
    h, w = pixels.shape[:2]
    candidates = {mode: [] for mode in MODES}
    stream = enumerate(spatial.blocks(pixels))
    while items := list(islice(stream, 4)):
        images = torch.from_numpy(np.stack([v for _, (_, v) in items])).permute(0, 3, 1, 2)
        heads = model(images)
        for mode, values in decode(heads, [block[2:] for _, (block, _) in items]).items():
            for (idx, ((x, y, bw, bh), _)), entries in zip(items, values.tolist(), strict=True):
                region = (max(0, x-net.HALO), max(0, y-net.HALO), min(w, x+bw+net.HALO), min(h, y+bh+net.HALO))
                for head, score, u, v, dx, dy in entries:
                    if score <= 0:
                        continue
                    c = vision17.CATEGORIES[int(head)]
                    cx, cy = x+u, y+v
                    box = max(0., cx-dx/2), max(0., cy-dy/2), min(w, cx+dx/2), min(h, cy+dy/2)
                    if box[0] < box[2] and box[1] < box[3]:
                        candidates[mode].append(Detection(c.category_id, c.name, score, box, idx, region))
    return {m: vision17.rows(nms(rows, .5)[:500]) for m, rows in candidates.items()}


def adjacent(gt):
    """Within-class index pairs of neighboring GT centers in the same prediction block."""
    cells = {}
    pairs = []
    for i, (x, y, w, h) in enumerate(gt[:, :4]):
        if w*h >= 1024:
            continue
        u, v = int((x+w/2)//net.STRIDE), int((y+h/2)//net.STRIDE)
        box = x, y, x+w, y+h
        block = net.CORE//net.STRIDE
        for a in range(u-1, u+2):
            for b in range(v-1, v+2):
                if a//block == u//block and b//block == v//block:
                    for j, other in cells.get((a, b), ()):
                        if iou(box, other) <= .5:
                            pairs.append((j, i))
        cells.setdefault((u, v), []).append((i, box))
    return pairs


def hits(gt, dt):
    """IoU 0.50 assignments for normal GT, matching the toolkit's last-index tie break."""
    require((gt[:, 4] == 1).all(), "Unexpected ignored class-specific target")
    taken = set()
    states = np.zeros(len(dt), dtype=bool)
    if len(gt) and len(dt):
        left = np.maximum(dt[:, None, :2], gt[None, :, :2])
        right = np.minimum((dt[:, :2]+dt[:, 2:4])[:, None], (gt[:, :2]+gt[:, 2:4])[None])
        inter = np.maximum(0, right-left).prod(axis=2)
        overlaps = inter/((dt[:, 2]*dt[:, 3])[:, None]+gt[:, 2]*gt[:, 3]-inter)
        for i in np.flatnonzero(overlaps.max(axis=1) >= .5):
            best = len(gt)-1-int(overlaps[i, ::-1].argmax())
            if overlaps[i, best] >= .5:
                states[i] = True
                taken.add(best)
                overlaps[:, best] = 0.
    require(np.array_equal(states, vismetric17._match(gt, dt)[:, 0] == 1), "Assignment differs from the toolkit")
    return taken


def nearby(truth, predicted, sizes):
    totals = Counter()
    for name in sorted(truth):
        gt, dt = vismetric17._filter(vismetric17._rows(truth[name], True),
                                    vismetric17._rows(predicted[name], False), sizes[name])
        for cid in range(1, 11):
            labels = gt[gt[:, 5] == cid]
            assigned = hits(labels, dt[dt[:, 5] == cid])
            pairs = adjacent(labels)
            ids = {i for link in pairs for i in link}
            totals.update(gt=len(labels), hits=len(assigned), crowded=len(ids), crowded_hits=len(ids & assigned),
                          pairs=len(pairs), pair_hits=sum(i in assigned and j in assigned for i, j in pairs))
            totals[f"class_{cid}_hits"] += len(assigned)
    return dict(totals)


def read(path):
    return json.loads(path.read_bytes())


def population(root, preview):
    train = data17.read_split(root, "train")
    val = data17.read_split(root, "val")
    require((len(train), len(val)) == ((256, 64) if preview else (6471, 548)), "Unexpected population")
    train_hash, images = vision17.identity(train)
    val_hash, hashes = vision17.identity(val)
    require(val_hash == VAL_HASH[len(val)] and set(images.values()).isdisjoint(hashes.values()),
            "Unexpected validation split or shared JPEG")
    return val, hashes, dict(train_sha256=train_hash, evaluation_sha256=val_hash, preview=preview, frames=len(val))


def reference(models, seed, split):
    folder = models/f"detail-{seed}"
    fit = read(folder/"fit/report.json")
    report = read(folder/"eval/report.json")
    weights = folder/"fit/model.pt"
    predictions = folder/"eval/predictions.jsonl"
    steps, frames = (1200, 256) if split["preview"] else (6471, 6471)
    require(fit["seed"] == seed == report["seed"] and fit["steps"] == steps and fit["batch"] == 8
            and fit["visits"] == steps*2 and fit["seen"] == fit["frames"] == frames
            and report["frames"] == split["frames"] and fit["train_sha256"] == split["train_sha256"]
            and report["evaluation_sha256"] == split["evaluation_sha256"]
            and report["mode"] == fit["mode"] == "detail" and report["device"] == "cpu"
            and report["checkpoint_sha256"] == fit["checkpoint_sha256"] == spatial.digest(weights)
            and report["predictions_sha256"] == spatial.digest(predictions), "Unexpected Pilot 17 reference")
    model, categories = spatial.restore(weights)
    require(model.mode == "detail" and categories == vision17.CATEGORIES
            and fit["parameters"] == sum(p.numel() for p in model.parameters()), "Unexpected head")
    meta = dict(**split, seed=seed, checkpoint_sha256=fit["checkpoint_sha256"], source_sha256=spatial.digest(Path(__file__)),
                baseline_sha256=report["predictions_sha256"], training_batches_sha256=fit["batches_sha256"])
    return model, predictions, report["metrics"], meta


def measure(frames, hashes, reference_path, model, path):
    with reference_path.open() as old, gzip.open(path, "xt", compresslevel=1) as stream:
        for i, (frame, line) in enumerate(zip(frames, old, strict=True), 1):
            pixels = vision17.pixels(frame, hashes)
            ref = json.loads(line)
            require(ref["name"] == frame.name and ref["sha256"] == hashes[frame.name]
                    and pixels.shape[:2] == (ref["height"], ref["width"]), "Unexpected source frame")
            results = predict(model, pixels)
            require(results["peak"] == ref["detections"], f"Baseline changed at {frame.name}")
            row = dict(name=frame.name, sha256=hashes[frame.name], detections=results)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream)
            if i % 50 == 0 or i == len(frames):
                print(i, "of", len(frames), flush=True)


def valid(rows, w, h):
    return (len(rows) <= 500 and rows == sorted(rows, key=lambda a: -a[4])
            and all(len(r) == 8 and all(map(math.isfinite, r)) and 0 < r[4] <= 1
                    and type(r[5]) is int and 1 <= r[5] <= 10 and r[6:] == [-1, -1]
                    and r[0] >= 0 and r[1] >= 0 and r[2] > 0 and r[3] > 0
                    and r[0]+r[2] <= w+1e-5 and r[1]+r[3] <= h+1e-5 for r in rows))


def replay(frames, hashes, reference_path, original, path):
    truth = {f.name: f.rows for f in frames}
    results = {m: {} for m in MODES}
    sizes = {}
    with reference_path.open() as old, gzip.open(path, "rt") as stream:
        for f, line, previous in zip(frames, stream, old, strict=True):
            r, ref = json.loads(line), json.loads(previous)
            with Image.open(f.path) as source:
                sizes[f.name] = source.size
            rows = r["detections"]
            require(r["name"] == ref["name"] == f.name and set(rows) == set(MODES)
                    and ref["sha256"] == r["sha256"] == hashes[f.name]
                    and (ref["width"], ref["height"]) == sizes[f.name] and rows["peak"] == ref["detections"],
                    "Changed record or reference")
            for m in MODES:
                require(valid(rows[m], *sizes[f.name]), "Invalid detections")
                results[m][f.name] = rows[m]
    metrics = {}
    for mode, predicted in results.items():
        scores = vismetric17.score(truth, predicted, image_sizes=sizes)
        if mode == "peak":
            require(scores == original, "Baseline metrics differ")
        metrics[mode] = dict(metrics=scores, nearby=nearby(truth, predicted, sizes))
    return metrics


def job(models, population_data, output, seed, verify):
    frames, hashes, split = population_data
    model, original, scores, meta = reference(models, seed, split)
    path = output/"predictions.jsonl.gz"
    if verify:
        report = read(output/"report.json")
        require(report["meta"] == meta and report["predictions_sha256"] == spatial.digest(path),
                "Artifact identity mismatch")
    else:
        output.mkdir(parents=True, exist_ok=False)
        measure(frames, hashes, original, model, path)
    result = replay(frames, hashes, original, scores, path)
    if verify:
        require(report["results"] == result, "Reported scores differ from replay")
    else:
        vision17.write(output/"report.json", dict(meta=meta, predictions_sha256=spatial.digest(path),
                                                  torch=str(torch.__version__), results=result))
    return result


def decide(reports, preview):
    require(set(reports) == ({42} if preview else set(SEEDS)), "Missing seed")
    rows, deltas = [], []
    for seed, report in reports.items():
        base = None
        for mode in MODES:
            data = report[mode]
            scores, counts = data["metrics"], data["nearby"]
            fields = {k: scores[k] for k in ("ap", "ap50", "ap75", "macro_ap", "ar500")}
            fields.update(pedestrian=scores["per_class"]["1"]["ap"])
            fields.update({k: counts[k] for k in ("gt", "hits", "crowded", "crowded_hits", "pairs", "pair_hits")})
            rows.append(dict(seed=seed, mode=mode, **fields))
            if mode == "peak":
                base = fields
            else:
                require(all(fields[k] == base[k] for k in ("gt", "crowded", "pairs")), "Changing populations")
                deltas.append(dict(seed=seed, mode=mode, **{k: v-base[k] for k, v in fields.items()}))
    primary = [r for r in deltas if r["mode"] == "geometry"]
    means = {k: statistics.mean(r[k] for r in primary) for k in ("ap", "pedestrian", "crowded_hits", "pair_hits")}
    wins = sum(r["ap"] > 0 for r in primary)
    passed = means["ap"] > 0 and wins >= 2 and means["pedestrian"] >= 0 and means["crowded_hits"] > 0
    return rows, deltas, dict(mean_delta=means, wins=wins, preview=preview, passed=None if preview else passed)


def run(root, models, output, preview, records=None):
    data = population(root, preview)
    require(not output.exists(), "Use a fresh output directory")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"run"
        stage.mkdir()
        reports = {}
        for seed in ((42,) if preview else SEEDS):
            print("detail", seed, flush=True)
            folder = (records or stage)/f"detail-{seed}"
            reports[seed] = job(models, data, folder, seed, verify=records is not None)
        scores, pairs, decision = decide(reports, preview)
        for filename, rows in (("scores.csv", scores), ("pairs.csv", pairs)):
            with (stage/filename).open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        vision17.write(stage/"decision.json", decision)
        require(not output.exists(), "Output exists")
        stage.rename(output)
    print(json.dumps(decision, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "models", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--records", type=Path, help="Verify and rescore saved jobs without new inference")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(**vars(parser.parse_args()))
