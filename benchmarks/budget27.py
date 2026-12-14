"""Spend extra RF-DETR views only on selected source windows. See pilot24.md."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.tiling import grid
from volokitin_vision.tiling.seams import seam_nms

from . import baselines18, full14, fusion21, geometry10, transfer25, vote_adapter, votes22
from .transfer09 import sha
from .vision17 import write


BUDGETS = (4, 2)


def priority(rows):
    a = rows[(rows[:, 6] == 0) & (rows[:, 4] > .005)]
    p = a[:, 4]
    size = np.sqrt((a[:, 2:4]-a[:, :2]).prod(1))
    return float((p*(1-p)/(1+size/32)).sum())


def choose(probes, divisor, method):
    n = len(probes)
    if not n or divisor not in BUDGETS:
        raise ValueError("Invalid budget")
    count = math.ceil(n/divisor)
    if method == "uniform":
        return [math.floor((i+.5)*n/count) for i in range(count)]
    if method != "priority":
        raise ValueError("Unknown selector")
    return sorted(sorted(range(n), key=lambda i: -priority(probes[i]))[:count])


def oracle(frame, windows, divisor):
    centers = [((l+r)/2, (t+b)/2) for _, (l, t, r, b) in frame.boxes if (r-l)*(b-t) < 1024]
    counts = [sum(l <= x < r and t <= y < b for x, y in centers) for l, t, r, b in windows]
    return sorted(sorted(range(len(windows)), key=lambda i: -counts[i])[:math.ceil(len(windows)/divisor)])


def _local(rows, tile, window, model):
    if not len(rows) or not (rows[:, 4] > .005).any():
        return []
    size = window[2]-window[0], window[3]-window[1]
    result = votes22.refine(votes22.features(rows, size), size, model)
    return transfer25.project(result, tile, window)


def _merge(windows):
    return sorted(seam_nms([d for group in windows for d in group], .5), key=lambda d: -d.score)[:500]


def replay(frame, windows, arrays, model):
    probes = [a[a[:, 6] == 0] for a in arrays]
    routes = {"base": [], "full": list(range(len(windows)))}
    for divisor in BUDGETS:
        for method in ("uniform", "priority"):
            routes[f"{method}-{divisor}"] = choose(probes, divisor, method)
        routes[f"oracle-{divisor}"] = oracle(frame, windows, divisor)
    # Both lists are materialized only for the offline replay. The real selector
    # below requests additional views strictly after scoring the first pass.
    local = [(_local(probes[i], i, box, model), _local(arrays[i], i, box, model))
             for i, box in enumerate(windows)]
    results = {}
    for key, chosen in routes.items():
        dets = _merge(pair[int(i in chosen)] for i, pair in enumerate(local))
        results[key] = (len(windows)+4*len(chosen), chosen, dets)
    return results


def _predictions(output, view_ids, views):
    rows = []
    for i, group in zip(view_ids, output, strict=True):
        x, y = views[i][:2]
        for p in group:
            l, t, r, b = p.xyxy
            if p.head_index == 1 and l < r and t < b:
                rows.append([x+l, y+t, x+r, y+b, p.score, 0, i])
    return np.asarray(rows, dtype=np.float64).reshape(-1, 7)


def online(image, adapter, model, divisor):
    windows = grid(*image.size, 1024, 192)
    proposals = []
    for start in range(0, len(windows), 4):
        crops = [image.crop(window) for window in windows[start:start+4]]
        output = adapter.predict_batch(crops, 0., input_size=640)
        for crop, group in zip(crops, output, strict=True):
            proposals.append(_predictions([group], [0], fusion21.windows(*crop.size)))
    chosen = choose(proposals, divisor, "priority")
    for idx in chosen:
        crop = image.crop(windows[idx])
        views = fusion21.windows(*crop.size)
        output = adapter.predict_batch([crop.crop(v) for v in views[1:]], 0., input_size=640)
        extra = _predictions(output, range(1, 5), views)
        proposals[idx] = np.concatenate((proposals[idx], extra))
    output = transfer25.resolve(proposals, windows, {"cross": (model, {})}, only_head=True)["cross"]
    return output, chosen, len(windows)+4*len(chosen)


def decision(table):
    result = []
    rows = {(r["domain"], r["method"]): r for r in table}
    for divisor in BUDGETS:
        passed = True
        hits = full_hits = 0
        for domain in baselines18.COHORTS:
            full = rows[domain, "full"]
            priority_row = rows[domain, f"priority-{divisor}"]
            uniform = rows[domain, f"uniform-{divisor}"]
            if (not all(priority_row[k] >= .95*full[k] for k in ("ap", "ap_small"))
                    or priority_row["ap_small"] <= uniform["ap_small"]):
                passed = False
            hits += priority_row["budget"]
            full_hits += full["budget"]
        result.append(dict(divisor=divisor, hits=hits, full_hits=full_hits,
                           passed=passed and full_hits > 0 and hits >= .95*full_hits))
    return result


def audit(root, proposals, reference, checkpoint, output, seed=42):
    model, spec = vote_adapter.load_head(checkpoint)
    if seed not in (42, 17, 91) or spec["seed"] != seed:
        raise ValueError("Wrong checkpoint for the requested seed")
    table = []
    output.mkdir(parents=True, exist_ok=False)
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        folder = proposals/domain
        source = json.loads((folder/"manifest.json").read_bytes())
        ref = reference/domain/f"cross-{seed}.jsonl"
        report = json.loads(ref.with_suffix(".json").read_bytes())
        if (source["weights"] != baselines18.WEIGHTS["rf"] or report["predictions"] != sha(ref)
                or report["fit"] != spec or report["source"] != sha(folder/"manifest.json")):
            raise ValueError("Invalid Pilot 25 control")
        track, totals = {}, {}
        path = output/f"{domain}.jsonl"
        with ref.open() as old, path.open("x") as stream:
            for frame, record, line in zip(data.valid, source["images"], old, strict=True):
                target = folder/f"{frame.image_id}.npz"
                windows = grid(frame.width, frame.height, 1024, 192)
                if (record["image_id"] != frame.image_id or record["hash"] != frame.pixel_sha256
                        or sha(target) != record["file_sha256"] or list(map(tuple, record["windows"])) != windows):
                    raise ValueError("Unverified frame")
                with np.load(target, allow_pickle=False) as archive:
                    forecasts = replay(frame, windows, list(archive.values()), model)
                original = json.loads(line)
                if (original["image_id"] != frame.image_id or forecasts["full"][2] !=
                        [baselines18._detection(t) for t in original["detections"]]):
                    raise ValueError("Full route did not reproduce the reference")
                row = {}
                for key, (calls, chosen, dets) in forecasts.items():
                    track.setdefault(key, {})[frame.image_id] = dets
                    totals[key] = totals.get(key, 0)+calls
                    row[key] = dict(inputs=calls, chosen=chosen, detections=[asdict(d) for d in dets])
                print(json.dumps(dict(image_id=frame.image_id, routes=row),
                                 separators=(",", ":"), allow_nan=False), file=stream)
        for key, predictions in track.items():
            score = full14.summarize(data.valid, predictions, data.categories)["all"]
            table.append(dict(domain=domain, method=key, frames=len(data.valid), inputs=totals[key],
                              pixels=totals[key]*640**2, ap=100*score["ap"], ap_small=100*score["ap_small"],
                              budget=score["matched"]["small_tp"], short=score["short_hits"],
                              predictions_sha256=sha(path)))
            print(domain, key, totals[key], table[-1]["ap_small"], flush=True)
    geometry10.save(output/"scores.csv", table)
    write(output/"decision.json", decision(table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "proposals", "reference", "checkpoint", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 17, 91), default=42,
                        help="42 for the primary experiment, 17 and 91 for sensitivity checks")
    torch.set_num_threads(1)
    audit(**vars(parser.parse_args()))
