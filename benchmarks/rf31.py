"""Frozen RF-DETR scale, information and selective refinement probes for Pilot 31."""
from __future__ import annotations

from collections import Counter
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import re
import struct
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.datasets.coco import pixel_digest, read_frame
from volokitin_vision.detectors import Detection
from volokitin_vision.tiling import grid, iou, nms, project
from volokitin_vision.tiling.seams import seam_nms

from . import baselines18, evidence31, routes30
from .transfer09 import sha


def jobs():
    """Only plain settings are needed to enumerate the schedule."""
    tasks = {}
    for source, sides in (("native", (1024, 768, 512, 384)), ("down1280", (1024, 512))):
        for size in sides:
            tasks[f"rf-{source}-{size}"] = dict(source=source, size=size, detail="none")
    for policy in ("full", "uniform", "focus"):
        tasks[f"rf-dual-{policy}"] = dict(source="native", size=1024, detail=policy)
    return tasks


def _model(weights, device):
    if sha(weights) != baselines18.WEIGHTS["rf"]:
        raise ValueError("Unexpected RF-DETR Small checkpoint")
    if device == "cuda:0":
        # The launcher exposes just the assigned physical GPU to this worker.
        device = "cuda"
    adapter = load_model(weights=weights, device=device).adapter
    if (adapter.version != "1.13.2" or adapter.max_detections != 300 or adapter.device != device
            or adapter.weights_sha256 != baselines18.WEIGHTS["rf"]):
        raise ValueError("Incorrect RF-DETR adapter")
    return adapter


def _reduced(rgb):
    """Apply the VV Lab bilinear bottleneck once to the whole 16:9 image."""
    import torch
    from torch.nn.functional import interpolate

    w, h = rgb.size
    if w*9 != h*16 or w <= 1280:
        raise ValueError("Expected a native 16:9 image")
    # Process one plane at a time to bound host memory for concurrent 8K workers.
    result = np.empty((h, w, 3), dtype=np.uint8)
    for i, channel in enumerate(rgb.split()):
        plane = torch.from_numpy(np.array(channel))[None, None].float()
        small = interpolate(plane, (720, 1280), mode="bilinear", align_corners=False)
        restored = interpolate(small, (h, w), mode="bilinear", align_corners=False)
        result[:, :, i] = restored[0, 0].round_().byte().numpy()
    return Image.fromarray(result)


def _windows(size, spec):
    side = spec["size"]
    coarse = grid(*size, side, side*3//16)
    detail = [] if spec["detail"] == "none" else grid(*size, 512, 96)
    return coarse, detail


def _route(size, policy, windows, overview):
    if policy in ("none", "full"):
        return list(range(len(windows)))
    k = math.ceil(len(windows)/4)
    if policy == "uniform":
        return routes30._pick(windows, k, lambda i, picks: routes30._spread(windows, i, picks))
    if policy != "focus":
        raise ValueError("Unknown detail route")
    hints = [(1, d.score, (x+r)/2, (y+b)/2, (r-x)*(b-y))
             for d in overview if d.score > .05 for x, y, r, b in [d.xyxy]]
    return routes30._focus(windows, k, hints, [0.]*len(windows), *size, reserve=0)


def _detect(adapter, rgb, windows, indices, offset=0):
    person, = (c for c in adapter.categories if c.category_id == 1)
    result = []
    for i in range(0, len(indices), 4):
        ids = indices[i:i+4]
        batch = [rgb.crop(windows[j]) for j in ids]
        answers = adapter.predict_batch(batch, 0., input_size=1024)
        for j, preds in zip(ids, answers, strict=True):
            if len(preds) > 300:
                raise ValueError("Exceeded the RF query/class cap")
            for p in preds:
                if not 0 <= p.score <= 1 or not all(map(math.isfinite, p.xyxy)):
                    raise ValueError("Nonfinite RF output or invalid score")
                if p.score > 0 and p.head_index == person.head_index:
                    d = project(p, windows[j], offset+j, person)
                    if d is not None:
                        result.append(d)
    return result


def smoke(weights, device):
    """Exercise an actual four-input pass without opening validation data."""
    adapter = _model(weights, device)
    image = Image.new("RGB", (928, 928), (37, 91, 147))
    wins = grid(*image.size, 512, 96)
    rows = _detect(adapter, image, wins, range(len(wins)))
    adapter.synchronize()
    return dict(windows=len(wins), persons=len(rows), version=adapter.version, device=adapter.device)


def _small(d):
    x, y, r, b = d.xyxy
    return (r-x)*(b-y) < 1024


def _refine(coarse, detail):
    """Protect already returned large predictions while competing for small slots."""
    protected = [d for d in coarse[:500] if not _small(d)]
    small = [d for rows in (coarse, detail) for d in rows if _small(d)]
    eligible = [d for d in small if not any(iou(d.xyxy, p.xyxy) > .5 for p in protected)]
    candidates = nms(eligible, .5)
    merged = sorted(protected+candidates, key=lambda d: -d.score)
    # A low-scoring protected box can fall outside a naive global top-500.
    kept = sorted(protected+candidates[:500-len(protected)], key=lambda d: -d.score)
    return merged, kept


# Per-frame private cache. The hash binds the original projected candidates
# to the input pixels, protocol and inference environment. No pickle.
_ROW = struct.Struct("<I5d")


def _pack(key, rows):
    body = b"".join(_ROW.pack(d.tile_id, d.score, *d.xyxy) for d in rows)
    return hashlib.sha256(key+body).digest() + body


def _unpack(key, raw, windows):
    body = raw[32:]
    if (len(body) % _ROW.size or len(body) > 300*len(windows)*_ROW.size
            or hashlib.sha256(key+body).digest() != raw[:32]):
        raise ValueError("Invalid cached RF proposals")
    rows, counts = [], Counter()
    for j, score, x, y, r, b in _ROW.iter_unpack(body):
        if j >= len(windows) or not 0 < score <= 1:
            raise ValueError("Invalid cached RF tile or confidence")
        l, t, right, bottom = windows[j]
        counts[j] += 1
        if counts[j] > 300 or not l <= x < r <= right or not t <= y < b <= bottom:
            raise ValueError("Invalid cached RF geometry or count")
        rows.append(Detection(1, "person", score, (x, y, r, b), j, windows[j]))
    return rows


def _frame(adapter, spec, frame, path, key):
    size = frame.width, frame.height
    first, second = _windows(size, spec)
    cached = None
    if path.exists():
        try:
            cached = _unpack(key, path.read_bytes(), first+second)
        except ValueError:
            print("Recomputing invalid RF cache", path.name, flush=True)
    if cached is None:
        with read_frame(frame.path) as rgb:
            if pixel_digest(rgb) != frame.pixel_sha256:
                raise ValueError("Changed source pixels")
            source = _reduced(rgb) if spec["source"] == "down1280" else rgb
            main = _detect(adapter, source, first, range(len(first)))
            coarse = seam_nms(main, .5)
            ids = _route(size, spec["detail"], second, coarse[:500])
            extra = _detect(adapter, source, second, ids, len(first))
        raw = _pack(key, main+extra)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(raw)
        Path(tmp.name).replace(path)
    else:
        main = [d for d in cached if d.tile_id < len(first)]
        extra = [d for d in cached if d.tile_id >= len(first)]
        coarse = seam_nms(main, .5)
        ids = _route(size, spec["detail"], second, coarse[:500])
        if any(d.tile_id-len(first) not in ids for d in extra):
            raise ValueError("Cached predictions are outside the route")
    if second:
        merged, kept = _refine(coarse, seam_nms(extra, .5))
    else:
        merged, kept = coarse, coarse[:500]
    return main+extra, merged, kept, ids, len(first)


def _coverage(frame, rows, evidence=None):
    """Nonexclusive IoU >= .50. One prediction may support several labels."""
    coords = np.array([d.xyxy for d in rows], dtype=np.float64).reshape(-1, 4)
    x, y, r, b = coords.T
    areas = (r-x)*(b-y)
    if evidence is not None:
        scores = np.asarray([d.score for d in rows])
    hits = []
    for _, (l, t, right, bottom) in frame.boxes:
        intersect = (np.maximum(0., np.minimum(r, right)-np.maximum(x, l))
                     * np.maximum(0., np.minimum(b, bottom)-np.maximum(y, t)))
        union = areas+(right-l)*(bottom-t)-intersect
        seen = intersect >= .5*union
        covered = bool(seen.any())
        hits.append(covered)
        if evidence is not None:
            iou_max = float((intersect/union).max(initial=0.))
            confidence = float(scores[seen].max(initial=0.))
            rank = 1 + int((scores > confidence).sum()) if covered else 0
            distinct = len({rows[i].tile_id for i in np.flatnonzero(seen)})
            evidence.append([round(iou_max*10000), round(confidence*1000000), rank, distinct])
    return hits


def _mask(values):
    return np.packbits(np.asarray(values, dtype=bool), bitorder="little").tobytes().hex()


def _summary(frames, masks):
    groups = dict(all=[], tiny=[], small=[], nonsmall=[])
    for frame in frames:
        for _, (x, y, r, b) in frame.boxes:
            groups["all"].append(True)
            groups["tiny"].append(b-y < 12)
            groups["small"].append((r-x)*(b-y) < 1024)
            groups["nonsmall"].append((r-x)*(b-y) >= 1024)
    return {k: dict(gt=sum(g), **{s: sum(a and b for a, b in zip(g, v, strict=True))
                                 for s, v in masks.items()}) for k, g in groups.items()}


def _domain(adapter, spec, frames, cache, domain):
    results, counts, selected, evidence = {}, [], [], []
    masks = dict(raw=[], raw25=[], merged=[], kept=[])
    digest = hashlib.sha256()
    for frame in frames:
        image_id = frame.image_id
        key = f"{cache.name}/{domain}/{image_id}/{frame.pixel_sha256}".encode()
        path = cache/f"{domain}-{image_id}.bin"
        rows, merged, kept, ids, inputs = _frame(adapter, spec, frame, path, key)
        digest.update(bytes.fromhex(sha(path)))
        results[image_id] = kept
        counts.append([image_id, inputs, len(ids), len(rows), len(merged), len(kept)])
        if ids:
            selected.append(hex(sum(1 << j for j in ids)))
        for name, stage in (("raw", rows), ("raw25", [d for d in rows if d.score > .25]),
                            ("merged", merged), ("kept", kept)):
            masks[name].extend(_coverage(frame, stage, evidence if name == "raw" else None))
        print("RF", domain, *counts[-1], flush=True)
    # Keep both masks. Rounding can move an IoU across .5 at the last stage.
    datasets = {domain: SimpleNamespace(valid=frames)}
    raw = evidence31.pack(datasets, {domain: results})
    packed = evidence31.unpack(datasets, raw)[domain]
    masks["returned"] = [v for f in frames for v in _coverage(f, packed[f.image_id])]
    return results, dict(counts=counts, selected=selected, coverage=_summary(frames, masks), raw_evidence=evidence,
                         masks={k: _mask(v) for k, v in masks.items()}, cache_sha256=digest.hexdigest())


def _validate_domain(spec, meta, frames, predictions):
    total = sum(len(f.boxes) for f in frames)
    selections = meta["selected"]
    if (set(meta["masks"]) != {"raw", "raw25", "merged", "kept", "returned"}
            or not re.fullmatch("[a-f0-9]{64}", meta["cache_sha256"])
            or len(meta["raw_evidence"]) != total or len(meta["counts"]) != len(frames)
            or len(selections) != (0 if spec["detail"] == "none" else len(frames))
            or set(predictions) != {f.image_id for f in frames}):
        raise ValueError("Invalid RF diagnostics shape")
    masks = {}
    for name, mask in meta["masks"].items():
        values = np.unpackbits(np.frombuffer(bytes.fromhex(mask), dtype=np.uint8), bitorder="little")
        flags = values[:total].tolist()
        if len(flags) != total or _mask(flags) != mask:
            raise ValueError("Invalid RF coverage mask")
        masks[name] = flags
    if _summary(frames, masks) != meta["coverage"]:
        raise ValueError("Incorrect RF coverage counts")
    offset = 0
    for i, frame in enumerate(frames):
        size = frame.width, frame.height
        main, detail = _windows(size, spec)
        expected = _route(size, spec["detail"], detail, [])
        row = meta["counts"][i]
        image_id, base_n, n, raw, merged, kept = row
        if (any(type(x) is not int for x in row) or image_id != frame.image_id
                or base_n != len(main) or n != len(expected) or not 0 <= merged <= raw <= 300*(n+base_n)
                or kept != min(merged, 500) or kept != len(predictions[image_id])):
            raise ValueError("Invalid RF per-frame counts")
        if detail:
            bits = int(selections[i], 16)
            if (bits < 0 or bits.bit_length() > len(detail) or bits.bit_count() != n
                    or hex(bits) != selections[i]
                    or spec["detail"] != "focus" and bits != sum(1 << j for j in expected)):
                raise ValueError("Invalid detail selection")
        # Exact agreement with the transmitted predictions is required only
        # for the returned mask. The private FP64 coordinates may differ.
        for found in _coverage(frame, predictions[image_id]):
            evidence = meta["raw_evidence"][offset]
            iou_q, score_q, rank, views = evidence
            proposed = masks["raw"][offset]
            strong = masks["raw25"][offset]
            if (any(type(x) is not int for x in evidence)
                    or not 0 <= iou_q <= 10000 or not 0 <= score_q <= 1000000
                    or not 0 <= views <= min(base_n+n, raw) or not 0 <= rank <= raw
                    or bool(rank) != proposed or bool(views) != proposed
                    or (not proposed and (strong or score_q or iou_q > 5000))
                    or (proposed and iou_q < 5000)
                    or (strong and score_q < 250000) or (not strong and score_q > 250000)
                    or masks["kept"][offset] > masks["merged"][offset]
                    or masks["returned"][offset] != found):
                raise ValueError("Inconsistent RF proposal evidence")
            offset += 1


def validate_report(spec, report, datasets, predictions):
    """Validate identities and evidence accounting independent of GPU libraries.

    The private raw proposals are absent from the returned ZIP. Their reported
    masks can be checked for consistency, not independently reconstructed.
    """
    try:
        config = report["config"]
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        if (spec not in jobs().values() or config["spec"] != spec or report["cache"] != digest
                or set(report["domains"]) != set(datasets) or set(datasets) != set(predictions)):
            raise ValueError("RF report and task do not agree")
        for domain, ds in datasets.items():
            _validate_domain(spec, report["domains"][domain], ds.valid, predictions[domain])
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Malformed RF report") from exc


def run(spec, *, data, weights, work, device, limit=None):
    """Run one frozen probe. A non-None limit is reserved for local integration tests."""
    if spec not in jobs().values() or (limit is not None and (type(limit) is not int or limit < 1)):
        raise ValueError("Invalid RF experiment")
    adapter = _model(weights, device)
    package = Path(sys.path[0])
    source_sha = sha(package if package.is_file() else Path(__file__))
    config = dict(spec=spec, device=adapter.device, rf=adapter.weights_sha256, source_sha256=source_sha,
                  versions={k: version(k) for k in ("torch", "torchvision", "rfdetr", "Pillow", "numpy")})
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    cache = work/"rf31-cache"/digest
    cache.mkdir(parents=True, exist_ok=True)
    predictions, report = {}, dict(config=config, limit=limit, cache=digest, domains={})
    for domain in baselines18.COHORTS:
        frames = baselines18.dataset(data, domain).valid[:limit]
        predictions[domain], report["domains"][domain] = _domain(adapter, spec, frames, cache, domain)
    return predictions, report
