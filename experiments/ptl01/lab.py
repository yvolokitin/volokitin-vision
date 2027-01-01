"""Shared pieces for the Panther Lake experiments on the v0.4.0 graph.

The network, preprocessing, decoder and suppression are imported from the
package. Nothing here changes the released inference path.
"""

import contextlib
import hashlib
import io
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms

from volokitin_vision.detectors import field
from volokitin_vision.detectors.field.net import load_state
from volokitin_vision.detectors.field.v04 import prepare as letterbox
from volokitin_vision.detectors.field.v04.learn import decode
from volokitin_vision.detectors.field.v04.model import FieldNet
from volokitin_vision.detectors.field.v05 import prepare as stretched
from volokitin_vision.detectors.field.v05.decode import _refine
from volokitin_vision.detectors.field.v05.model import FieldNet as FieldNetB2

from .splits import DATA, PRIVATE, image_path, labels, split

RUNS = DATA / "runs" / "ptl01"
CACHE = DATA / "cache"
METRICS = "AP AP50 AP75 AP_S AP_M AP_L AR1 AR10 AR100 AR_S AR_M AR_L".split()
GEOMETRY = {"letterbox": letterbox, "stretch": stretched}
# Unpublished checkpoints are named in vision-data/checkpoints.json, relative to VV_PRIVATE.
CHECKPOINTS = {"v040": DATA / "dl" / "weights" / "VV-Field-v0.4.0.pt"}
if (DATA / "checkpoints.json").exists():
    CHECKPOINTS |= {k: PRIVATE / v for k, v in json.loads((DATA / "checkpoints.json").read_text()).items()}
DEVICE = next((d for d in ("cuda", "xpu") if getattr(torch, d).is_available()), "cpu")


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(name, geometry="letterbox"):
    """Memory-mapped canvases with their resized and original (width, height)."""
    ids = split(name)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}-{geometry}.npy"
    meta = CACHE / f"{name}-{geometry}.json"
    if not meta.exists():
        out = np.lib.format.open_memmap(path, "w+", np.uint8, (len(ids), 640, 640, 3))

        def one(i):
            with Image.open(image_path(name, ids[i])) as im:
                rgb = im.convert("RGB")
            out[i], size = GEOMETRY[geometry](rgb)
            return [*size, *rgb.size]

        with ThreadPoolExecutor(12) as pool:
            sizes = list(pool.map(one, range(len(ids))))
        out.flush()
        del out
        meta.write_text(json.dumps({"ids": ids, "sizes": sizes}))
    info = json.loads(meta.read_text())
    if tuple(info["ids"]) != ids:
        raise ValueError(f"Stale input cache {path}")
    return np.load(path, mmap_mode="r"), np.array(info["sizes"]), ids


def driver(engine):
    """Hardware and driver behind an engine name of `validate`."""
    if engine in ("CPU", "cpu") or engine == "torch" and DEVICE == "cpu":
        return platform.processor()
    kind = getattr(torch, DEVICE if DEVICE != "cpu" else "cuda")
    if not kind.is_available():
        return "unknown"
    info = kind.get_device_properties(0)
    return f"{info.name}, driver {getattr(info, 'driver_version', torch.version.cuda)}"


def identity(file, part, geometry, engine, precision, graph="eager"):
    """Everything a proposal cache depends on. `graph` is the digest of an exported graph."""
    code = hashlib.sha256()
    package = Path(field.__file__).parent
    for path in (*sorted(package.rglob("*.py")), *(Path(__file__).with_name(f"{k}.py") for k in ("lab", "fast", "splits"))):
        code.update(path.read_bytes().replace(b"\r\n", b"\n"))
    listed = hashlib.sha256(json.dumps(split(part)).encode()).hexdigest()
    return dict(weights=sha(file), images=len(split(part)), image_list=listed, geometry=geometry, graph=graph, code=code.hexdigest(),
                engine=engine, precision=precision, device=driver(engine),
                versions={k: version(k) for k in ("torch", "torchvision", "openvino", "numpy", "pillow")})


def state(name):
    """CPU state_dict of a named checkpoint or of a file, whatever container it came in."""
    row = torch.load(CHECKPOINTS.get(name, name), map_location="cpu", weights_only=True)
    for key in ("state", "ema", "model"):
        if key in row and isinstance(row[key], dict):
            row = row[key]
            if "state" in row and isinstance(row["state"], dict):
                row = row["state"]
            break
    if not row or not all(map(torch.is_tensor, row.values())):
        raise ValueError(f"No weights in {name}: {list(row)[:5]}")
    return {k: v.clone() for k, v in row.items()}


def mix(weights):
    """Average floating tensors in double precision. `weights` maps names to shares."""
    total = sum(weights.values())
    states = {k: state(k) if isinstance(k, str) else k for k in weights}
    first = next(iter(states.values()))
    if any(s.keys() != first.keys() for s in states.values()):
        raise ValueError("Different networks cannot be averaged")
    out = {}
    for key, ref in first.items():
        if ref.is_floating_point():
            acc = sum(states[k][key].double() * (w / total) for k, w in weights.items())
            out[key] = acc.to(ref.dtype)
        else:
            out[key] = ref.clone()
    return out


def network(weights, device=DEVICE):
    """The dense detector the weights belong to. B1 of v0.4.0 and B2 of E60 differ in the first projection."""
    kind = FieldNet if weights["project.0.0.0.weight"].shape[1] == 80 else FieldNetB2
    net = load_state(kind(80), weights).eval().requires_grad_(False)
    return net.to(device, memory_format=torch.channels_last)


def pixels(images, rows, device=DEVICE):
    x = torch.from_numpy(np.ascontiguousarray(images[rows]))
    return x.to(device).permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def recalibrate(net, name="bn", geometry="letterbox", count=1024, batch=16):
    """Replace BatchNorm statistics by double-precision means of per-batch statistics."""
    images, _, _ = inputs(name, geometry)
    layers = [m for m in net.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    totals = [[0.0, 0.0] for _ in layers]
    momentum = [m.momentum for m in layers]
    for m in layers:
        m.train()
        m.momentum = 1.0
    steps = 0
    for i in range(0, count, batch):
        net(pixels(images, slice(i, i + batch), next(net.parameters()).device))
        for m, t in zip(layers, totals, strict=True):
            t[0] = t[0] + m.running_mean.double().cpu()
            t[1] = t[1] + m.running_var.double().cpu()
        steps += 1
    for m, t, old in zip(layers, totals, momentum, strict=True):
        m.running_mean.copy_((t[0] / steps).float())
        m.running_var.copy_((t[1] / steps).float())
        m.momentum = old
        m.eval()
    return net


@torch.inference_mode()
def proposals(net, name, geometry="letterbox", batch=8, limit=800):
    """Top location-class pairs in canvas coordinates, shape [N, limit, 6]."""
    images, sizes, ids = inputs(name, geometry)
    device = next(net.parameters()).device
    out = np.empty((len(ids), limit, 6), np.float32)
    for i in range(0, len(ids), batch):
        out[i : i + batch] = decode(
            net(pixels(images, slice(i, i + batch), device)), sizes[i : i + batch, :2].tolist(), limit
        ).cpu()
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite proposals")
    return out


def suppress(rows, iou=0.55, cap=100):
    """The release path. Returns canvas boxes, class index and score for the winners."""
    rows = torch.from_numpy(rows)
    rows = rows[rows[:, 5] > 0]
    return rows[batched_nms(rows[:, :4], rows[:, 5], rows[:, 4], iou)[:cap]].numpy()


def vote(rows, iou=0.55, cap=100):
    """Release suppression followed by the Field 09 coordinate vote. Scores and order stay."""
    rows = rows[rows[:, 5] > 0]
    raw = torch.from_numpy(rows)
    keep = batched_nms(raw[:, :4], raw[:, 5], raw[:, 4], iou)[:cap].numpy()
    return _refine(rows, keep) if len(keep) else rows[:0].astype(np.float64)


CATEGORY = None


def categories():
    global CATEGORY
    if CATEGORY is None:
        CATEGORY = np.array(sorted(c["id"] for c in labels("val2017")["categories"]))
    return CATEGORY


def detections(tops, name, geometry="letterbox", post=suppress):
    """COCO rows as an [n, 7] array of image, x, y, w, h, score, category."""
    _, sizes, ids = inputs(name, geometry)
    cats = categories()

    def one(i):
        r = post(tops[i])
        w, h, ow, oh = sizes[i]
        u, v = ow / w, oh / h
        x, y, a, b, c, s = r.astype(np.float64).T
        return np.column_stack(
            [np.full(len(r), ids[i]), u * x, v * y, u * (a - x), v * (b - y), s, cats[c.astype(int)]]
        )

    with ThreadPoolExecutor(8) as pool:
        return np.concatenate(list(pool.map(one, range(len(ids)))))


_GT = {}


def truth(name):
    if name not in _GT:
        from pycocotools.coco import COCO

        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = labels(name if name in ("val2017", "voc") else "train2017")
            keep = set(split(name))
            if name not in ("val2017", "voc"):
                gt.dataset = {
                    "images": [im for im in gt.dataset["images"] if im["id"] in keep],
                    "annotations": [a for a in gt.dataset["annotations"] if a["image_id"] in keep],
                    "categories": gt.dataset["categories"],
                }
            gt.createIndex()
        _GT[name] = gt
    return _GT[name]


def evaluate(rows, name, ids=None):
    """Return the 12 COCO metrics in points and the evaluator for further analysis."""
    from pycocotools.cocoeval import COCOeval

    gt = truth(name)
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes(rows), "bbox")
        if ids is not None:
            ev.params.imgIds = sorted(ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {k: float(v) * 100 for k, v in zip(METRICS, ev.stats, strict=True)}, ev


def record(run, **row):
    """Append one JSON line. The file is the raw log of the series."""
    RUNS.mkdir(parents=True, exist_ok=True)
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": run, **row}
    with (RUNS / "records.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    short = {k: round(v, 3) for k, v in row.get("metrics", {}).items() if k in METRICS[:6] + ["AR100"]}
    print(run, {k: v for k, v in row.items() if k not in ("metrics", "run", "at")}, short, flush=True)


def score(net, name, geometry="letterbox", run="", save=False, post=suppress, **note):
    start = time.time()
    tops = proposals(net, name, geometry)
    infer = time.time() - start
    rows = detections(tops, name, geometry, post)
    metrics, ev = evaluate(rows, name)
    record(run, split=name, geometry=geometry, metrics=metrics, seconds=round(infer, 1), **note)
    if save:
        RUNS.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(RUNS / f"{run}-{name}.npz", rows=rows)
    return metrics, rows, tops
