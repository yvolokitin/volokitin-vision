"""One real Field Lab job. Only confirm jobs can score official validation or Pilot 09."""

from __future__ import annotations

import json
import time
from zipfile import ZipFile

import numpy as np
import torch
from PIL import Image

from benchmarks import data17
from benchmarks import fieldlab_data as inputs
from benchmarks import fieldlab_train as training
from benchmarks import search32_data as vis
from tools import fieldlab_bundle as bundle
from tools import pack_field32 as transport
from tools.night09 import now, read, save, sha
from volokitin_vision.detectors import Detection
from volokitin_vision.detectors.field import VIS_NAMES
from volokitin_vision.detectors.field.decode import checked, infer
from volokitin_vision.detectors.field.net import build, load_record


def load_app(app):
    # The supervisor and worker have both checked the trusted, local application.
    with ZipFile(app) as z:
        recipes = json.loads(z.read("recipes.json"))
        payload = z.read("weights.bin")
    record = transport.extract(payload, "fast", False)
    if (
        record["step"] != 32000
        or record["source_sha256"] != bundle.SOURCE
        or record["names"] != VIS_NAMES
        or record["recipe"] != checked(recipes["fast"])
    ):
        raise ValueError("Wrong initial state")
    return payload, record, recipes


def detections(model, image, recipe, *, people=False):
    arr = infer(model, image, recipe, person=people)
    if (
        not np.isfinite(arr).all()
        or len(arr) > 500
        or (arr[:, 5] > 1).any()
        or np.any(arr[1:, 5] > arr[:-1, 5])
    ):
        raise ValueError("Invalid Field output")
    window = (0, 0, *image.size)
    return [
        Detection(
            int(k) + 1,
            "person" if people else VIS_NAMES[int(k)],
            s,
            (l, t, r, b),
            0,
            window,
        )
        for l, t, r, b, k, s in arr.tolist()
        if s > 0 and l < r and t < b
    ]


def evaluate(model, recipe, frames, hashes):
    raw = bytearray()
    for i, frame in enumerate(frames, 1):
        with inputs.image(frame, hashes) as rgb:
            raw.extend(vis.pack_boxes(detections(model, rgb, recipe), *rgb.size))
        if i % 16 == 0:
            print(now(), "VisDrone", i, "/", len(frames), flush=True)
    raw = bytes(raw)
    return raw, vis.score_wire(frames, raw)


def native(model, recipe, kit):
    from benchmarks import detail09, evidence31

    cohorts = evidence31.cohorts(kit / "data")
    pred, timing = {}, {}
    device = next(model.parameters()).device
    cuda = device.type == "cuda"
    for domain, ds in cohorts.items():
        pred[domain] = {}
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        with Image.fromarray(detail09._pixels(ds.valid[0])) as rgb:
            detections(model, rgb, recipe, people=True)
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for i, frame in enumerate(ds.valid, 1):
            with Image.fromarray(detail09._pixels(frame)) as rgb:
                if cuda:
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                rows = detections(model, rgb, recipe, people=True)
                if cuda:
                    torch.cuda.synchronize(device)
                times.append(1000 * (time.perf_counter() - t0))
            pred[domain][frame.image_id] = rows
            if i % 8 == 0 or i == len(ds.valid):
                print(now(), domain, i, "/", len(ds.valid), flush=True)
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
    raw = evidence31.pack(cohorts, pred)
    return raw, evidence31.summarize(cohorts, raw), timing


def _prior(root, key, artifact, identity):
    parent = root / "jobs" / key
    row = read(parent / "job.json")
    if row != bundle.completed(parent, key, row["job"], identity["kit_sha256"]):
        raise ValueError("Changed prior job")
    return parent / artifact


def trial(app, root, work, kit, identity, device):
    job = identity["job"]
    stage = job["stage"]
    payload, parent, recipes = load_app(app)
    report = {}
    if stage < 5:
        train, hashes = vis.read_index(root, "train", bundle.INDEX["train"])
        fit, panels = inputs.partition(train, hashes)
        frames = panels[min(stage, 3)]
        if stage < 4:
            record, report = training.fit(parent, work, identity, fit, hashes, device)
        elif job["members"]:
            record = training.mean_record(
                load_record(_prior(root, name, "model.pt", identity))
                for name in job["members"]
            )
        else:
            record = parent
        # The unrounded FP32 checkpoint is retained on the station, including for averaging.
        from benchmarks.fit_field32 import dump

        dump(work / "model.pt", record)
        report["checkpoint_sha256"] = sha(work / "model.pt")
        if stage >= 3:
            if stage == 3 or job["members"]:
                payload = transport.encode(record, recipes, report["checkpoint_sha256"])
            bundle._write(work / "weights.bin", payload)
            report["payload_sha256"] = bundle.digest(payload)
            record = transport.extract(payload, "fast", False)
    else:
        selection = read(root / "selection.json")
        declared = (
            selection["winner"] if job["member"] != "pool-source" else "pool-source"
        )
        if declared != job["member"]:
            raise ValueError("Changed locked decision")
        path = _prior(root, job["member"], "weights.bin", identity)
        payload = path.read_bytes()
        if bundle.digest(payload) != job["payload_sha256"]:
            raise ValueError("Wrong final model")
        report["payload_sha256"] = job["payload_sha256"]
        record = transport.extract(payload, job["mode"], False)
        frames, hashes = vis.read_index(root, "val", bundle.INDEX["val"])
    recipe = checked(recipes[job.get("mode", "fast")])
    if stage >= 3 and record["recipe"] != recipe:
        raise ValueError("Changed decoder")
    model = build(record).eval().to(device, memory_format=torch.channels_last)
    steps = job.get("steps", 0)
    save(
        work / "progress.json",
        {"phase": "VisDrone", "step": steps, "steps": steps, "updated": now()},
    )
    started = time.monotonic()
    blob, metrics = evaluate(model, recipe, frames, hashes)
    report.update(
        vis_frames=len(frames),
        metrics=metrics,
        vis_sha256=bundle.digest(blob),
        vis_seconds=time.monotonic() - started,
    )
    bundle._write(work / "vis.bin", blob)
    if stage == 5:
        report.update(unshared_frames=520, unshared=inputs.score_unshared(frames, blob))
        save(
            work / "progress.json",
            {"phase": "native", "step": steps, "steps": steps, "updated": now()},
        )
        blob, metrics, timing = native(model, recipe, kit)
        report.update(
            native=metrics, native_timing=timing, native_sha256=bundle.digest(blob)
        )
        bundle._write(work / "native.bin", blob)
    return report


def probe(app, work, device):
    """Exercise the actual parent, optimizer recovery, folded filters, codec, decoder and NMS."""
    _, parent, recipes = load_app(app)
    hashes, frames = {}, []
    side = 512 if str(device).startswith("cuda") else 128
    for i in range(2):
        rgb = np.random.default_rng(i).integers(0, 256, (368, 512, 3), dtype=np.uint8)
        path = work / f"{i}.png"
        with Image.fromarray(rgb) as image:
            image.save(path)
        row = data17.Frame(
            str(i),
            path,
            ((70, 60, 16, 24, 1, 1, 0, 0),),
            ((1, (70, 60, 86, 84)),),
            (),
            (),
        )
        frames.append(row)
        hashes[row.name] = sha(path)
    config = {
        "branch": "axial",
        "side": side,
        "sampling": "tiny",
        "lr": 0.00036,
        "trunk": 0.28,
        "diou": True,
    }
    identity = {"job": {"steps": 2, "seed": 42, "config": config}}
    training.fit(
        parent, work, identity, frames, hashes, device, interval=1, probe_pause=True
    )
    result, report = training.fit(
        parent, work, identity, frames, hashes, device, interval=1
    )
    if report["resume_step"] != 1:
        raise ValueError("Missing optimizer recovery")
    payload = transport.encode(result, recipes, bundle.SOURCE)
    same = transport.extract(payload, "fast", False)
    model = build(same).eval().to(device, memory_format=torch.channels_last)
    blob, _ = evaluate(model, same["recipe"], frames, hashes)
    if len(blob) <= 4 or report["parameters"] != bundle.PARAMS["plain"]:
        raise ValueError("Bad inference preflight")
    return {
        "loss": report["history"][-1]["loss"],
        "parameters": report["parameters"],
        "resumed": True,
    }
