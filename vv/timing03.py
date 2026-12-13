"""Paired warm latencies. Everything from decoded RGB to final scores is timed."""
from collections import defaultdict
import json
from time import perf_counter

import numpy as np
from PIL import Image

from .capture03 import IMAGES
from .compare import predict
from .dynamic import supported
from .seams import filter_seams
from .selector import heatmap
from .study03 import write_csv
from .windows03 import selector_for, propose, support_rule


def detect(model, nets, image, key, threshold):
    """The live inference path never accepts GT, cached maps, crops or detections."""
    sel = selector_for(key)
    heat = heatmap(nets[sel], image) if sel else None
    side, origins = propose(key, *image.size, heat)
    ratio, gate = support_rule(key)
    preds, _ = predict(model, image, 3, float(threshold * ratio), side, origins=origins)
    preds = filter_seams(preds, origins, side, *image.size)
    if gate is not None:
        preds = supported(preds, heat, *image.size, threshold, gate)
    return preds, side, origins


def paired(model, nets, sync, image, keys, thresholds):
    for key in keys:
        sync()
        start = perf_counter()
        predictions, side, origins = detect(model, nets, image, key, thresholds[key])
        sync()
        duration = perf_counter() - start
        yield key, duration, predictions, side, origins


def verify(name, key, ref, predictions, side, origins):
    expected = np.asarray(ref["detections"], dtype=float).reshape(-1,6)[:, :5]
    if (side != ref["tile"] or not np.array_equal(origins, ref["origins"])
            or predictions.shape != expected.shape
            or not np.allclose(predictions, expected, rtol=0, atol=1e-4)):
        raise ValueError(f"{name} / {key} live output differs from the pre-threshold replay")


def benchmark(runtime, lock, frames, validation, run):
    config, thresholds = lock["config"], lock["thresholds"]
    keys = list(config["methods"])
    for i in range(config["warmup_frames"]):
        with Image.open(IMAGES / validation[i % len(validation)]["file_name"]) as photo:
            list(paired(*runtime, photo.convert("RGB"), keys, thresholds))
    ordered = np.random.default_rng(config["seed"]).permutation(len(frames))
    observations = []
    with (run / "timings.jsonl").open("x", encoding="utf-8") as trace:
        for index, j in enumerate(ordered):
            frame = frames[j]
            name = frame["file_name"]
            with Image.open(IMAGES / name) as photo:
                rgb = photo.convert("RGB")
            seen = defaultdict(list)
            for rep in range(config["repeats"]):
                offset = (index + rep) % len(keys)
                order = keys[offset:] + keys[:offset]
                if (index//len(keys) + rep) % 2:
                    order.reverse()
                for pos, event in enumerate(paired(*runtime, rgb, order, thresholds)):
                    key, seconds, predictions, side, origins = event
                    verify(name, key, frame["results"][key], predictions, side, origins)
                    seen[key].append(seconds)
                    row = dict(id=frame["id"], method=key, repeat=rep, position=pos,
                               ms=seconds*1000, windows=len(origins))
                    observations.append(row)
                    trace.write(json.dumps(row)+"\n")
            trace.flush()
            for key, times in seen.items():
                frame["results"][key]["seconds"] = float(np.mean(times))
            if index % 5 == 0:
                print(f"Timing {index+1}/{len(frames)} · {name}", flush=True)
    write_csv(run / "timings.csv", observations)


def summary(methods, frames, config, run):
    stats = []
    for key, method in methods.items():
        seconds = np.array([frame["results"][key]["seconds"] for frame in frames])
        calls = [len(f["results"][key]["origins"]) for f in frames]
        method["evaluation"].update(mean_ms=seconds.mean()*1000, median_ms=np.median(seconds)*1000,
                                    p95_ms=np.percentile(seconds,95)*1000, fps=1/seconds.mean(),
                                    calls=float(np.mean(calls)))
    grid = methods["grid"]["evaluation"]
    for key, method in methods.items():
        ev = method["evaluation"]
        ev.update(speedup=grid["mean_ms"]/ev["mean_ms"], delta_pp=(ev["recall"]-grid["recall"])*100,
                  precision_delta_pp=(ev["precision"]-grid["precision"])*100)
        ev["meets_goal"] = bool(ev["speedup"] >= config["min_speedup"] and
                                ev["delta_pp"] >= -config["max_recall_loss_pp"] and
                                abs(ev["precision_delta_pp"]) <= config["precision_tolerance_pp"])
        stats.append(dict(method=key, threshold=method["threshold"],
                          val_precision=method["validation"]["precision"], val_recall=method["validation"]["recall"],
                          **ev))
    write_csv(run / "summary.csv", stats)
