"""Online cost check on a predefined sample with actual conditional inference."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import time

from PIL import Image
import torch

from volokitin_vision import load_model
from volokitin_vision.tiling import grid
from . import baselines18, budget27, detail09, transfer25, vote_adapter
from .transfer09 import sha
from .vision17 import write


METHODS = ("grid640", "grid1024", "full", "priority-4")


def request(image, base, head, key):
    adapter = base.adapter
    adapter.synchronize()
    start = time.perf_counter()
    if key.startswith("grid"):
        result = base.predict(image, mode="tiled", classes=["person"], score=0.,
                              tile_size=1024, overlap=192, batch_size=4, input_size=int(key[4:]))
        if result.stats["retries"]:
            raise ValueError("Unexpected baseline retry")
        chosen, calls, rows = [], len(result.stats["windows"]), result.detections[:500]
    elif key == "full":
        windows = grid(*image.size, 1024, 192)
        arrays = (transfer25.propose(image.crop(w), adapter, "rf") for w in windows)
        rows = transfer25.resolve(arrays, windows, {"full": head}, only_head=True)["full"]
        chosen = list(range(len(windows)))
        calls = 5*len(windows)
    elif key == "priority-4":
        rows, chosen, calls = budget27.online(image, adapter, head[0], 4)
    else:
        raise ValueError("Unknown budget")
    adapter.synchronize()
    ms = (time.perf_counter()-start)*1000
    return dict(method=key, ms=ms, inputs=calls, chosen=chosen, detections=[asdict(d) for d in rows])


def run(root, weights, checkpoint, replay, output, device):
    base = load_model(device=device, weights=weights)
    head = vote_adapter.load_head(checkpoint)
    if base.adapter.weights_sha256 != baselines18.WEIGHTS["rf"] or head[1]["seed"] != 42:
        raise ValueError("Wrong model configuration")
    randomizer = random.Random(270042)
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        timings = {k: [] for k in METHODS}
        actual, expected = {}, {}
        file = output/f"{domain}.jsonl"
        with file.open("x") as stream, (replay/f"{domain}.jsonl").open() as reference:
            for i, frame in enumerate(data.valid[:4]):
                image = Image.fromarray(detail09._pixels(frame))
                old = json.loads(next(reference))
                if old["image_id"] != frame.image_id:
                    raise ValueError("Unexpected sample")
                if not i:
                    for key in METHODS:
                        request(image, base, head, key)
                for key in randomizer.sample(METHODS, len(METHODS)):
                    row = request(image, base, head, key)
                    timings[key].append(row["ms"])
                    if key in ("full", "priority-4"):
                        control = old["routes"][key]
                        if control["inputs"] != row["inputs"]:
                            raise ValueError("Changed input count")
                        row["same_selection"] = control["chosen"] == row["chosen"]
                        row["exact_predictions"] = (control["detections"] ==
                                                    json.loads(json.dumps(row["detections"])))
                        expected.setdefault(key, {})[frame.image_id] = [
                            baselines18._detection(t) for t in control["detections"]]
                    actual.setdefault(key, {})[frame.image_id] = [
                        baselines18._detection(t) for t in row["detections"]]
                    print(json.dumps(dict(**row, image_id=frame.image_id, pixel_sha256=frame.pixel_sha256),
                                     separators=(",", ":"), allow_nan=False), file=stream)
                    print(domain, frame.image_id, key, round(row["ms"]), row["inputs"], flush=True)
        summary[domain] = dict(predictions=sha(file),
                               median_ms={k: statistics.median(v) for k, v in timings.items()},
                               live={k: baselines18.summarize(data.valid[:4], v, data.categories)
                                     for k, v in actual.items()},
                               replay={k: baselines18.summarize(data.valid[:4], v, data.categories)
                                       for k, v in expected.items()})
    write(output/"timing.json", dict(device=base.adapter.device, version=base.adapter.version,
                                     weights=base.adapter.weights_sha256, checkpoint=sha(checkpoint),
                                     torch=str(torch.__version__), results=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "checkpoint", "replay", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--device", default="mps")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
