"""One FP32 pass of frozen weights over a scored list, then COCO scores with NMS and with the vote.

usage: python -m experiments.ptl01.validate ENGINE SPLIT NAME=weights.pt ... [--stretch]

ENGINE     GPU, CPU or NPU run the bit-exact slim graph in OpenVINO. `torch` uses CUDA, XPU or the CPU
           and also accepts the dense B2 network of E60
SPLIT      val2017 or holdout. File names are relative to VV_DATA
--stretch  the input shape of E60 instead of the one of v0.4.0, `torch` only

Caches NAME-SPLIT-f32.npy for `compare`, with NAME-SPLIT-f32.json beside it. The second file records the
weights, the image list, the graph, the code, the device and the versions. A cache made from anything else,
without this file, changed since it was written or of another shape is refused: give another NAME. `cached` in the log tells whether the network ran.
`network_s` is the time of that pass with decoding on the host, without conversion. It is no latency.
"""
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from . import lab


def digest(model):
    """SHA-256 of an OpenVINO graph with its weights."""
    import openvino as ov

    with tempfile.TemporaryDirectory() as folder:
        ov.serialize(model, f"{folder}/g.xml", f"{folder}/g.bin")
        return hashlib.sha256((Path(folder) / "g.xml").read_bytes() + (Path(folder) / "g.bin").read_bytes()).hexdigest()


def proposals(name, file, engine, part, shape):
    """Cached first 800 pairs of every image, whether they came from the cache, and the seconds of the pass."""
    path, note = (lab.CACHE / f"{name}-{part}-f32.{end}" for end in ("npy", "json"))
    model = None
    if engine != "torch":
        from . import fast

        model = fast.convert(lab.state(file), slim=True)
    key = lab.identity(file, part, shape, engine, "f32", "eager" if model is None else digest(model))
    if path.exists():
        old = json.loads(note.read_text()) if note.exists() else {}
        other = [k for k in key if old.get("key", {}).get(k) != key[k]]
        if other:
            raise SystemExit(f"{path.name} was made from something else ({', '.join(other)}). Give another NAME")
        if old.get("sha256") != lab.sha(path):
            raise SystemExit(f"{path.name} changed after it was written. Give another NAME")
        tops = np.load(path)
        if tops.ndim != 3 or tops.shape[1:] != (800, 6) or tops.shape[0] != key.get("images", tops.shape[0]):
            raise SystemExit(f"{path.name} has the shape {tops.shape}. Give another NAME")
        return tops, True, old["seconds"]
    if model is None:
        net = lab.network(lab.state(file))
        t = time.perf_counter()
        tops = lab.proposals(net, part, shape)
    else:
        program = fast.compiled(model, engine, "f32")
        t = time.perf_counter()
        tops = fast.proposals(program, part)
    seconds = round(time.perf_counter() - t, 1)
    np.save(path, tops)
    note.write_text(json.dumps(dict(key=key, seconds=seconds, sha256=lab.sha(path)), indent=1))
    return tops, False, seconds


if __name__ == "__main__":
    items = [v for v in sys.argv[1:] if v != "--stretch"]
    shape = "stretch" if "--stretch" in sys.argv else "letterbox"
    engine, part = items[:2]
    if part not in ("val2017", "holdout") or shape == "stretch" and engine != "torch":
        raise SystemExit(__doc__)
    for item in items[2:]:
        name, file = item.split("=")
        tops, cached, seconds = proposals(name, lab.DATA / file, engine, part, shape)
        for post in (lab.suppress, lab.vote):
            m, _ = lab.evaluate(lab.detections(tops, part, shape, post), part)
            lab.record("V", split=part, case=name, post=post.__name__, device=engine, precision="f32", geometry=shape,
                       cached=cached, network_s=seconds, metrics=m)
