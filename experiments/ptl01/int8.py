"""INT8 version of the graph with in-graph selection and the finite stem.

python -m experiments.ptl01.int8 make WEIGHTS.pt NAME [full|heads]
python -m experiments.ptl01.int8 run NAME DEVICE [f32]       AP on both holdout halves, NMS and vote

Calibration uses the first 300 `bn` images, all from the training pool. `heads` keeps the
last convolution of every head in floating point.
"""

import sys
import time

import numpy as np
import openvino as ov
import torch

from . import fast, lab
from .splits import split

IR = lab.DATA / "ir"


def make(file, name, scope="full"):
    import nncf

    model = fast.convert(torch.load(file, map_location="cpu", weights_only=True), slim=True)
    ov.save_model(model, IR / f"{name}-f32.xml", compress_to_fp16=False)
    images, sizes, _ = lab.inputs("bn")

    def feed(i):
        return {0: np.ascontiguousarray(images[i : i + 1]), 1: sizes[i : i + 1, :2].astype(np.float32)}

    ignored = None
    if scope == "heads":
        last = [op.get_friendly_name() for op in model.get_ordered_ops() if op.get_type_name() == "Convolution"
                and op.get_output_shape(0)[1] in (68, 80) and op.input_value(1).get_shape()[2:] == [1, 1]]
        if len(last) != 8:
            raise ValueError(f"Expected eight output convolutions, found {last}")
        ignored = nncf.IgnoredScope(names=last)
    t = time.time()
    small = nncf.quantize(model, nncf.Dataset(range(300), feed), preset=nncf.QuantizationPreset.MIXED,
                          subset_size=300, fast_bias_correction=True, ignored_scope=ignored)
    ov.save_model(small, IR / f"{name}-int8.xml", compress_to_fp16=False)
    size = [(IR / f"{name}-{k}.bin").stat().st_size for k in ("f32", "int8")]
    print("quantized in", round(time.time() - t), "s, bytes", size, flush=True)


def run(name, device, kind="int8"):
    program = fast.compiled(fast.CORE.read_model(IR / f"{name}-{kind}.xml"), device, "f32" if device == "CPU" else "f16")
    t = time.time()
    tops = fast.proposals(program, "holdout")
    rate = round(2500 / (time.time() - t), 1)
    np.save(lab.CACHE / f"{name}-{kind}-{device}-holdout.npy", tops)
    for post in (lab.suppress, lab.vote):
        rows = lab.detections(tops, "holdout", post=post)
        for ids, part in ((None, "holdout"), (split("search"), "search"), (split("check"), "check")):
            m, _ = lab.evaluate(rows, "holdout", ids)
            lab.record("int8", split=part, case=name, device=device, precision=kind, post=post.__name__, rate=rate, metrics=m)


if __name__ == "__main__":
    {"make": make, "run": run}[sys.argv[1]](*sys.argv[2:])
