"""INT8 version of the graph with in-graph selection and the finite stem.

python -m experiments.ptl01.int8 make WEIGHTS.pt NAME [PREFIX,PREFIX]
python -m experiments.ptl01.int8 run NAME DEVICE [f32]       AP on both holdout halves, NMS and vote

Calibration uses the first 300 `bn` images, all from the training pool. Modules whose names start
with a PREFIX stay in floating point. Which module causes the error depends on the weights, not only on
the network: keeping `project.3` in FP32 halved it for one later set of weights and did nothing for v0.4.0.
"""

import sys
import time

import numpy as np
import openvino as ov
import torch

from . import fast, lab
from .splits import split

IR = lab.DATA / "ir"


def layers(model, state):
    """Names of the weighted operations of every module. BatchNorm fusion scales channels, so compare their directions."""

    def constant(node):
        while node.get_type_name() != "Constant":
            node = node.input_value(0).get_node()
        return np.array(node.get_data(), np.float32)

    def rows(w, n):
        w = w.reshape(n, -1)
        return w / np.linalg.norm(w, axis=1, keepdims=True).clip(1e-12)

    kinds = (torch.nn.Conv2d, torch.nn.Linear)
    left = {k: m.weight.numpy() for k, m in lab.network(state, "cpu").named_modules() if isinstance(m, kinds)}
    names = {}
    for op in model.get_ordered_ops():
        dense = op.get_type_name() == "MatMul" and op.input_value(1).get_node().get_type_name() in ("Constant", "Convert")
        if not dense and op.get_type_name() not in ("Convolution", "GroupConvolution"):
            continue
        w = constant(op.input_value(1).get_node())
        likeness, best = max((float(np.abs((rows(w, len(v)) * rows(v, len(v))).sum(1)).mean()), k) for k, v in left.items() if v.size == w.size)
        if likeness < 0.9:
            raise ValueError(f"No module for {op.get_friendly_name()}")
        names[best] = op.get_friendly_name()
        del left[best]
    if left:
        raise ValueError(f"Modules without an operation: {list(left)}")
    return names


def make(file, name, keep=""):
    import nncf

    state = lab.state(file)
    model = fast.convert(state, slim=True)
    ov.save_model(model, IR / f"{name}-f32.xml", compress_to_fp16=False)
    images, sizes, _ = lab.inputs("bn")

    def feed(i):
        return {0: np.ascontiguousarray(images[i : i + 1]), 1: sizes[i : i + 1, :2].astype(np.float32)}

    ignored = None
    if keep:
        chosen = [v for k, v in layers(model, state).items() if k.startswith(tuple(keep.split(",")))]
        if not chosen:
            raise ValueError(f"No module starts with {keep}")
        ignored = nncf.IgnoredScope(names=chosen)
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
