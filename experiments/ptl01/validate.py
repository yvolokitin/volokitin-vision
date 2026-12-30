"""One val2017 pass of frozen weights in FP32 through the bit-exact slim graph.

usage: python -m experiments.ptl01.validate DEVICE NAME=weights.pt ...    Caches NAME-val2017-f32.npy, then scores NMS and vote.
"""
import sys
import time

import numpy as np
import torch

from . import fast, lab

if __name__ == "__main__":
    device = sys.argv[1]
    for item in sys.argv[2:]:
        name, file = item.split("=")
        path = lab.CACHE / f"{name}-val2017-f32.npy"
        t = time.time()
        if not path.exists():
            model = fast.convert(torch.load(lab.DATA / file, map_location="cpu", weights_only=True), slim=True)
            tops = fast.proposals(fast.compiled(model, device, "f32"), "val2017")
            np.save(path, tops)
        tops = np.load(path)
        for post in (lab.suppress, lab.vote):
            m, _ = lab.evaluate(lab.detections(tops, "val2017", post=post), "val2017")
            lab.record("V", split="val2017", case=name, post=post.__name__, device=device, precision="f32",
                       seconds=round(time.time() - t), metrics=m)
