"""Equal average of finished weights, the step that helped most often in this series.

usage: python -m experiments.ptl01.soup OUT.pt A.pt B.pt ...      one input only unpacks its weights

All inputs must continue one starting point with frozen BatchNorm statistics. Weights with
other statistics are refused, because their average would need a refresh first.
Weights with other tensor shapes are refused too.
"""
import sys
from pathlib import Path

import torch

from . import lab


def blend(files):
    states = [lab.state(f) for f in files]
    for f, s in zip(files, states, strict=True):
        if s.keys() != states[0].keys() or any(s[k].shape != v.shape for k, v in states[0].items()):
            raise ValueError(f"Other tensors in {f}")
        if any(not torch.equal(s[k], v) for k, v in states[0].items() if "running_" in k and k in s):
            raise ValueError(f"Other BatchNorm statistics in {f}")
    out = lab.mix(dict.fromkeys(map(str, files), 1))
    if not all(torch.isfinite(v).all() for v in out.values()):
        raise ValueError("Nonfinite weights")
    return out


if __name__ == "__main__":
    out, *files = sys.argv[1:]
    if not files or Path(out).exists() or len(set(files)) != len(files):
        raise SystemExit("Expected a new output file and different inputs")
    torch.save(blend(files), out)
    print("saved", out, "from", len(files), "files")
