"""Paired image bootstrap between cached proposal files.

usage: python -m experiments.ptl01.compare SPLIT FILE_A:nms|vote FILE_B:nms|vote [...pairs]     SPLIT val2017|holdout|search|check

Append `:stretch` to a file that `validate` made with --stretch, for example Q2A-holdout-f32:vote:stretch.
Every pair uses 300 resamples. The suppression is named per file, there is no default.
"""
import sys

import numpy as np

from . import lab, stats
from .splits import split

if __name__ == "__main__":
    part = sys.argv[1]
    name = "val2017" if part == "val2017" else "holdout"
    done = {}

    def ev(item):
        if item not in done:
            file, post, *shape = item.split(":")
            rows = lab.detections(np.load(lab.CACHE / f"{file}.npy"), name, *shape, post=lab.vote if post == "vote" else lab.suppress)
            done[item] = lab.evaluate(rows, name, None if part in ("val2017", "holdout") else split(part))
        return done[item]

    for a, b in zip(sys.argv[2::2], sys.argv[3::2]):
        (m, x), (n, y) = ev(a), ev(b)
        r = stats.paired(x, y, draws=300, workers=4)
        lab.record("pair", split=part, first=a, second=b, ap=[round(m["AP"], 3), round(n["AP"], 3)],
                   small=[round(m["AP_S"], 3), round(n["AP_S"], 3)], ap75=[round(m["AP75"], 3), round(n["AP75"], 3)],
                   **{k: round(v, 3) for k, v in r.items()})
