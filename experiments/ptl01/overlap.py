"""Near copies between the unlabeled images and every image used for scoring.

python -m experiments.ptl01.overlap COUNT

Each image becomes a 16 x 16 difference hash and a 32 x 32 gray thumbnail. A pair is a
near copy when at most 60 of 256 bits differ and the thumbnails correlate above 0.95, in
either horizontal orientation. The matching unlabeled images are listed for exclusion.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from . import lab
from .splits import image_path, split


def small(job):
    with Image.open(image_path(*job)) as im:
        im.draft("L", (128, 128))
        g = im.convert("L")
    a = np.asarray(g.resize((17, 16), Image.Resampling.BOX), np.int16)
    t = np.asarray(g.resize((32, 32), Image.Resampling.BOX), np.float32)
    t = (t - t.mean()) / max(float(t.std()), 1e-3)
    return np.packbits(a[:, 1:] > a[:, :-1]), np.packbits(a[:, ::-1][:, 1:] > a[:, ::-1][:, :-1]), t.ravel() / 32


def near(fresh, known):
    """Pairs [fresh id, known list, known id, differing bits, correlation]. Items are (list, id)."""

    def tables(jobs):
        with ThreadPoolExecutor(12) as pool:
            return [np.stack(a) for a in zip(*pool.map(small, jobs), strict=True)]

    a, _, at = tables(fresh)
    b, flip, bt = tables(known)
    flat = bt.reshape(-1, 32, 32)[:, :, ::-1].reshape(len(bt), -1)
    found = []
    for i in range(0, len(a), 256):
        for bits, thumbs in ((b, bt), (flip, flat)):
            far = np.bitwise_count(a[i : i + 256, None] ^ bits[None]).sum(-1, dtype=np.int32)
            for u, v in zip(*np.nonzero(far <= 60), strict=True):
                r = float(at[i + u] @ thumbs[v])
                if r > 0.95:
                    found.append([int(fresh[i + u][1]), *known[v], int(far[u, v]), round(r, 4)])
    return found


if __name__ == "__main__":
    fresh = [("extra", k) for k in split("extra")[: int(sys.argv[1])]]
    found = near(fresh, [(name, k) for name in ("val2017", "holdout") for k in split(name)])
    (lab.CACHE / "overlap.json").write_text(json.dumps(dict(count=len(fresh), pairs=found)))
    print(len(fresh), "unlabeled images,", len(found), "near copies of scored images")
    print(*found[:20], sep="\n")
