"""One fixed person-only diagnostic on VisDrone DET val, excluding train prefixes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import data17, lab31
from . import rank32 as rank
from .rank32_adapter import Detector
from .rank32_cache import digest, rgb
from .rank32_patches import fast_cv2
from .rank32_select import metrics

VAL = "69387ab8bb5d72e1426ef5d8d90963b37e0304874b51a2c3b5fdc20b3c64d3ca"


def prefix(f):
    return f.name.split("_")[0]


def heldout(root):
    train = data17.read_split(root, "train")
    val = data17.read_split(root, "val")
    train_id, seen = lab31._identity(train)
    val_id, hashes = lab31._identity(val)
    if train_id != lab31.TRAIN_SHA256 or val_id != VAL:
        raise ValueError("Unexpected VisDrone inputs")
    seen_prefixes = set(map(prefix, train))
    seen_images = set(seen.values())
    for f in val:
        fingerprint = hashes[f.name]
        if prefix(f) not in seen_prefixes and fingerprint not in seen_images:
            yield f, fingerprint
            seen_images.add(fingerprint)


def paired(groups, base, full):
    """Paired bootstrap of the fixed-threshold micro-F1 difference across prefixes."""
    keys = sorted(set(groups))
    if len(keys) < 2 or len(groups) != len(base) or len(base) != len(full):
        raise ValueError("Expected paired counts from multiple prefixes")
    counts = np.zeros((len(keys), 2, 3), dtype=np.int64)
    for group, a, b in zip(groups, base, full, strict=True):
        if a[0] != b[0]:
            raise ValueError("Mismatched paired truth")
        counts[keys.index(group)] += np.asarray([a, b])
    rng = np.random.default_rng(20261214)
    draws = rng.integers(len(keys), size=(10000, len(keys)))
    gt, n, tp = counts[draws].sum(1).transpose(2, 1, 0)
    eligible = gt[0] > 0
    a, b = 2 * tp[:, eligible] / (gt[:, eligible] + n[:, eligible])
    return {
        "order": ["base", "full"],
        "fields": ["gt", "detections", "tp"],
        "groups": dict(zip(keys, counts.tolist(), strict=True)),
        "draws": len(a),
        "delta_f1_p025_p975": np.quantile(b - a, [0.025, 0.975]).tolist(),
    }


def evaluate(vis, checkpoint, output, threads=3):
    start = time.perf_counter()
    torch.set_num_threads(threads)
    if (cv2 := fast_cv2()) is not None:
        cv2.setNumThreads(1)
    detector = Detector(checkpoint)
    if detector.meta["job"] != rank.PRIMARY:
        raise ValueError("Expected the fixed Rank 32 primary model")
    output.mkdir(parents=True, exist_ok=False)
    frames, names, records = [], [], {}
    for i, (f, fingerprint) in enumerate(heldout(vis)):
        original, adjusted = detector.stages(rgb(f, fingerprint))
        # Deliberately use raw proposals. No score, box or suppression is a function of GT.
        gt = np.array([b for c, b in f.boxes if c in (1, 2)], np.float64).reshape(-1, 4)
        frames.append((gt, original, adjusted))
        names.append(prefix(f))
        path = output / (f.name + ".npz")
        np.savez(path, truth=gt, base=original, full=adjusted)
        records[path.name] = digest(path)
        if (i + 1) % 25 == 0:
            print(i + 1, round(time.perf_counter() - start, 3), flush=True)
    stats = {
        name: metrics(((r[0], r[i]) for r in frames), operating_point=0.25)
        for i, name in enumerate(("base", "full"), 1)
    }
    comparison = paired(names, *(stats[k].pop("gt_dets_tp") for k in ("base", "full")))
    summary = {
        "archive": digest(checkpoint),
        "train": lab31.TRAIN_SHA256,
        "val": VAL,
        "frames": len(frames),
        "prefixes": len(set(names)),
        "results": stats,
    }
    print(
        summary,
        comparison["delta_f1_p025_p975"],
        round(time.perf_counter() - start, 3),
        flush=True,
    )
    (output / "report.json").write_text(
        json.dumps(
            dict(**summary, paired=comparison, predictions=records),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("vis", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--threads", type=int, default=3)
    evaluate(**vars(parser.parse_args()))
