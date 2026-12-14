"""Reproduce the Pilot 12 scale ladder for paired Pilot 13 checkpoints on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
from PIL import __version__ as pillow_version

from . import compare12 as c, phase12 as p, sources12


METHODS = ("control", "consistent")
WARN = 1e-4
LIMIT = 1e-3


def stride_error(raw):
    """Compare corresponding cells in the (0,0) and (4,4) crops, including both side controls."""
    if (raw.ndim != 7 or raw.shape[1:] != (len(p.VIEWS), len(p.POSITIONS), len(p.SHIFTS), 3, 3, 5)
            or raw.dtype != np.float32 or not np.isfinite(raw).all()):
        raise ValueError("Invalid local logits")
    delta = float(np.abs(raw[:, :, 0]-raw[:, :, -1]).max())
    if delta > LIMIT:
        raise ValueError(f"Full-cell displacement changed logits by {delta:g}")
    if delta > WARN:
        warnings.warn(f"Full-cell displacement changed logits by {delta:g}", RuntimeWarning, stacklevel=2)
    return delta


def paired_metrics(raw, records, hits):
    """Compute one observation per track and scale over all 120 distinct phase pairs.

    Both phases must pass the original best-score match for pair_hit. Dispersion
    uses the central cell unconditionally. The decoder already removes the known
    phase displacement. Average absolute differences across the two axes and
    across pairs, then undo the view's scale separately for each source track.
    """
    logits, boxes = c.decode(raw)
    central = boxes[..., 0, 4, :]
    score = 1/(1+np.exp(-np.clip(logits[..., 0, 4], -700., 700.)))
    n = len(p.PHASES)
    if hits.shape != score.shape or hits.dtype != bool or len(records) != len(raw):
        raise ValueError("Expected one hit flag per track, view and phase")
    k = hits.sum(axis=2)
    left, right = np.triu_indices(n, k=1)
    delta = np.abs(central[:, :, left]-central[:, :, right])
    center = delta[..., :2].mean(axis=(2, 3))
    size = delta[..., 2:].mean(axis=(2, 3))
    source_height = np.array([r["h"] for r in records], dtype=float)
    inverse = source_height[:, None] / np.array([*p.HEIGHTS, 16])
    return dict(pair_hit=k*(k-1)/(n*(n-1)), center_l1_px=center*inverse, size_l1_px=size*inverse,
                center_l1_input_px=center, size_l1_input_px=size,
                score_l1=np.abs(score[:, :, left]-score[:, :, right]).mean(axis=2))


def track_rows(method, seed, records, hits, paired):
    for i, record in enumerate(records):
        keys = {k: record[k] for k in ("group", "sequence", "track", "frame", "annotation")}
        for j, view in enumerate(p.VIEWS):
            yield dict(method=method, seed=seed, **keys, view=view, hits=int(hits[i, j].sum()),
                       **{name: float(values[i, j]) for name, values in paired.items()})


def summarize(method, seed, records, measures, paired):
    for row in c.summarize(seed, records, measures):
        j = p.VIEWS.index(row["view"])
        keep = np.array([row["group"] in ("all", r["group"]) for r in records])
        yield dict(method=method, **row, **{k: float(v[keep, j].mean()) for k, v in paired.items()})


def infer(model, views):
    """One forward per view with the exact Pilot 12 batch order."""
    import torch

    if model.training or tuple(model.anchor) != (8., 16.) or model.variant != "detail":
        raise ValueError("Expected the frozen detail architecture")
    values = np.empty((*views.shape[:2], len(p.POSITIONS), len(p.SHIFTS), 3, 3, 5), np.float32)
    with torch.inference_mode():
        for i, track in enumerate(views):
            for j, raster in enumerate(track):
                batch = torch.from_numpy(p.crops(raster)).permute(0, 3, 1, 2)
                values[i, j] = p.neighborhoods(model(batch))
    return values


def validate_pair(seed, control, consistent):
    """A treatment comparison requires the exact same initial state and batch stream."""
    for spec, method, weight in ((control, "control", 0), (consistent, "consistent", .25)):
        if (spec["method"] != method or spec["weight"] != weight or spec["seed"] != seed
                or spec["steps"] != 3000 or tuple(spec["anchor"]) != (8., 16.)):
            raise ValueError(f"Unexpected Pilot 13 trial for {method}-{seed}")
    if any(control[k] != consistent[k] for k in ("initial_sha256", "batches_sha256", "train_sha256", "torch")):
        raise ValueError("Unpaired training runs")
    if control["final_sha256"] == consistent["final_sha256"]:
        raise ValueError("Both runs produced identical weights")


def save_run(folder, spec, records, raw):
    method, seed = spec["method"], spec["seed"]
    name = f"{method}-{seed}"
    delta = stride_error(raw)
    measures = c.measure(raw, records)
    paired = paired_metrics(raw, records, measures["hit"])
    trials = folder/f"trials-{name}.csv"
    tracks = folder/f"tracks-{name}.csv"
    values = folder/f"raw-{name}.npy"
    np.save(values, raw, allow_pickle=False)
    p.write_table(trials, (dict(method=method, **row) for row in c.details(seed, records, measures)))
    p.write_table(tracks, track_rows(method, seed, records, measures["hit"], paired))
    run = dict(seed=seed, method=method, checkpoint_sha256=spec["checkpoint_sha256"],
               final_sha256=spec["final_sha256"], stride_error=delta, stride_warning=delta > WARN,
               raw_sha256=p.sha(values), trials_sha256=p.sha(trials), tracks_sha256=p.sha(tracks))
    return run, list(summarize(method, seed, records, measures, paired))


def collect(dataset, masks, models, folder):
    import torch

    from . import train13
    from volokitin_vision.datasets.coco import _load_split

    records = list(sources12.select(dataset, masks))
    p.write_table(folder/"sources.csv", records)
    if p.sha(folder/"sources.csv") != p.SOURCES:
        raise ValueError("Unexpected validation tracks")
    views = p.contexts(dataset, records)
    if hashlib.sha256(views).hexdigest() != c.PIXELS:
        raise ValueError("Raster digest differs from Pilot 12")
    _, train = _load_split((dataset/"train").resolve(strict=True))
    runs, rows = [], []
    for seed in p.SEEDS:
        pair = [train13.restore(models/f"{method}-{seed}", train) for method in METHODS]
        validate_pair(seed, pair[0][1], pair[1][1])
        for model, spec in pair:
            run, summary = save_run(folder, spec, records, infer(model, views))
            runs.append(run)
            rows.extend(summary)
            print(f"{spec['method']}-{seed} · max stride error {run['stride_error']:g}", flush=True)
    p.write_table(folder/"metrics.csv", rows)
    manifest = dict(format="vv-local13/1", sources_sha256=p.SOURCES, pixels_sha256=c.PIXELS,
                    metrics_sha256=p.sha(folder/"metrics.csv"), views=p.VIEWS, positions=p.POSITIONS,
                    shifts=p.SHIFTS, stride_warning_limit=WARN, stride_failure_limit=LIMIT, device="cpu",
                    torch=str(torch.__version__), numpy=np.__version__, pillow=p.pillow_version, runs=runs)
    (folder/"manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "masks", "models", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    p.new_folder(args.output, collect, args.dataset, args.masks, args.models)


if __name__ == "__main__":
    main()
