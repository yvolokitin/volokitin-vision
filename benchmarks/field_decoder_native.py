"""Compare the released Wide-Rank stream with Edge on the 81 Pilot 31 frames.

Collect at score zero for AP. Merge all 80 classes, apply the same global
500-box cap and only then select person. The fixed counts use score > 0.25
and IoU >= 0.50 on the serialized Pilot 31 boxes in both arms.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from volokitin_vision.export import write_json

from . import evidence31, field_decoder_bundle
from . import field32_pool as pool
from . import field_decoder_tiled as tiled
from .field32_bootstrap import require, sha
from .field_decoder_speed import EDGE, PARENT, ZIP_HEADS
from .protocol import top_k

WIDE_PREDICTIONS = "ddec3ec8d0182ba83d22940e1ba36ebcb9c919bce39d550689fe338741e81e67"
CHECKPOINT = next(k for k, v in ZIP_HEADS.items() if v == EDGE)
COUNTS = {"native8": (4, 192), "uav": (32, 407), "sea": (45, 172), "all": (81, 771)}
BATCH = 8


def people(boxes):
    """Apply the historical COCO-80 cap before the class filter."""
    return [
        d
        for d in top_k(boxes, evidence31.LIMIT)
        if (d.category_id, d.name) == (1, "person")
    ]


def scores(datasets, raw):
    decoded = evidence31.unpack(datasets, raw)
    output = {}
    for part, expected in COUNTS.items():
        frames = {
            (d, f.image_id): f
            for d, ds in datasets.items()
            if part in ("all", d)
            for f in ds.valid
        }
        truth = {k: f.boxes for k, f in frames.items()}
        pred = {(d, k): decoded[d][k] for d, k in frames}
        n = sum(map(len, truth.values()))
        require((len(frames), n) == expected, "Wrong Pilot 31 cohort")
        q = pool.average_precision(
            truth, pred, datasets["native8"].categories, max_detections=evidence31.LIMIT
        )
        ap = pool.weighted_ap(
            pool.prepare(frames, pred, {k: 0 for k in frames}),
            np.ones(1, int),
            np.array([n]),
        )
        require(
            abs(float(ap.mean()) - q["ap"]) < 1e-10,
            "Disagreement between AP implementations",
        )
        fixed = pool.counts([pool.events(f, pred[k]) for k, f in frames.items()], 0.25)
        output[part] = {
            "images": len(frames),
            "gt": n,
            "ap": float(ap.mean() * 100),
            "ap50": float(ap[0] * 100),
            "ap75": float(ap[5] * 100),
            "fixed": fixed,
        }
    return output


def infer(model, frame, detail_size=tiled.CORE):
    result = tiled.predict(
        model,
        frame.path,
        score=0.0,
        checkpoint_sha256=CHECKPOINT,
        batch_size=BATCH,
        detail_size=detail_size,
    )
    stats = result.stats
    count = len(stats["windows"])
    require(
        (result.width, result.height) == (frame.width, frame.height)
        and stats["weights_sha256"] == CHECKPOINT
        and stats["score"] == 0.0
        and not stats["retries"]
        and stats["calls"] == (count + BATCH - 1) // BATCH
        and not any(stats["dropped"].values())
        and stats["batch_sizes"]
        == [min(BATCH, count - i) for i in range(0, count, BATCH)],
        "Unexpected tiled prediction",
    )
    selected = people(result.detections)
    strong = [d for d in result.detections if d.score > 0.25]
    return selected, {
        "image_id": frame.image_id,
        "size": [frame.width, frame.height],
        "pixel_sha256": frame.pixel_sha256,
        "views": count,
        "calls": stats["calls"],
        "before_cap": len(result.detections),
        "all_above_threshold": len(strong),
        "people": len(selected),
        "people_above_threshold": sum(d.score > 0.25 for d in selected),
        "timings_ms": stats["timings_ms"],
    }


def measure(data, checkpoint, reference, output, device, detail_size=tiled.CORE):
    require(sha(checkpoint) == CHECKPOINT, "Unexpected Edge archive")
    baseline = reference.read_bytes()
    require(
        hashlib.sha256(baseline).hexdigest() == WIDE_PREDICTIONS,
        "Unexpected Wide-Rank predictions",
    )
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "candidate": "edge-mean",
        "checkpoint_sha256": CHECKPOINT,
        "parent_sha256": PARENT,
        "reference_predictions_sha256": WIDE_PREDICTIONS,
        "device": device,
        "batch_size": BATCH,
        "score_exclusive": 0.25,
        "iou": 0.5,
        "cap_before_person": evidence31.LIMIT,
        "tile": detail_size,
        "overlap": tiled.OVERLAPS[detail_size],
        "margin": tiled.MARGIN,
        "detail_limit": tiled.OVERLAPS[detail_size] - 2 * tiled.MARGIN,
        "cohorts": evidence31.baselines18.COHORTS,
        "torch": str(torch.__version__),
    }
    write_json(output / "plan.json", plan)
    datasets = evidence31.cohorts(data)
    original = scores(datasets, baseline)
    write_json(output / "wide-rank.json", original)
    print(
        "Wide-Rank replay",
        [(k, v["fixed"]["tp"], v["fixed"]["fp"]) for k, v in original.items()],
        flush=True,
    )
    model = field_decoder_bundle.load(checkpoint, device)
    require(
        model.meta["head"] == EDGE
        and model.meta["parent"] == PARENT
        and model.mode == "joint"
        and model.head.rule == "mean"
        and model.params == 9987081,
        "Wrong Edge model",
    )
    predictions = {}
    details = {}
    for domain, ds in datasets.items():
        dest = predictions[domain] = {}
        rows = details[domain] = []
        for f in ds.valid:
            boxes, info = infer(model, f, detail_size)
            dest[f.image_id] = boxes
            rows.append(info)
            print(
                domain,
                f.image_id,
                info["views"],
                info["people_above_threshold"],
                round(info["timings_ms"]["total"]),
                flush=True,
            )
    raw = evidence31.pack(datasets, predictions)
    path = output / "predictions.bin"
    with path.open("xb") as file:
        file.write(raw)
    require(
        sha(checkpoint) == CHECKPOINT and sha(reference) == WIDE_PREDICTIONS,
        "Inputs changed",
    )
    result = scores(datasets, path.read_bytes())
    summary = {
        **plan,
        "parameters": model.params,
        "candidate_scores": result,
        "reference_scores": original,
        "predictions_sha256": sha(path),
        "frames": details,
    }
    write_json(output / "report.json", summary)
    for k, item in result.items():
        q = item["fixed"]
        print("Edge", k, item["ap"], q["tp"], q["fp"], q["fn"])


def paired(datasets, reference, candidate):
    """Same paired group resampling as field32_pool, stratified by domain."""
    frames = {(d, f.image_id): f for d, group in datasets.items() for f in group.valid}
    groups = {k: (k[0], str(dict(f.groups)["group_id"])) for k, f in frames.items()}
    strata = [sorted({g for g in groups.values() if g[0] == d}) for d in datasets]
    sizes = list(map(len, strata))
    require(sizes == [2, 2, 15], "Unexpected Pilot 31 groups")
    names = [g for subset in strata for g in subset]
    ids = {k: names.index(group) for k, group in groups.items()}
    totals = np.zeros(len(names), int)
    for key, f in frames.items():
        totals[ids[key]] += len(f.boxes)
    draws = pool.resample(sizes)
    values = []
    for raw in (reference, candidate):
        boxes = evidence31.unpack(datasets, raw)
        pred = {(d, k): boxes[d][k] for d, k in frames}
        ranked = pool.prepare(frames, pred, ids)
        values.append(
            np.array([pool.weighted_ap(ranked, w, totals).mean() * 100 for w in draws])
        )
    delta = values[1] - values[0]
    return {
        "seed": pool.SEED,
        "draws": pool.DRAWS,
        "groups": names,
        "totals": totals.tolist(),
        "delta_ap": float(delta[0]),
        "leave_one_group_out": delta[1 : 1 + len(names)].tolist(),
        "interval95": np.quantile(delta[1 + len(names) :], [0.025, 0.975]).tolist(),
    }


def replay(data, reference, predictions, output):
    """Replay stored person detections without loading a model or using a GPU."""
    base = reference.read_bytes()
    require(
        hashlib.sha256(base).hexdigest() == WIDE_PREDICTIONS, "Wrong Wide-Rank stream"
    )
    raw = predictions.read_bytes()
    datasets = evidence31.cohorts(data)
    result = {}
    for name, payload in (("wide-rank", base), ("edge-mean", raw)):
        report = scores(datasets, payload)
        canonical = evidence31.summarize(datasets, payload)
        for key, value in canonical.items():
            require(
                abs(report[key]["ap"] - value["ap"] * 100) < 1e-10
                and all(
                    report[key]["fixed"][k] == value["fixed"][k]
                    for k in ("tp", "fp", "fn")
                ),
                "Pilot 31 replay disagrees",
            )
        result[name] = {"sha256": hashlib.sha256(payload).hexdigest(), "scores": report}
    stats = paired(datasets, base, raw)
    delta = (
        result["edge-mean"]["scores"]["all"]["ap"]
        - result["wide-rank"]["scores"]["all"]["ap"]
    )
    require(abs(delta - stats["delta_ap"]) < 1e-10, "Inconsistent group resampling")
    write_json(output, {**result, "paired": stats})
    print(stats)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "reference", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--checkpoint", type=Path)
    action.add_argument("--predictions", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="mps")
    parser.add_argument(
        "--detail-size", choices=tuple(tiled.OVERLAPS), type=int, default=tiled.CORE
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if args.predictions:
        replay(args.data, args.reference, args.predictions, args.output)
    else:
        measure(
            args.data,
            args.checkpoint,
            args.reference,
            args.output,
            args.device,
            args.detail_size,
        )


if __name__ == "__main__":
    main()
