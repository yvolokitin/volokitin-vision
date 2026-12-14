"""Recompute the Pilot 32 decisions and final metrics from a trusted checkout."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import tempfile
from datetime import datetime
from itertools import pairwise
from pathlib import Path

from tools import bundle32 as bundle
from tools.night09 import sha


def same(a, b):
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same(v, b[k]) for k, v in a.items())
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b))
        )
    if type(a) is float:
        return type(b) is float and math.isclose(a, b, abs_tol=1.0e-10, rel_tol=0.0)
    return type(a) is type(b) and a == b


def check_workers(receipt, rows):
    """Check software agreement, probe reports, resource allocation and stage barriers."""
    finish = datetime.fromisoformat(receipt["finished"])
    cards = {}
    seen = {}
    driver = None
    for run in receipt["runs"]:
        timestamp = datetime.fromisoformat(run["started"])
        if (
            not 1 <= len(run["cards"]) <= 4
            or timestamp > finish
            or len({c["uuid"] for c in run["cards"].values()}) != len(run["cards"])
        ):
            raise ValueError("Invalid run")
        for idx, card in run["cards"].items():
            env, probe = card["versions"], card["probe"]
            if (
                not idx.isdecimal()
                or not re.fullmatch("GPU-[0-9a-fA-F-]{36}", card["uuid"])
                or not card["driver"]
                or not re.fullmatch(r"\d+\.\d+", env["cuda"])
                or "+cpu" in env["torch"]
                or set(env)
                != {"cuda", "numpy", "pillow", "python", "torch", "torchvision"}
                or probe["parameters"] != bundle.PARAMETERS[48]
                or not 0 <= probe["loss"] < math.inf
            ):
                raise ValueError("Invalid preflight report")
            if driver and driver != card["driver"]:
                raise ValueError("Changed GPU driver")
            driver = card["driver"]
            if cards.setdefault(card["uuid"], env) != env:
                raise ValueError("Inconsistent device software versions")
            seen.setdefault(card["uuid"], timestamp)
    versions = None
    barrier = None
    for stage in range(4):
        intervals = {}
        for row in rows.values():
            if row["job"]["stage"] != stage:
                continue
            uid = row["uuid"]
            if (
                cards.get(uid) != row["versions"]
                or versions
                and versions != row["versions"]
            ):
                raise ValueError("Unexpected device or environment")
            versions = row["versions"]
            start, end = (
                datetime.fromisoformat(row[k]) for k in ("started", "finished")
            )
            if not seen[uid] <= start <= end <= finish or barrier and start < barrier:
                raise ValueError("Invalid trial time or early promotion")
            intervals.setdefault(uid, []).append((start, end))
        if not intervals:
            break
        for pairs in intervals.values():
            pairs.sort()
            if any(a[1] > b[0] for a, b in pairwise(pairs)):
                raise ValueError("Concurrent trials on the same GPU")
        barrier = max(end for pairs in intervals.values() for _, end in pairs)
    return versions


def _check_panels(vis, rows, evidence, local_jobs):
    from benchmarks import search32
    from benchmarks import search32_data as data

    frames, hashes = data.original(vis, "train")
    _, _, panels = data.partitions(frames, hashes)
    if any(row["job"]["stage"] == 3 for row in rows.values()):
        val, val_hashes = data.original(vis, "val")
        if set(hashes.values()) & set(val_hashes.values()):
            raise ValueError("Identical VisDrone train and validation files")
        panels.append(val)
    for stage, panel in enumerate(panels):
        # A panel's ten denominators are invariant to predictions, including after ignore filtering.
        baseline = data.score_wire(panel, bytes(2 * len(panel)))["per_class"]
        for name, row in rows.items():
            job, report = row["job"], row["report"]
            if job["stage"] != stage:
                continue
            for event in report["history"]:
                if not math.isclose(
                    event["lr"],
                    search32.lr(event["step"], job["steps"]),
                    rel_tol=1.0e-12,
                ):
                    raise ValueError("Changed optimizer schedule")
            metrics = report["metrics"]
            for label, control in baseline.items():
                if any(
                    control[k] != metrics["per_class"][label][k]
                    for k in ("name", "gt", "images")
                ):
                    raise ValueError("Incorrect class support")
            if stage != 3 and not local_jobs:
                continue
            raw = (
                evidence[name + "/vis.bin"]
                if stage == 3
                else (local_jobs / name / "vis.bin").read_bytes()
            )
            if (
                len(raw) > bundle.VIS_BYTES
                or bundle.digest(raw) != report["vis_sha256"]
                or not same(data.score_wire(panel, raw), metrics)
            ):
                raise ValueError("VisDrone rescoring mismatch for " + name)


def _summary(final):
    """Report each fit and a mean, never select a lucky seed using evaluation labels."""
    if len(final) != len(bundle.SEEDS[-1]):
        return None
    results = {}
    for key, r in final.items():
        scores = {k: r["metrics"][k] for k in ("ap", "ap50", "ap75", "ar500")}
        scores["pedestrian_ap"] = r["metrics"]["per_class"]["1"]["ap"]
        for cohort, native in r["native"].items():
            for metric in ("ap", "ap50"):
                scores[cohort + "_" + metric] = 100 * native[metric]
            scores[cohort + "_recall_at_025"] = 100 * native["fixed"]["recall"]
        results[key] = scores
    return {
        k: {"mean": statistics.mean(values), "std": statistics.stdev(values)}
        for k in next(iter(results.values()))
        for values in [[r[k] for r in results.values()]]
    }


def _export(path, models, rows):
    from benchmarks import search32_net as net

    if not models:
        raise ValueError(
            "No transmitted weights. Supply --weights for the seed 42 model.bin"
        )
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp) / "models"
        folder.mkdir()
        for key, model in models.items():
            target = folder / (key + ".pt")
            net.write_state(
                target,
                {
                    "format": "vv-pyramid/1",
                    "weights": model.state_dict(),
                    "spec": model.spec,
                    "classes": list(net.CLASSES),
                    "training": rows[key]["job"],
                },
            )
            raw = net.portable(net.load(target))
            if bundle.digest(raw) != rows[key]["report"]["weights_sha256"]:
                raise ValueError("Checkpoint changed on export")
        folder.rename(path)


def verify(
    kit, expected, results, data, vis, *, local_jobs=None, weights=None, export=None
):
    if sha(kit) != expected:
        raise ValueError("Wrong original kit SHA-256")
    identity = bundle.check_app(kit)
    receipt, rows, files = bundle.unpack(results, identity)
    versions = check_workers(receipt, rows)
    _check_panels(vis, rows, files, local_jobs)
    from benchmarks import evidence31
    from benchmarks import search32_net as net

    final, models = {}, {}
    if weights:
        name = next((k for k in bundle.optional(rows) if k.endswith("-42")), None)
        if not name or sha(weights) != rows[name]["report"]["weights_sha256"]:
            raise ValueError("Unexpected extra model")
        files[name + "/model.bin"] = weights.read_bytes()
    for name in bundle.optional(rows):
        job, report = rows[name]["job"], rows[name]["report"]
        cohorts = evidence31.cohorts(data)
        if any(
            report["native_timing"][k]["image_ids"] != [f.image_id for f in ds.valid]
            for k, ds in cohorts.items()
        ):
            raise ValueError("Native timing IDs differ from the original cohort")
        native = evidence31.summarize(cohorts, files[name + "/native.bin"])
        if not same(native, report["native"]):
            raise ValueError("Native rescoring mismatch for " + name)
        final[name] = report
        raw = files.get(name + "/model.bin")
        if raw is not None:
            model = net.restore(raw, job["config"], report["weights_sha256"])
            if (
                net.portable(model) != raw
                or sum(p.numel() for p in model.parameters()) != report["parameters"]
            ):
                raise ValueError("Invalid reconstructed model")
            models[name] = model
    promoted = {}
    for stage in range(3):
        if not bundle.stage_jobs(stage, rows).keys() <= rows.keys():
            break
        promoted[bundle.STAGES[stage]] = bundle.ranking(stage, rows)[
            : bundle.SURVIVORS[stage + 1]
        ]
    complete = receipt["status"] == "PASS"
    if export:
        if not complete:
            raise ValueError("Export requires a completed search")
        _export(export, models, rows)
    return {
        "complete": complete,
        "jobs": len(rows),
        "versions": versions,
        "failed": receipt["failed"],
        "kit_sha256": identity,
        "results_sha256": sha(results),
        "rescored_intermediate": bool(local_jobs),
        "promoted": promoted,
        "models": list(models),
        "summary_points": _summary(final),
        "final": final,
    }


def main(default_kit=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kit", type=Path, default=default_kit, required=default_kit is None
    )
    for name in ("results", "data", "vis"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--kit-sha256", required=True)
    parser.add_argument(
        "--local-jobs",
        type=Path,
        help="Rescore intermediate VisDrone records in the station jobs directory",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        help="Optional separate model.bin from the final seed 42 job",
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="Export recovered PyTorch models under a new directory",
    )
    args = parser.parse_args()
    output = verify(
        args.kit,
        args.kit_sha256,
        args.results,
        args.data,
        args.vis,
        local_jobs=args.local_jobs,
        weights=args.weights,
        export=args.export,
    )
    print(json.dumps(output, indent=2, allow_nan=False))
    if not output["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
