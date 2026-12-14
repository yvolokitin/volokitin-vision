"""Audit the Field Lab adaptive path and recompute the transferred predictions without loading returned code."""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

from tools import fieldlab_bundle as bundle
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
    finish = datetime.fromisoformat(receipt["finished"])
    devices = {}
    versions = driver = None
    for run in receipt["runs"]:
        start = datetime.fromisoformat(run["started"])
        cards = run["cards"]
        if (
            start > finish
            or not 1 <= len(cards) <= 4
            or len({c["uuid"] for c in cards.values()}) != len(cards)
        ):
            raise ValueError("Invalid run")
        for idx, card in cards.items():
            env, probe = card["versions"], card["probe"]
            if (
                not idx.isdecimal()
                or not re.fullmatch("GPU-[0-9a-fA-F-]{36}", card["uuid"])
                or not card["driver"]
                or not re.fullmatch(r"\d+\.\d+", env["cuda"])
                or "+cpu" in env["torch"]
                or set(env)
                != {"torch", "torchvision", "numpy", "pillow", "python", "cuda"}
                or probe["parameters"] != bundle.PARAMS["plain"]
                or probe["resumed"] is not True
                or not 0 <= probe["loss"] < math.inf
                or driver
                and driver != card["driver"]
                or versions
                and versions != env
            ):
                raise ValueError("Bad preflight, versions or driver")
            versions, driver = env, card["driver"]
            devices.setdefault(card["uuid"], start)
    barrier = None
    for stage in range(len(bundle.STAGES)):
        intervals = {}
        for row in rows.values():
            if row["job"]["stage"] != stage:
                continue
            uid = row["uuid"]
            start, end = (
                datetime.fromisoformat(row[k]) for k in ("started", "finished")
            )
            if (
                uid not in devices
                or row["versions"] != versions
                or not devices[uid] <= start <= end <= finish
                or barrier
                and start < barrier
            ):
                raise ValueError("Impossible job interval, device or stage")
            intervals.setdefault(uid, []).append((start, end))
        if not intervals:
            break
        for pairs in intervals.values():
            pairs.sort()
            if any(a[1] > b[0] for a, b in pairwise(pairs)):
                raise ValueError("Overlapping jobs on a GPU")
        barrier = max(end for pairs in intervals.values() for _, end in pairs)
    return versions


def compare(confirmed):
    """Report differences in points for both fixed recipes, keeping native cohorts separate."""
    delta = {}
    for mode in ("fast", "quality"):
        baseline, winner = (
            confirmed.get(f"confirm-{role}-{mode}") for role in ("source", "winner")
        )
        if baseline and winner:
            row = {
                k: winner["metrics"][k] - baseline["metrics"][k]
                for k in ("ap", "macro_ap", "ap50", "ap75", "ar500")
            }
            row["pedestrian_ap"] = (
                winner["metrics"]["per_class"]["1"]["ap"]
                - baseline["metrics"]["per_class"]["1"]["ap"]
            )
            row["unshared_ap"] = winner["unshared"]["ap"] - baseline["unshared"]["ap"]
            for domain, native in winner["native"].items():
                row[domain + "_ap"] = 100 * (
                    native["ap"] - baseline["native"][domain]["ap"]
                )
            delta[mode] = row
    return delta


def verify(
    kit, expected, results, data, vis, *, control=None, model=None, local_jobs=None
):
    if sha(kit) != expected:
        raise ValueError("Wrong original Field Lab application")
    identity = bundle.check_app(kit)
    receipt, rows, evidence = bundle.unpack(results, identity, control=control)
    versions = check_workers(receipt, rows)
    if "pool-source" in rows:
        with ZipFile(kit) as z:
            if rows["pool-source"]["report"]["payload_sha256"] != bundle.digest(
                z.read("weights.bin")
            ):
                raise ValueError("Wrong parent in panel D")
    if model is not None:
        if sha(model) != receipt["model_sha256"]:
            raise ValueError("Wrong deployment digest")
        pick = receipt["selection"]["winner"]
        result = rows[pick]["report"]
        bundle.check_deploy(
            kit, model, result["payload_sha256"], result["checkpoint_sha256"]
        )
    from benchmarks import fieldlab_data as inputs
    from benchmarks import fieldlab_train as training
    from benchmarks import search32_data as observations

    train, hashes = observations.original(vis, "train")
    _, panels = inputs.partition(train, hashes)
    official = any(r["job"]["stage"] == 5 for r in rows.values())
    if official:
        val, val_hashes = observations.original(vis, "val")
        if set(hashes.values()) & set(val_hashes.values()):
            raise ValueError("Duplicate train/validation JPEG")
        if {inputs.prefix(x) for x in val} & {
            inputs.prefix(x) for x in train
        } != observations.SHARED:
            raise ValueError("Changed prefix overlap")
        panels.append(val)
    rescored = set()
    for i, frames in enumerate(panels):
        baseline = observations.score_wire(frames, bytes(2 * len(frames)))["per_class"]
        for key, row in rows.items():
            job, r = row["job"], row["report"]
            stage = job["stage"]
            if (stage if stage < 4 else stage - 1) != i:
                continue
            if stage < 4 and any(
                not math.isclose(
                    e["lr"], training.rate(e["step"], job), rel_tol=1.0e-12
                )
                for e in r["history"]
            ):
                raise ValueError("Changed learning rate policy")
            metrics = r["metrics"]
            for label, control_row in baseline.items():
                if any(
                    control_row[k] != metrics["per_class"][label][k]
                    for k in ("name", "gt", "images")
                ):
                    raise ValueError("Incorrect class supports")
            raw = evidence.get(key + "/vis.bin")
            if raw is None and local_jobs is not None:
                raw = (local_jobs / key / "vis.bin").read_bytes()
            if raw is None:
                continue
            if bundle.digest(raw) != r["vis_sha256"] or not same(
                observations.score_wire(frames, raw), metrics
            ):
                raise ValueError("Incorrect VisDrone result for " + key)
            if stage == 5 and not same(
                inputs.score_unshared(frames, raw), r["unshared"]
            ):
                raise ValueError("Incorrect unshared-prefix result for " + key)
            rescored.add(key)
    confirmed = {}
    if official:
        from benchmarks import evidence31

        cohorts = evidence31.cohorts(data)
        for key, row in rows.items():
            if row["job"]["stage"] != 5 or key not in rescored:
                continue
            r = row["report"]
            if any(
                [f.image_id for f in ds.valid] != r["native_timing"][k]["image_ids"]
                for k, ds in cohorts.items()
            ):
                raise ValueError("Unexpected timing observations")
            blob = evidence.get(key + "/native.bin")
            if blob is None and local_jobs is not None:
                blob = (local_jobs / key / "native.bin").read_bytes()
            if (
                blob is None
                or bundle.digest(blob) != r["native_sha256"]
                or not same(evidence31.summarize(cohorts, blob), r["native"])
            ):
                raise ValueError("Incorrect native result for " + key)
            confirmed[key] = r
    promotions = {}
    for stage in range(3):
        if not bundle.stage_jobs(stage, rows).keys() <= rows.keys():
            break
        promotions[bundle.STAGES[stage]] = bundle.ranking(stage, rows)[
            : bundle.KEEP[stage + 1]
        ]
    complete = receipt["status"] == "PASS"
    return {
        "complete": complete,
        "all_finals_rescored": len(confirmed) == 4,
        "jobs": len(rows),
        "versions": versions,
        "kit_sha256": identity,
        "results_sha256": sha(results),
        "failed": receipt["failed"],
        "model_verified": model is not None,
        "selection": receipt["selection"],
        "promotions": promotions,
        "rescored": sorted(rescored),
        "final": confirmed,
        "delta_points": compare(confirmed),
    }


def main(default_kit=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kit", type=Path, default=default_kit, required=default_kit is None
    )
    parser.add_argument("--kit-sha256", required=True)
    for name in ("results", "data", "vis"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--control", type=Path, help="Overflow control ZIP if requested by status"
    )
    parser.add_argument(
        "--model", type=Path, help="Inspect returned deployment bytes as data"
    )
    parser.add_argument(
        "--local-jobs", type=Path, help="Also rescore every locally retained trial"
    )
    args = parser.parse_args()
    output = verify(
        args.kit,
        args.kit_sha256,
        args.results,
        args.data,
        args.vis,
        model=args.model,
        control=args.control,
        local_jobs=args.local_jobs,
    )
    print(json.dumps(output, indent=2, allow_nan=False))
    if not output["complete"] or not output["all_finals_rescored"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
