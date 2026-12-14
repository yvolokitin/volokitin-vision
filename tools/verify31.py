"""Verify the Pilot 31 handoff against the original local application and data."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import re
from zipfile import ZipFile

from benchmarks import evidence31, rf31, lab31
from tools import bundle31 as bundle
from tools.launch17 import DATASETS
from tools.launch29 import MANIFEST09
from tools.night09 import WEIGHTS, sha


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if type(a) is float:
        return type(b) is float and math.isclose(a, b, abs_tol=1e-12, rel_tol=0.)
    return type(a) is type(b) and a == b


def check_training(spec, report, paired):
    steps = lab31.STEPS
    milestones = sorted({1, steps, *range(lab31.SAVE_INTERVAL, steps+1, lab31.SAVE_INTERVAL)})
    if (report["spec"] != spec or report["smoke"] is not False or report["train_frames"] != 6471
            or report["train_sha256"] != lab31.TRAIN_SHA256 or report["step"] != steps
            or [e["step"] for e in report["history"]] != milestones
            or any(not re.fullmatch("[0-9a-f]{64}", report[k+"_sha256"]) for k in
                   ("targets", "model", "init", "checkpoint", "crops", "f32"))):
        raise ValueError("Incomplete or unexpected training run")
    for e in report["history"]:
        expected = .002*(.1+.9*.5*(1+math.cos(math.pi*(e["step"]-1)/steps)))
        if not math.isclose(e["lr"], expected, rel_tol=1e-12) or not 0 <= e["loss"] < math.inf:
            raise ValueError("Bad learning rate or loss")
    c = report["counts"]
    if not same(lab31.EXPECTED_COUNTS[spec["seed"]][spec["stride"]], c):
        raise ValueError("Inconsistent positive assignment counts")
    for key in ("crops_sha256", "init_sha256", "targets_sha256", "counts"):
        stride = spec["stride"] if key in ("targets_sha256", "counts") else None
        index = (spec["seed"], stride, key)
        if paired.setdefault(index, report[key]) != report[key]:
            raise ValueError(f"Unmatched training inputs {index}")


def verify(kit, expected, results, data):
    if sha(kit) != expected:
        raise ValueError("Wrong original kit digest")
    identity, jobs = bundle.check_app(kit)
    if jobs != bundle.plan():
        raise ValueError("Use the checkout for the submitted schedule")
    receipt, rows = bundle.unpack_result(results, identity, jobs)
    if receipt["inputs"] != dict(kit_sha256=identity, manifest09=MANIFEST09, train=DATASETS["train"]):
        raise ValueError("Unexpected input manifest")
    cards = [c for run in receipt["runs"] for c in run["cards"].values()]
    datasets = evidence31.cohorts(data)
    paired, records, versions = {}, {}, None
    for name, (row, raw) in rows.items():
        spec, report = jobs[name], row["report"]
        env = row["versions"]
        if (not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", row["uuid"])
                or not any(c["uuid"] == row["uuid"] and c["versions"] == env for c in cards)
                or env["rfdetr"] != "1.13.2" or not re.fullmatch(r"\d+\.\d+", env["cuda"])
                or "+cpu" in env["torch"] or versions is not None and versions != env):
            raise ValueError("Inconsistent CUDA workers or environment")
        versions = env
        if not (datetime.fromisoformat(row["started"]) <= datetime.fromisoformat(row["finished"])
                <= datetime.fromisoformat(receipt["finished"])):
            raise ValueError("Invalid job interval")
        if name.startswith("lab-"):
            check_training(spec, report, paired)
            if name in receipt["models"]:
                with ZipFile(results) as z:
                    lab31.decode_weights(z.read(f"{name}/model.f32"), spec, report["model_sha256"])
        else:
            config = report["config"]
            if (config["rf"] != WEIGHTS or config["source_sha256"] != identity or config["device"] != "cuda"
                    or report["limit"] is not None or any(config["versions"][k] != env[k.lower()]
                    for k in ("torchvision", "Pillow", "numpy", "rfdetr"))):
                raise ValueError("Unexpected RF detector or code")
            rf31.validate_report(spec, report, datasets, evidence31.unpack(datasets, raw))
        metrics = evidence31.summarize(datasets, raw)
        if not same(metrics, row["metrics"]):
            raise ValueError(f"Incorrect metrics for {name}")
        records[name] = dict(metrics=metrics, report=report)
    return dict(complete=receipt["status"] == "PASS", kit_sha256=identity, result_sha256=sha(results),
                versions=versions, failed=receipt["failed"], models=receipt["models"], jobs=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "results", "data"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--kit-sha256", required=True)
    args = parser.parse_args()
    output = verify(args.kit, args.kit_sha256, args.results, args.data)
    print(json.dumps(output, indent=2, allow_nan=False))
    if not output["complete"]:
        raise SystemExit(2)
