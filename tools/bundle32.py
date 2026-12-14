"""Frozen decisions and bounded evidence for the VV Pyramid station search."""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.bundle31 import MAIL, _write, digest, encode, inventory
from tools.launch17 import DATASETS
from tools.launch29 import DOMAINS, MANIFEST09
from tools.night09 import read, save, sha

ENTRY = b"from tools.launch32 import main\nmain()\n"
APP = "VV-Pilot32.zip"
RESULT = "VV-Pilot32-results.zip"
STAGES = ("screen", "refine", "repeat", "final")
SURVIVORS = (128, 24, 4, 1)
STEPS = (2048, 8192, 16384, 32768)
SEEDS = ((42,), (42,), (42, 17, 91), (42, 17, 91))
PANEL = (136, 206, 411, 548)
COUNT = sum(k * len(seeds) for k, seeds in zip(SURVIVORS, SEEDS))
INDEX = {
    "train": "7dc1b1988856d14ce3fb7a683d7bed258252b7e74a0afb3892913eb8ca1fc0ea",
    "val": "3a49c156ce5e7fd7667d127e26c0e29619f523d3ad490fea1836bdbeba6684cd",
}
PARAMETERS = {32: 823277, 48: 1844301}
WEIGHTS_BYTES = {32: 3310764, 48: 7403564}
VIS_BYTES = 548 * (2 + 500 * 13)
NATIVE_BYTES = 5 + 81 * (6 + 500 * 16)
RECEIPT_CAP = 128 * 1024
INTERMEDIATE_CAP = 12 * 1024
FINAL_CAP = 48 * 1024
STORED_BOUND = (
    (COUNT - 3) * INTERMEDIATE_CAP
    + 3 * (FINAL_CAP + VIS_BYTES + NATIVE_BYTES)
    + RECEIPT_CAP
    + (COUNT + 7) * 256
)
assert COUNT == 167 and STORED_BOUND < MAIL


def plan():
    factors = {
        "width": (32, 48),
        "wide_context": (False, True),
        "multiple": (False, True),
        "overlap": (1.0, 2.5),
        "joint_score": (False, True),
        "hard_background": (False, True),
        "wide_zoom": (False, True),
    }
    options = {
        f"p{i:03}": dict(zip(factors, values))
        for i, values in enumerate(itertools.product(*factors.values()))
    }
    return {
        "models": options,
        "steps": list(STEPS),
        "keep": list(SURVIVORS),
        "panels": list(PANEL),
        "seeds": [list(seeds) for seeds in SEEDS],
        "indices": INDEX,
        "weights": [0.55, 0.30, 0.15],
    }


def score(report):
    """Use only the current held-out training panel to decide the next stage."""
    m = report["metrics"]
    return 0.55 * m["ap"] + 0.30 * m["per_class"]["1"]["ap"] + 0.15 * m["ap75"]


def ranking(stage, rows):
    if not 0 <= stage < 3:
        raise ValueError("Only selection groups can rank candidates")
    scores = defaultdict(list)
    for row in rows.values():
        spec = row["job"]
        if spec["stage"] == stage:
            scores[spec["id"]].append((spec["seed"], score(row["report"])))
    if len(scores) != SURVIVORS[stage] or any(
        sorted(seed for seed, _ in vals) != sorted(SEEDS[stage])
        for vals in scores.values()
    ):
        raise ValueError("Do not promote a partially evaluated cohort")
    return sorted(
        (
            (key, statistics.mean(v for _, v in values))
            for key, values in scores.items()
        ),
        key=lambda p: (-p[1], p[0]),
    )


def stage_jobs(stage, rows):
    if stage not in range(4):
        raise ValueError("Unknown stage")
    models = plan()["models"]
    keys = (
        list(models)
        if stage == 0
        else [k for k, _ in ranking(stage - 1, rows)[: SURVIVORS[stage]]]
    )
    return {
        f"{STAGES[stage]}-{key}-{seed}": {
            "stage": stage,
            "id": key,
            "config": models[key],
            "seed": seed,
            "steps": STEPS[stage],
        }
        for key in keys
        for seed in SEEDS[stage]
    }


def check_app(path):
    with ZipFile(path) as z:
        names = inventory(z, 128, 2**20)
        mandatory = {
            "__main__.py",
            "kit.json",
            "plan.json",
            "LICENSE",
            "tools/launch32.py",
            "tools/bundle32.py",
            "benchmarks/station32.md",
            "benchmarks/search32_net.py",
            "benchmarks/search32.py",
            "benchmarks/search32_data.py",
            "benchmarks/evidence31.py",
        }
        if (
            not mandatory <= names
            or z.read("__main__.py") != ENTRY
            or z.read("plan.json") != encode(plan())
        ):
            raise ValueError("Incorrect application or search plan")
        files = {f: digest(z.read(f)) for f in names - {"kit.json"}}
        if z.read("kit.json") != encode({"format": "vv-pilot32/1", "files": files}):
            raise ValueError("Changed application")
    return sha(path)


def metadata_cap(job):
    return FINAL_CAP if job["stage"] == 3 else INTERMEDIATE_CAP


def _check_vis(m):
    if set(m["per_class"]) != {str(i) for i in range(1, 11)}:
        raise ValueError("Expected ten VisDrone classes")
    keys = ("ap", "ap50", "ap75", "ar1", "ar10", "ar100", "ar500")
    per_class = list(m["per_class"].values())
    if any(
        not isinstance(r["images"], int) or not 0 <= r["images"] <= r["gt"]
        for r in per_class
    ) or any(not 0 <= r[k] <= 100 + 1.0e-9 for k in keys for r in [m] + per_class):
        raise ValueError("Invalid VisDrone metrics")
    count = sum(r["images"] for r in per_class)
    if not count or any(
        not math.isclose(
            sum(r[k] * r["images"] for r in per_class) / count,
            m[k],
            abs_tol=1.0e-9,
            rel_tol=0.0,
        )
        for k in keys
    ):
        raise ValueError("Bad weighted average")
    if not math.isclose(
        statistics.mean(r["ap"] for r in per_class if r["images"]),
        m["macro_ap"],
        abs_tol=1.0e-9,
        rel_tol=0.0,
    ):
        raise ValueError("Bad macro AP")


def check_timing(timing):
    if timing.keys() != DOMAINS.keys():
        raise ValueError("Missing native timings")
    for domain, count in DOMAINS.items():
        data = timing[domain]
        times = data["ms"]
        if (
            len(times) != count
            or len(data["image_ids"]) != count
            or len(set(data["image_ids"])) != count
            or data["warmup"] != 1
            or any(not 0 < t < math.inf for t in times)
            or not 0
            < data["peak_allocated_bytes"]
            <= data["peak_reserved_bytes"]
            <= 24 * 2**30
        ):
            raise ValueError("Invalid native timing observations")
        for percentile, expected in (
            (50, statistics.median(times)),
            (95, statistics.quantiles(times, n=100, method="inclusive")[94]),
        ):
            if not math.isclose(data[f"p{percentile}_ms"], expected, rel_tol=1.0e-10):
                raise ValueError("Incorrect latency quantile")


def validate(row, name, job, identity):
    stage, r = job["stage"], row["report"]
    if (
        encode(row["job"]) != encode(job)
        or row["name"] != name
        or row["kit_sha256"] != identity
        or not re.fullmatch("GPU-[0-9a-fA-F-]{36}", row["uuid"])
        or datetime.fromisoformat(row["finished"])
        < datetime.fromisoformat(row["started"])
        or len(encode(row)) > metadata_cap(job)
    ):
        raise ValueError(f"Trial identity mismatch: {name}")
    if (
        r["train_frames"] != (6174 if stage == 3 else 5421)
        or r["vis_frames"] != PANEL[stage]
        or r["parameters"] != PARAMETERS[job["config"]["width"]]
        or not 0 < r["last_fit_seconds"] < math.inf
        or not 0 < r["peak_fit_bytes"] <= 24 * 2**30
        or [e["step"] for e in r["history"]] != list(range(512, job["steps"] + 1, 512))
        or any(
            not 0 <= e["loss"] < math.inf or not 0 < e["lr"] <= 0.0015
            for e in r["history"]
        )
    ):
        raise ValueError("Unexpected trial history")
    keys = ["checkpoint_sha256", "weights_sha256", "vis_sha256"]
    if stage == 3:
        keys.append("native_sha256")
        if set(r["native"]) != {"uav", "native8", "sea"}:
            raise ValueError("Missing native cohort")
        check_timing(r["native_timing"])
    elif "native" in r or "native_sha256" in r or "native_timing" in r:
        raise ValueError("Native holdout was evaluated during selection")
    if any(not re.fullmatch("[0-9a-f]{64}", r[k]) for k in keys):
        raise ValueError("Invalid trial hash")
    _check_vis(r["metrics"])


def store(work, row):
    validate(row, row["name"], row["job"], row["kit_sha256"])
    raw = encode(row)
    _write(work / "job.json", raw)
    save(work / "complete.json", {"sha256": digest(raw)})


def completed(work, name, job, identity):
    marker = work / "complete.json"
    if work.is_symlink() or marker.is_symlink():
        raise ValueError("Unexpected job symlink")
    if not marker.exists():
        return None
    if read(marker) != {"sha256": sha(work / "job.json")}:
        raise ValueError(f"Changed record: {name}")
    row = read(work / "job.json")
    validate(row, name, job, identity)
    r = row["report"]
    files = {"model.pt": r["checkpoint_sha256"], "vis.bin": r["vis_sha256"]}
    if job["stage"] == 3:
        files.update(
            {"model.bin": r["weights_sha256"], "native.bin": r["native_sha256"]}
        )
    if any(sha(work / file) != declared for file, declared in files.items()):
        raise ValueError(f"Changed trial files: {name}")
    return row


def verify_schedule(rows, identity):
    remaining = set(rows)
    for stage in range(4):
        jobs = stage_jobs(stage, rows)
        for key in set(jobs) & remaining:
            validate(rows[key], key, jobs[key], identity)
            remaining.remove(key)
        if not jobs.keys() <= rows.keys():
            if remaining:
                raise ValueError("Missing search steps or unknown job")
            return False
    if remaining:
        raise ValueError("Unknown trial")
    return True


def optional(rows):
    # The transfer order is fixed in advance and independent of validation scores.
    for seed in SEEDS[-1]:
        for name, row in rows.items():
            if row["job"]["stage"] == 3 and row["job"]["seed"] == seed:
                yield name


def package(root, identity, rows, info):
    complete = verify_schedule(rows, identity)
    if (info["status"] == "PASS") != complete:
        raise ValueError("Wrong completion state")
    files = {}
    for key, row in rows.items():
        work = root / "jobs" / key
        if row != completed(work, key, row["job"], identity):
            raise ValueError(f"Unfinished record {key}")
        files[key + "/job.json"] = encode(row)
        if row["job"]["stage"] == 3:
            for name, limit in (("vis.bin", VIS_BYTES), ("native.bin", NATIVE_BYTES)):
                if (work / name).stat().st_size > limit:
                    raise ValueError("Oversized final prediction file")
                files[key + "/" + name] = (work / name).read_bytes()
    options = list(optional(rows))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / RESULT
        # Always include all final predictions. Add as many complete weights as fit.
        for n in range(len(options), -2, -1):
            payload = files.copy()
            models = options[: max(0, n)]
            for key in models:
                blob = (root / "jobs" / key / "model.bin").read_bytes()
                if len(blob) != WEIGHTS_BYTES[rows[key]["job"]["config"]["width"]]:
                    raise ValueError("Unexpected tensor size")
                payload[key + "/model.bin"] = blob
            receipt = dict(
                info,
                format="vv-pilot32-results/1",
                kit_sha256=identity,
                models=models,
                inputs={
                    "train": DATASETS["train"],
                    "val": DATASETS["val"],
                    "kit09": MANIFEST09,
                },
                files={k: digest(v) for k, v in payload.items()},
            )
            payload["receipt.json"] = encode(receipt)
            if len(payload["receipt.json"]) > RECEIPT_CAP:
                raise ValueError("Receipt exceeds limit")
            with ZipFile(path, "w", ZIP_DEFLATED if n >= 0 else ZIP_STORED) as z:
                for key, blob in sorted(payload.items()):
                    z.writestr(key, blob)
            if path.stat().st_size <= MAIL:
                break
        if path.stat().st_size > MAIL:
            raise ValueError("Mail budget exceeded")
        unpack(path, identity)
        path.replace(root / RESULT)
    return sha(root / RESULT)


def unpack(path, identity):
    """Validate metadata and the adaptive path before decoding any prediction or weight arrays."""
    if path.stat().st_size > MAIL:
        raise ValueError("Oversized result")
    with ZipFile(path) as z:
        names = inventory(z, COUNT + 10, max(WEIGHTS_BYTES.values()))
        if z.getinfo("receipt.json").file_size > RECEIPT_CAP or sum(
            i.file_size for i in z.infolist()
        ) > STORED_BOUND + 3 * max(WEIGHTS_BYTES.values()):
            raise ValueError("Unpacked payload too large")
        raw = z.read("receipt.json")
        receipt = json.loads(raw)
        if (
            receipt["format"] != "vv-pilot32-results/1"
            or receipt["kit_sha256"] != identity
            or receipt["status"] not in ("PASS", "PARTIAL")
            or receipt["inputs"]
            != {"train": DATASETS["train"], "val": DATASETS["val"], "kit09": MANIFEST09}
            or encode(receipt) != raw
            or set(receipt["files"]) != names - {"receipt.json"}
        ):
            raise ValueError("Unexpected handoff identity")
        files = {k: z.read(k) for k in receipt["files"]}
        if any(digest(v) != receipt["files"][k] for k, v in files.items()):
            raise ValueError("Bad return member hash")
    rows = {}
    expected = set()
    for name, blob in files.items():
        if not name.endswith("/job.json"):
            continue
        if len(blob) > FINAL_CAP:
            raise ValueError("Record too large")
        key = name.removesuffix("/job.json")
        row = rows[key] = json.loads(blob)
        if encode(row) != blob:
            raise ValueError("Bad canonical record")
        expected.add(name)
    complete = verify_schedule(rows, identity)
    failed = receipt["failed"]
    if (
        (receipt["status"] == "PASS") != complete
        or not isinstance(failed, dict)
        or any(
            not isinstance(message, str) or len(message) > 480
            for message in failed.values()
        )
        or (complete and failed)
    ):
        raise ValueError("Incorrect completion state")
    if not complete:
        for stage in range(4):
            missing = stage_jobs(stage, rows).keys() - rows.keys()
            if missing:
                if set(failed) != missing and not (
                    stage == 3 and set(failed) == {"val"}
                ):
                    raise ValueError("Unexpected partial trial failures")
                break
    options = list(optional(rows))
    models = receipt["models"]
    if models != options[: len(models)]:
        raise ValueError("Unplanned choice of weights")
    for key in options:
        r = rows[key]["report"]
        for file, field, limit in (
            ("vis.bin", "vis_sha256", VIS_BYTES),
            ("native.bin", "native_sha256", NATIVE_BYTES),
            (
                "model.bin",
                "weights_sha256",
                WEIGHTS_BYTES[rows[key]["job"]["config"]["width"]],
            ),
        ):
            if file == "model.bin" and key not in models:
                continue
            name = key + "/" + file
            expected.add(name)
            if (
                name not in files
                or len(files[name]) > limit
                or digest(files[name]) != r[field]
                or file == "model.bin"
                and len(files[name]) != limit
            ):
                raise ValueError("Invalid final evidence")
    if set(files) != expected:
        raise ValueError("Unexpected return members")
    return receipt, rows, files
