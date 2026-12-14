"""Pure-stdlib protocol, decisions, resumable trial records and bounded Field Lab evidence."""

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
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from tools.bundle31 import MAIL, _write, digest, encode, inventory
from tools.bundle32 import INDEX, NATIVE_BYTES, VIS_BYTES, _check_vis, check_timing
from tools.launch17 import DATASETS
from tools.launch29 import MANIFEST09
from tools.night09 import read, save, sha

ENTRY = b"from tools.launch_fieldlab import main\nmain()\n"
MODEL_ENTRY = b"from field_transport import launch\nraise SystemExit(launch())\n"
APP = "VV-Field-Lab.zip"
MODEL = "VV-Field-Lab-model.zip"
RESULT = "VV-Field-Lab-results.zip"
CONTROL = "VV-Field-Lab-control.zip"
WORK = "vv-field-lab"
SOURCE = "d9dc2c20e119fb3165ae153a9c8513d375ea105062aef1fe7481aea85b54685b"
WHEEL = "a9d8b4030a7b17faf61f2933cc19a2ed3bbaf62977326e707e6c7ba74d3a2f5e"
RECIPE = "751f9b368c31ee9aa0130f01d9c0be9f5d7fe6e40728c2071511727c54d43b9c"
STAGES = ("screen", "refine", "repeat", "extend", "pool", "confirm")
STEPS = (6144, 16384, 49152, 98304)
KEEP = (144, 36, 8, 1)
SEEDS = ((42,), (42,), (42, 17, 91), (42, 17, 91, 73))
PANELS = (88, 96, 96, 105, 105, 548)
COUNTS = (144, 36, 24, 4, 2, 4)
PARAMS = {"plain": 9564541, "center": 9631101, "axial": 9963901}
COUNT = sum(COUNTS)
UPDATES = sum(n * s for n, s in zip(COUNTS, STEPS))
CAPS = (9000, 10000, 13500, 19000, 11000, 52000)
RECEIPT_CAP = 128 * 1024
STORED_BOUND = (
    sum(n * c for n, c in zip(COUNTS, CAPS, strict=True))
    + 3 * (VIS_BYTES + NATIVE_BYTES)
    + RECEIPT_CAP
    + (COUNT + 8) * 256
)
assert COUNT == 214 and UPDATES == 3047424 and STORED_BOUND < MAIL


def plan():
    factors = {
        "branch": ("plain", "center", "axial"),
        "side": (384, 512),
        "sampling": ("standard", "balanced", "tiny"),
        "lr": (0.00012, 0.00036),
        "trunk": (0.08, 0.28),
        "diou": (False, True),
    }
    models = {
        f"f{i:03d}": dict(zip(factors, values, strict=True))
        for i, values in enumerate(itertools.product(*factors.values()))
    }
    return {
        "models": models,
        "keep": list(KEEP),
        "steps": list(STEPS),
        "seeds": [list(s) for s in SEEDS],
        "panels": list(PANELS),
        "scoring": [0.65, 0.20, 0.15],
        "checkpoint_interval": 1024,
        "source_step": 32000,
        "index": INDEX,
        "wheel": WHEEL,
        "recipe": RECIPE,
        "parent": SOURCE,
    }


def score(row):
    m = row["report"]["metrics"]
    return 0.65 * m["ap"] + 0.20 * m["macro_ap"] + 0.15 * m["ap75"]


def ranking(stage, rows):
    if stage not in range(3):
        raise ValueError("Only selection stages promote configurations")
    values = defaultdict(list)
    for row in rows.values():
        job = row["job"]
        if job["stage"] == stage:
            values[job["id"]].append((job["seed"], score(row)))
    if len(values) != KEEP[stage] or any(
        sorted(seed for seed, _ in vv) != sorted(SEEDS[stage]) for vv in values.values()
    ):
        raise ValueError("Wait for all seeds in this stage")
    return sorted(
        ((key, statistics.mean(v for _, v in vv)) for key, vv in values.items()),
        key=lambda p: (-p[1], p[0]),
    )


def decision(rows):
    names = sorted(k for k, r in rows.items() if r["job"]["stage"] == 3)
    if len(names) != 4 or not {"pool-average", "pool-source"} <= rows.keys():
        raise ValueError("Incomplete panel D")
    scores = {k: score(rows[k]) for k in names + ["pool-average"]}
    winner = min(scores, key=lambda k: (-scores[k], k))
    control = score(rows["pool-source"])
    return {
        "candidates": scores,
        "winner": winner,
        "source": control,
        "ahead_on_d": scores[winner] > control,
        "weight_sha256": rows[winner]["report"]["payload_sha256"],
    }


def stage_jobs(stage, rows):
    if stage in range(4):
        models = plan()["models"]
        ids = (
            list(models)
            if stage == 0
            else [k for k, _ in ranking(stage - 1, rows)[: KEEP[stage]]]
        )
        return {
            f"{STAGES[stage]}-{key}-{seed}": {
                "stage": stage,
                "id": key,
                "config": models[key],
                "seed": seed,
                "steps": STEPS[stage],
            }
            for key in ids
            for seed in SEEDS[stage]
        }
    if stage == 4:
        names = sorted(k for k, r in rows.items() if r["job"]["stage"] == 3)
        if len(names) != 4:
            raise ValueError("Averaging needs four complete continuations")
        return {
            "pool-source": {"stage": stage, "members": []},
            "pool-average": {"stage": stage, "members": names},
        }
    if stage == 5:
        locked = decision(rows)
        entries = {
            "source-fast": ("pool-source", "fast"),
            "source-quality": ("pool-source", "quality"),
            "winner-fast": (locked["winner"], "fast"),
            "winner-quality": (locked["winner"], "quality"),
        }
        return {
            "confirm-" + k: {
                "stage": stage,
                "member": source,
                "mode": mode,
                "payload_sha256": rows[source]["report"]["payload_sha256"],
            }
            for k, (source, mode) in entries.items()
        }
    raise ValueError("Unknown stage")


def check_app(path):
    if path.stat().st_size > MAIL:
        raise ValueError("Field Lab app exceeds the mail budget")
    with ZipFile(path) as z:
        names = inventory(z, 128, MAIL)
        mandatory = {
            "__main__.py",
            "kit.json",
            "plan.json",
            "LICENSE",
            "weights.bin",
            "recipes.json",
            "tools/launch_fieldlab.py",
            "tools/fieldlab_bundle.py",
            "tools/pack_field32.py",
            "tools/verify_fieldlab.py",
            "benchmarks/fieldlab_data.py",
            "benchmarks/fieldlab_eval.py",
            "benchmarks/fieldlab_train.py",
            "volokitin_vision/detectors/field/multi.py",
        }
        if (
            not mandatory <= names
            or z.read("__main__.py") != ENTRY
            or z.read("plan.json") != encode(plan())
            or digest(z.read("recipes.json")) != RECIPE
            or sum(i.file_size for i in z.infolist()) > 24 * 2**20
        ):
            raise ValueError("Unexpected Field Lab app")
        manifest = json.loads(z.read("kit.json"))
        if (
            manifest["format"] != "vv-field-lab/1"
            or manifest["source_sha256"] != SOURCE
            or manifest["wheel_sha256"] != WHEEL
            or manifest["step"] != 32000
            or set(manifest["files"]) != names - {"kit.json"}
            or any(digest(z.read(k)) != v for k, v in manifest["files"].items())
        ):
            raise ValueError("Application integrity failure")
    return sha(path)


def _members(app, payload, source, step):
    with ZipFile(app) as kit:
        files = {
            k: kit.read(k) for k in kit.namelist() if k.startswith("volokitin_vision/")
        }
        files.update(
            {
                "LICENSE": kit.read("LICENSE"),
                "field_transport.py": kit.read("tools/pack_field32.py"),
                "__main__.py": MODEL_ENTRY,
                "weights.bin": payload,
            }
        )
        meta = {
            "format": "vv-field-transport/1",
            "source_sha256": source,
            "wheel_sha256": WHEEL,
            "payload_sha256": digest(payload),
            "recipe_sha256": digest(kit.read("recipes.json")),
            "architecture": "vv-field-multi/1",
            "step": step,
        }
        files["manifest.json"] = encode(meta)
        return files


def deploy(app, path, payload, source):
    files = _members(app, payload, source, 32000 + STEPS[-1])
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        target = Path(tmp) / MODEL
        with ZipFile(target, "x") as z:
            for name in sorted(files):
                z.writestr(
                    ZipInfo(name),
                    files[name],
                    compress_type=ZIP_DEFLATED,
                    compresslevel=6,
                )
        check_deploy(app, target, digest(payload), source)
        target.replace(path)
    return sha(path)


def check_deploy(app, path, payload_sha256, source):
    """Treat the return as data. Compare every executable byte to the locally trusted kit."""
    if path.stat().st_size > MAIL:
        raise ValueError("Deployment archive exceeds the mail budget")
    with ZipFile(path) as z:
        names = inventory(z, 96, MAIL)
        if sum(i.file_size for i in z.infolist()) > 22 * 2**20:
            raise ValueError("Oversized deployment archive")
        payload = z.read("weights.bin")
        if digest(payload) != payload_sha256:
            raise ValueError("Wrong deployment weights")
        expected = _members(app, payload, source, 32000 + STEPS[-1])
        if names != expected.keys() or any(z.read(k) != v for k, v in expected.items()):
            raise ValueError("Unexpected deployment code or metadata")


def validate(row, name, job, identity):
    stage, r = job["stage"], row["report"]
    if (
        encode(row["job"]) != encode(job)
        or row["name"] != name
        or row["kit_sha256"] != identity
        or not re.fullmatch("GPU-[0-9a-fA-F-]{36}", row["uuid"])
        or datetime.fromisoformat(row["finished"])
        < datetime.fromisoformat(row["started"])
        or len(encode(row)) > CAPS[stage]
        or r["vis_frames"] != PANELS[stage]
    ):
        raise ValueError("Invalid trial identity: " + name)
    if stage < 4:
        if (
            r["train_frames"] != 5687
            or r["parameters"] != PARAMS["plain"]
            or r["training_parameters"] != PARAMS[job["config"]["branch"]]
            or r["resume_step"] not in range(0, job["steps"] + 1, 1024)
            or [event["step"] for event in r["history"]]
            != list(range(1024, job["steps"] + 1, 1024))
            or any(
                not 0 <= e["loss"] < math.inf or not 0 < e["lr"] <= job["config"]["lr"]
                for e in r["history"]
            )
            or not 0 < r["last_fit_seconds"] < math.inf
            or not 0 < r["peak_bytes"] <= 24 * 2**30
        ):
            raise ValueError("Unexpected training trajectory")
    elif "history" in r:
        raise ValueError("No training in assessment jobs")
    hashes = ["vis_sha256"]
    if stage < 5:
        hashes.append("checkpoint_sha256")
    if stage >= 3:
        hashes.append("payload_sha256")
    if stage == 5:
        hashes.append("native_sha256")
        if (
            r["payload_sha256"] != job["payload_sha256"]
            or set(r["native"]) != {"native8", "sea", "uav"}
            or r["unshared_frames"] != 520
        ):
            raise ValueError("Changed evaluation or missing native data")
        _check_vis(r["unshared"])
        check_timing(r["native_timing"])
    elif any(
        k in r
        for k in (
            "native",
            "native_sha256",
            "native_timing",
            "unshared",
            "unshared_frames",
        )
    ):
        raise ValueError("Native data used for selection")
    if any(not re.fullmatch("[0-9a-f]{64}", r[k]) for k in hashes):
        raise ValueError("Invalid evidence digest")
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
        raise ValueError("Changed trial record")
    row = read(work / "job.json")
    validate(row, name, job, identity)
    r = row["report"]
    artifacts = {"vis.bin": r["vis_sha256"]}
    if job["stage"] < 5:
        artifacts["model.pt"] = r["checkpoint_sha256"]
    if job["stage"] in (3, 4):
        artifacts["weights.bin"] = r["payload_sha256"]
    if job["stage"] == 5:
        artifacts["native.bin"] = r["native_sha256"]
    if any(sha(work / k) != v for k, v in artifacts.items()):
        raise ValueError("Changed trial files: " + name)
    return row


def verify_schedule(rows, identity):
    remaining = set(rows)
    for stage in range(6):
        jobs = stage_jobs(stage, rows)
        for key in set(jobs) & remaining:
            validate(rows[key], key, jobs[key], identity)
            remaining.remove(key)
        missing = jobs.keys() - rows.keys()
        if missing:
            if remaining:
                raise ValueError("Invalid adaptive path")
            return missing
    if remaining:
        raise ValueError("Unplanned trial")
    return set()


def columns(raw, count):
    """Planarize the existing 13-byte detector records for ZIP, without changing a bit."""
    hdr, rows = bytearray(), bytearray()
    cursor = 0
    for _ in range(count):
        size = raw[cursor : cursor + 2]
        n = int.from_bytes(size, "little")
        hdr.extend(size)
        cursor += 2
        if n > 500 or cursor + 13 * n > len(raw):
            raise ValueError("Invalid frame")
        rows.extend(raw[cursor : cursor + 13 * n])
        cursor += 13 * n
    if cursor != len(raw):
        raise ValueError("Extra frame")
    return bytes(hdr) + b"".join(rows[i::13] for i in range(13))


def restore_columns(blob, count):
    sizes = [int.from_bytes(blob[i : i + 2], "little") for i in range(0, count * 2, 2)]
    n = sum(sizes)
    if max(sizes) > 500 or len(blob) != count * 2 + 13 * n:
        raise ValueError("Invalid column buffer")
    rows = bytearray(13 * n)
    for i in range(13):
        rows[i::13] = blob[2 * count + i * n : 2 * count + (i + 1) * n]
    result = bytearray()
    cursor = 0
    for size in sizes:
        result.extend(size.to_bytes(2, "little"))
        result.extend(rows[cursor : cursor + 13 * size])
        cursor += 13 * size
    return bytes(result)


def _zip(path, files, method=ZIP_DEFLATED):
    with ZipFile(path, "w") as archive:
        for name, blob in sorted(files.items()):
            archive.writestr(ZipInfo(name), blob, compress_type=method)


def package(root, identity, rows, info):
    missing = verify_schedule(rows, identity)
    if (info["status"] == "PASS") == bool(missing):
        raise ValueError("Bad completion status")
    core, optional, panel = {}, {}, {}
    for key, row in rows.items():
        spec, work = row["job"], root / "jobs" / key
        if row != completed(work, key, spec, identity):
            raise ValueError("Uncommitted result")
        core[key + "/job.json"] = encode(row)
        if spec["stage"] < 3:
            continue
        target = (
            panel
            if spec["stage"] < 5
            else optional
            if key == "confirm-source-quality"
            else core
        )
        raw = (work / "vis.bin").read_bytes()
        target[key + "/vis.cols"] = columns(raw, PANELS[spec["stage"]])
        if spec["stage"] == 5:
            blob = (work / "native.bin").read_bytes()
            if len(blob) > NATIVE_BYTES:
                raise ValueError("Native predictions exceed policy")
            target[key + "/native.bin"] = blob
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path, spare = Path(tmp) / RESULT, Path(tmp) / CONTROL
        # Always include all metrics. Drop the additional selection observations first.
        for with_panel, with_control, method in (
            (True, True, ZIP_DEFLATED),
            (False, True, ZIP_DEFLATED),
            (False, False, ZIP_STORED),
        ):
            files = dict(core)
            if with_control:
                files.update(optional)
            elif optional:
                _zip(spare, optional)
            if with_panel:
                files.update(panel)
            receipt = dict(
                info,
                format="vv-field-lab-results/1",
                kit_sha256=identity,
                inputs={
                    "train": DATASETS["train"],
                    "val": DATASETS["val"],
                    "kit09": MANIFEST09,
                    "parent": SOURCE,
                    "recipe": RECIPE,
                    "wheel": WHEEL,
                },
                panel_d=bool(with_panel and panel),
                control_sha256=sha(spare) if spare.exists() else None,
                files={k: digest(v) for k, v in files.items()},
            )
            files["receipt.json"] = encode(receipt)
            if len(files["receipt.json"]) > RECEIPT_CAP:
                raise ValueError("Receipt overflow")
            _zip(path, files, method)
            if path.stat().st_size <= MAIL:
                break
        unpack(path, identity, control=spare if spare.exists() else None)
        if spare.exists():
            spare.replace(root / CONTROL)
        path.replace(root / RESULT)
    return sha(root / RESULT)


def unpack(path, identity, *, control=None):
    if path.stat().st_size > MAIL:
        raise ValueError("Oversized handoff")
    with ZipFile(path) as z:
        names = inventory(z, COUNT + 15, VIS_BYTES)
        if (
            z.getinfo("receipt.json").file_size > RECEIPT_CAP
            or sum(i.file_size for i in z.infolist()) > 24 * 2**20
        ):
            raise ValueError("Oversized payload")
        raw = z.read("receipt.json")
        receipt = json.loads(raw)
        if (
            encode(receipt) != raw
            or receipt["format"] != "vv-field-lab-results/1"
            or receipt["kit_sha256"] != identity
            or receipt["status"] not in ("PASS", "PARTIAL")
            or receipt["inputs"]
            != {
                "train": DATASETS["train"],
                "val": DATASETS["val"],
                "kit09": MANIFEST09,
                "parent": SOURCE,
                "recipe": RECIPE,
                "wheel": WHEEL,
            }
            or names != receipt["files"].keys() | {"receipt.json"}
        ):
            raise ValueError("Unexpected handoff identity")
        files = {k: z.read(k) for k in receipt["files"]}
        if any(digest(v) != receipt["files"][k] for k, v in files.items()):
            raise ValueError("Corrupt result member")
    rows = {}
    for name, blob in files.items():
        if name.endswith("/job.json"):
            if len(blob) > max(CAPS):
                raise ValueError("Oversized report")
            row = json.loads(blob)
            if encode(row) != blob:
                raise ValueError("Noncanonical report")
            rows[name.removesuffix("/job.json")] = row
    missing = verify_schedule(rows, identity)
    failed = receipt["failed"]
    if (
        (receipt["status"] == "PASS") == bool(missing)
        or not isinstance(failed, dict)
        or set(failed) != missing
        and not (
            set(failed) == {"val"}
            and missing
            and all(k.startswith("confirm-") for k in missing)
        )
    ):
        raise ValueError("Bad failure list")
    if len(rows) >= sum(COUNTS[:5]):
        if receipt["selection"] != decision(rows) or not re.fullmatch(
            "[0-9a-f]{64}", receipt["model_sha256"]
        ):
            raise ValueError("Wrong deployment selection")
    elif receipt["selection"] is not None or receipt["model_sha256"] is not None:
        raise ValueError("Premature model selection")
    extra = receipt["control_sha256"]
    if extra is not None and (
        "confirm-source-quality" not in rows or not re.fullmatch("[0-9a-f]{64}", extra)
    ):
        raise ValueError("Unexpected supplemental receipt")
    if control:
        if control.stat().st_size > MAIL or sha(control) != extra:
            raise ValueError("Bad supplement digest")
        with ZipFile(control) as z:
            names = inventory(z, 2, VIS_BYTES)
            if (
                names
                != {"confirm-source-quality/" + x for x in ("vis.cols", "native.bin")}
                or names & files.keys()
            ):
                raise ValueError("Wrong supplemental files")
            files.update({k: z.read(k) for k in names})
    expected = {key + "/job.json" for key in rows}
    evidence = {}
    for key, row in rows.items():
        stage, r = row["job"]["stage"], row["report"]
        if stage < 3 or (stage < 5 and not receipt["panel_d"]):
            continue
        if key == "confirm-source-quality" and extra and not control:
            continue
        name = key + "/vis.cols"
        expected.add(name)
        raw = restore_columns(files[name], PANELS[stage])
        if digest(raw) != r["vis_sha256"]:
            raise ValueError("Wrong VisDrone data")
        evidence[key + "/vis.bin"] = raw
        if stage == 5:
            name = key + "/native.bin"
            expected.add(name)
            if (
                len(files[name]) > NATIVE_BYTES
                or digest(files[name]) != r["native_sha256"]
            ):
                raise ValueError("Wrong native data")
            evidence[name] = files[name]
    if expected != files.keys():
        raise ValueError("Unexpected handoff files")
    return receipt, rows, evidence
