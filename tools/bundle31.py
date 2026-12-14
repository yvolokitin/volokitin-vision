"""Bounded Pilot 31 artifacts. Only known, hashed payloads can enter a return."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.night09 import sha, read, save

APP = "VV-Pilot31.zip"
RESULT = "VV-Pilot31-results.zip"
ENTRY = b"from tools.launch31 import main\nmain()\n"
MAIL = 15 * 2**20
META_LIMIT = 80 * 1024
BOX_LIMIT = 648491
RECEIPT_LIMIT = 128 * 1024
COUNT = 21
# Each member has <256 bytes of local header, central directory and filename.
assert COUNT * (BOX_LIMIT + META_LIMIT + 512) + RECEIPT_LIMIT + 512 < MAIL


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def plan():
    from benchmarks import rf31, lab31
    rf, lab = rf31.jobs(), lab31.jobs()
    if (len(rf) != 9 or len(lab) != 12 or any(not re.fullmatch(r"rf-[a-z0-9-]+", k) for k in rf)
            or any(not re.fullmatch(r"lab-[a-z0-9-]+", k) for k in lab)):
        raise ValueError("Unexpected job matrix")
    return {**rf, **lab}


def inventory(z, max_files, max_size):
    names = z.namelist()
    if (len(names) != len(set(names)) or len(names) > max_files or
            any(i.file_size > max_size or i.filename != i.orig_filename or i.is_dir()
                or i.flag_bits & 1 or i.compress_type not in (ZIP_STORED, ZIP_DEFLATED)
                for i in z.infolist())):
        raise ValueError("Invalid archive members")
    return set(names)


def check_app(path):
    with ZipFile(path) as z:
        names = inventory(z, 128, 2**20)
        required = {"__main__.py", "kit.json", "plan.json", "LICENSE", "tools/launch31.py",
                    "tools/bundle31.py", "benchmarks/evidence31.py", "benchmarks/rf31.py",
                    "benchmarks/lab31.py", "benchmarks/protocol31.md"}
        if not required <= names or z.read("__main__.py") != ENTRY:
            raise ValueError("Invalid application")
        files = {k: digest(z.read(k)) for k in names - {"kit.json"}}
        if z.read("kit.json") != encode(dict(format="vv-pilot31/1", files=files)):
            raise ValueError("Changed application")
        jobs = json.loads(z.read("plan.json"))
        if len(jobs) != COUNT or any(not re.fullmatch(r"(lab|rf)-[a-z0-9-]+", k) for k in jobs):
            raise ValueError("Invalid schedule")
    return sha(path), jobs


def _write(path, raw):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(raw)
    os.replace(f.name, path)


def store(work, meta, raw):
    """The commit marker is written last. Partial jobs keep their own resume state."""
    row = encode(dict(meta, boxes_sha256=digest(raw)))
    if len(raw) > BOX_LIMIT or len(row) > META_LIMIT:
        raise ValueError("Evidence exceeds mail budget")
    _write(work/"boxes.bin", raw)
    _write(work/"job.json", row)
    save(work/"complete.json", dict(job=digest(row), boxes=digest(raw)))


def completed(work, name, spec, kit_sha):
    marker = work/"complete.json"
    if not marker.exists():
        return False
    expected = dict(job=sha(work/"job.json"), boxes=sha(work/"boxes.bin"))
    row = read(work/"job.json")
    if (read(marker) != expected or row["name"] != name or row["spec"] != spec
            or row["kit_sha256"] != kit_sha or row["boxes_sha256"] != expected["boxes"]
            or (name.startswith("lab-") and
                (sha(work/"model.pt") != row["report"]["checkpoint_sha256"]
                 or sha(work/"model.f32") != row["report"]["f32_sha256"]))):
        raise ValueError(f"Untrusted cached job {name}. Preserve this directory and use a new --work")
    return True


def groups(keys, jobs):
    """Include only complete, predeclared groups, without looking at quality."""
    for seed in (42, 17, 91):
        names = sorted(k for k in jobs if k.startswith("lab-") and jobs[k]["seed"] == seed)
        if len(names) == 4 and set(names) <= set(keys):
            yield names


def package(root, identity, jobs, receipt):
    payload = {}
    finished = []
    for key, spec in jobs.items():
        folder = root/"jobs"/key
        if not completed(folder, key, spec, identity):
            continue
        finished.append(key)
        for file, cap in (("job.json", META_LIMIT), ("boxes.bin", BOX_LIMIT)):
            path = folder/file
            if path.stat().st_size > cap:
                raise ValueError("Oversized evidence")
            payload[f"{key}/{file}"] = path.read_bytes()
    receipt = dict(receipt, format="vv-pilot31-results/1", completed=finished, kit_sha256=identity)
    optional = list(groups(finished, jobs))
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)/RESULT
        for n in range(len(optional), -2, -1):
            models = [k for group in optional[:max(n, 0)] for k in group]
            files = dict(payload)
            for k in models:
                files[f"{k}/model.f32"] = (root/"jobs"/k/"model.f32").read_bytes()
            receipt.update(models=models, files={k: digest(v) for k, v in files.items()})
            files["receipt.json"] = encode(receipt)
            if len(files["receipt.json"]) > RECEIPT_LIMIT or len(jobs) != COUNT:
                raise ValueError("Bad return size or plan")
            compression = ZIP_DEFLATED if n >= 0 else ZIP_STORED
            with ZipFile(path, "w", compression) as z:
                for name, raw in files.items():
                    z.writestr(name, raw)
            if path.stat().st_size <= MAIL:
                break
        if path.stat().st_size > MAIL:
            raise ValueError("Mail budget exceeded")
        with ZipFile(path) as z:
            if z.testzip() is not None or any(z.read(k) != v for k, v in files.items()):
                raise ValueError("Failed package verification")
        path.replace(root/RESULT)
    return sha(root/RESULT)


def unpack_result(path, identity, jobs):
    """Read as data only. No imports, pickle, extraction or model loading."""
    if path.stat().st_size > MAIL:
        raise ValueError("Oversized result")
    with ZipFile(path) as z:
        names = inventory(z, 2*COUNT+13, BOX_LIMIT)
        if z.getinfo("receipt.json").file_size > RECEIPT_LIMIT:
            raise ValueError("Oversized receipt")
        receipt = json.loads(z.read("receipt.json"))
        keys = receipt["completed"]
        if (receipt["format"] != "vv-pilot31-results/1" or receipt["kit_sha256"] != identity
                or receipt["status"] not in ("PASS", "PARTIAL")
                or len(set(keys)) != len(keys) or not set(keys) <= jobs.keys()
                or set(receipt["failed"]) != jobs.keys() - set(keys)
                or (receipt["status"] == "PASS") != (set(keys) == jobs.keys())):
            raise ValueError("Invalid receipt or plan")
        expected = {f"{k}/{file}" for k in keys for file in ("job.json", "boxes.bin")}
        optional = list(groups(keys, jobs))
        models = receipt["models"]
        if models not in [[k for group in optional[:n] for k in group] for n in range(len(optional)+1)]:
            raise ValueError("Unexpected group of model weights")
        expected.update(f"{k}/model.f32" for k in models)
        if names != expected | {"receipt.json"} or expected != set(receipt["files"]):
            raise ValueError("Incomplete or unexpected result members")
        raw = {k: z.read(k) for k in expected}
        if any(digest(v) != receipt["files"][k] for k, v in raw.items()):
            raise ValueError("Incorrect file digest")
        rows = {}
        for k in keys:
            blob, data = raw[f"{k}/job.json"], raw[f"{k}/boxes.bin"]
            if len(blob) > META_LIMIT:
                raise ValueError("Oversized record")
            row = json.loads(blob)
            if (row["name"] != k or row["spec"] != jobs[k] or row["kit_sha256"] != identity
                    or row["boxes_sha256"] != digest(data) or encode(row) != blob):
                raise ValueError(f"Invalid record {k}")
            rows[k] = (row, data)
            if k in models and digest(raw[f"{k}/model.f32"]) != row["report"]["f32_sha256"]:
                raise ValueError("Changed weights")
    return receipt, rows
