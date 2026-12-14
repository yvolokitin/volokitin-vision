"""Offline CUDA quality collection. Run python -m tools.pilot05_queue from the checkout.

Jobs share host resources. Never compare their latency as a performance benchmark.
Use an installed matching checkout and local RF-DETR Small COCO weights.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from benchmarks.collect import _digest, _validate, verify
from benchmarks.protocol import locked
from volokitin_vision.datasets import load_dataset
from volokitin_vision.detectors.rfdetr.classes import COCO

ROOT = Path(__file__).resolve().parents[1]
COCO_SHA256 = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"
RESULTS = ("manifest.json", "frames.jsonl", "summary.json")


def _hash(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file: {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        # Method insertion order influences warmup order and seeded shuffling.
        json.dump(obj, stream, indent=2, allow_nan=False)


def _annotations(root):
    return {f"{split}/_annotations.coco.json": _hash(root / split / "_annotations.coco.json")
            for split in ("train", "valid")}


def _inputs(root):
    annotations = _annotations(root)
    data = load_dataset(root)
    identities = {(c.category_id, c.name) for c in COCO}
    if any((c.category_id, c.name) not in identities for c in data.categories):
        raise ValueError(f"{root} categories must use COCO IDs and names")
    hashes = {str(f.path.relative_to(root)): _hash(f.path) for f in data.train + data.valid}
    if _annotations(root) != annotations:
        raise ValueError(f"Dataset annotations changed during planning: {root}")
    hashes.update(annotations)
    digest = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    return digest, data, annotations


def _check(folder, job, *, completed):
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Invalid job directory: {folder}")
    checksums = {name: _hash(folder / name) for name in RESULTS}
    if job["include_logs"]:
        checksums["run.log"] = _hash(folder / "run.log")
    receipt = {"sha256": checksums, "input_sha256": job["input_sha256"]}
    if completed and ((folder / "verified.json").is_symlink()
                      or _read(folder / "verified.json") != receipt):
        raise ValueError(f"Changed result files: {folder}")
    meta = _read(folder / "manifest.json")
    frames = [[f["image_id"], f["pixel_sha256"]] for f in meta["frames"]]
    labels = [[f["annotation_ids"], f["truth_xyxy"], f["groups"]] for f in meta["frames"]]
    if (meta["config"] != job["config"] or meta["device"] != "cuda"
            or meta["weights_sha256"] != COCO_SHA256 or frames != job["frames"]
            or _digest(labels) != job["labels_sha256"]
            or meta.get("protocol_sha256") != job["protocol_sha256"]):
        raise ValueError(f"Unexpected result inputs: {folder}")
    if verify(folder) != _read(folder / "summary.json"):
        raise ValueError(f"Invalid summary: {folder}")
    if not completed:
        _write(folder / "verified.json", receipt)


def _worker(gpu, jobs, output, roots, weights):
    for name, job in jobs:
        root = roots[job["dataset"]]
        # Failed attempts remain available for diagnosis, never reused as results.
        tmp = Path(tempfile.mkdtemp(dir=output, prefix=f".{name}-"))
        _write(tmp / "config.json", job["config"])
        argv = [sys.executable, "-m", "benchmarks.collect", "--device", "cuda",
                "--weights", str(weights), "--dataset", str(root),
                "--config", str(tmp / "config.json"), "--output", str(tmp / "result")]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE="1",
                   TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
        print(f"GPU {gpu} start {name}, log {tmp / 'run.log'}", flush=True)
        with (tmp / "run.log").open("x") as log:
            subprocess.run(argv, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        if _annotations(root) != job["annotations"]:
            raise ValueError(f"Dataset annotations changed during collection: {root}")
        if job["include_logs"]:
            (tmp / "run.log").rename(tmp / "result/run.log")
        _check(tmp / "result", job, completed=False)
        (tmp / "result").rename(output / name)
        print(f"GPU {gpu} verified {name}", flush=True)


def _bundle(output, jobs):
    archive = output / "results.zip"
    members = ["queue.json"] + [f"{key}/{f}" for key in jobs for f in (*RESULTS, "verified.json")]
    members.extend(f"{key}/run.log" for key, job in jobs.items() if job["include_logs"])
    if archive.is_symlink():
        raise ValueError("Unexpected archive symlink")
    if archive.exists():
        with ZipFile(archive) as z:
            if z.namelist() != members:
                raise ValueError("Unexpected archive contents")
            for name in members:
                with z.open(name) as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != _hash(output / name):
                        raise ValueError(f"Archive differs from {name}")
        return
    with tempfile.TemporaryDirectory(dir=output) as temp:
        path = Path(temp) / archive.name
        with ZipFile(path, "x", ZIP_DEFLATED) as z:
            for name in members:
                z.write(output / name, name)
        with ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("Invalid archive CRC")
        os.link(path, archive)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", metavar="NAME=PATH", action="append", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot05.json")
    parser.add_argument("--gpus", default="0", help="One to four device indices, e.g. 0,1,2,3")
    parser.add_argument("--splits", nargs="+", choices=("train", "valid"), default=["train", "valid"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-logs", action="store_true",
                        help="Include run.log in private archives. Logs may contain local paths")
    args = parser.parse_args(argv)
    gpus = args.gpus.split(",")
    if (not 1 <= len(gpus) <= 4 or len(set(gpus)) != len(gpus)
            or any(not re.fullmatch("0|[1-9][0-9]*", g) for g in gpus)):
        parser.error("Choose one to four distinct GPU indices")
    if len(set(args.splits)) != len(args.splits):
        parser.error("Repeated split")
    config = _read(args.config)
    _validate(config)
    if config.get("adapter", "rfdetr") != "rfdetr" or any(
        spec["mode"] == "native" for spec in config["methods"].values()
    ):
        parser.error("This queue requires the RF-DETR batch adapter")
    _, protocol_sha256, diagnostic = locked()
    if any({**config, "split": split} == diagnostic for split in args.splits):
        parser.error("Run the latency diagnostic separately on one idle GPU")
    if args.output.is_symlink():
        raise ValueError("Output must not be a symlink")
    output = args.output.resolve()
    weights = args.weights.resolve(strict=True)
    if weights.is_relative_to(output) or args.config.resolve().is_relative_to(output):
        raise ValueError("Keep weights and configuration outside the output directory")
    # Reject corrupt or unrelated models before RF-DETR can try a download.
    if _hash(weights) != COCO_SHA256:
        raise ValueError("Expected the pinned RF-DETR Small COCO weights")
    roots, jobs = {}, {}
    for arg in args.dataset:
        name, sep, path = arg.partition("=")
        if not sep or not path or not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_-]*", name) or name in roots:
            parser.error("Use distinct simple names with --dataset NAME=PATH")
        root = Path(path).resolve(strict=True)
        if output.is_relative_to(root) or root.is_relative_to(output) or root in roots.values():
            raise ValueError("Use separate datasets and a separate output directory")
        roots[name] = root
        digest, data, annotations = _inputs(root)
        for split in args.splits:
            frames = getattr(data, split)
            jobs[f"{name}-{split}"] = dict(
                dataset=name, input_sha256=digest, config={**config, "split": split},
                protocol_sha256=protocol_sha256, include_logs=args.include_logs,
                annotations=annotations,
                labels_sha256=_digest([[f.annotation_ids, f.boxes, dict(f.groups)] for f in frames]),
                frames=[[f.image_id, f.pixel_sha256] for f in frames])
    for i, job in enumerate(jobs.values()):
        job["gpu"] = gpus[i % len(gpus)]
    plan = dict(purpose="quality only, timings not comparable", gpus=gpus, jobs=jobs,
                config_sha256=_hash(args.config.resolve()),
                weights_sha256=COCO_SHA256, collector_sha256=_hash(ROOT / "benchmarks/collect.py"))
    print(plan["purpose"])
    if not args.dry_run and not args.resume:
        output.mkdir(parents=True, exist_ok=False)
        _write(output / "queue.json", plan)
    elif not args.resume and output.exists():
        raise FileExistsError(output)
    if args.dry_run and not args.resume:
        for key, job in jobs.items():
            print(f"GPU {job['gpu']} plan {key}")
        return

    queue = output / "queue.json"
    if queue.is_symlink():
        raise ValueError("Unexpected queue symlink")
    with queue.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if json.load(lock) != plan:
            raise ValueError("Queue inputs changed. Use a new output directory")
        pending = {gpu: [] for gpu in gpus}
        for key, job in jobs.items():
            dest = output / key
            if dest.exists() or dest.is_symlink():
                _check(dest, job, completed=True)
                print(f"Verified, skip {key}")
            else:
                pending[job["gpu"]].append((key, job))
        if args.dry_run:
            for gpu, batch in pending.items():
                for key, _ in batch:
                    print(f"GPU {gpu} plan {key}")
            return
        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            tasks = [pool.submit(_worker, gpu, batch, output, roots, weights)
                     for gpu, batch in pending.items() if batch]
            for task in tasks:
                task.result()
        _bundle(output, jobs)
        print(output / "results.zip")


if __name__ == "__main__":
    main()
