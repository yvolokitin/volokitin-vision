"""One-command adaptive VV Pyramid search for up to four idle RTX 3090s."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tools import bundle32 as bundle
from tools.launch17 import COUNTS, DATASETS, _members
from tools.launch29 import DOMAINS, MANIFEST09, detach
from tools.launch31 import schedule
from tools.night09 import available, environment, now, read, save, sha

URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/"
LENGTH = {"train": 1549875511, "val": 81638851}


def check_inputs(kit):
    """Only original validation images, labels and manifest are needed from Pilot 09."""
    manifest = kit / "kit.json"
    if sha(manifest) != MANIFEST09:
        raise ValueError("Expected the Pilot 09 manifest")
    files = read(manifest)["files"]
    for domain, count in DOMAINS.items():
        subset = [p for p in files if p.startswith(f"data/{domain}/valid/")]
        if len(subset) != count + 1 or any(sha(kit / p) != files[p] for p in subset):
            raise ValueError(f"Changed Pilot 09 {domain} validation files")


def archive(root, datasets, split, offline):
    """Reuse the read-only cache or fetch one official pinned file to this workspace."""
    name = f"VisDrone2019-DET-{split}.zip"
    for folder in (root, datasets, datasets / "raw", Path.home() / "vv-pilot31"):
        path = folder / name
        if path.exists() or path.is_symlink():
            if sha(path) != DATASETS[split]:
                raise ValueError(f"Bad VisDrone archive: {path}")
            return path
    if offline:
        raise FileNotFoundError(datasets / name)
    print(now(), "GET", URL + name, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp) / name
        subprocess.run(
            [
                "curl",
                "-q",
                "--fail",
                "--location",
                "--proto",
                "=https",
                "--retry",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "30",
                "--max-time",
                "1800",
                "--max-filesize",
                str(LENGTH[split]),
                "--silent",
                "--show-error",
                "--output",
                str(path),
                URL + name,
            ],
            check=True,
            timeout=3600,
        )
        if sha(path) != DATASETS[split]:
            raise ValueError(f"Unexpected VisDrone {split} SHA-256")
        path.rename(root / name)
    return root / name


def prepare(root, datasets, split, offline):
    # The supervisor itself never imports torch and can detach before preparation.
    folder = root / "data" / f"VisDrone2019-DET-{split}"
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Unexpected dataset symlink")
    if folder.is_dir():
        return  # The isolated indexing process verifies every hash before use.
    path = archive(root, datasets, split, offline)
    folder.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp, ZipFile(path) as z:
        for member in _members(z, path.stem, COUNTS[split]):
            local = Path(tmp) / member.filename
            local.parent.mkdir(exist_ok=True, parents=True)
            with z.open(member) as f, local.open("xb") as out:
                shutil.copyfileobj(f, out, length=2**20)
        (Path(tmp) / path.stem).rename(folder)


def worker(args):
    import platform
    from importlib.metadata import version

    def offline(event, _):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("Training and evaluation must be offline")

    sys.addaudithook(offline)
    import torch

    import volokitin_vision
    from benchmarks import evidence31, search32, search32_data, search32_net

    if any(
        not m.__file__.startswith(sys.path[0] + "/")
        for m in (volokitin_vision, evidence31, search32, search32_net, search32_data)
    ):
        raise ValueError("Unexpected import outside the trusted kit")
    app, work = Path(sys.path[0]), Path.cwd()
    fingerprint = bundle.check_app(app)
    if fingerprint != args.expected:
        raise ValueError("Changed application")
    torch.set_num_threads(2 if os.environ.get("CUDA_VISIBLE_DEVICES") else 1)
    torch.set_num_interop_threads(1)
    if args.job in ("train", "val"):
        if search32_data.index_frames(args.work, args.job) != bundle.INDEX[args.job]:
            raise ValueError("Unexpected VisDrone index")
        return
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    device = "cuda:0" if uid else "cpu"
    if uid:
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Expected one BF16-capable RTX GPU")
        props = torch.cuda.get_device_properties(0)
        if props.name != "NVIDIA GeForce RTX 3090" or str(
            props.uuid
        ).lower().removeprefix("gpu-") != uid.lower().removeprefix("gpu-"):
            raise RuntimeError("GPU identity mismatch")
    versions = {k: version(k) for k in ("torchvision", "numpy", "pillow")}
    versions.update(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
    )
    if args.job == "probe":
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            row = search32.probe(Path(tmp), device, bundle.plan()["models"]["p127"])
        save(work / "probe.json", {"versions": versions, "probe": row, "uuid": uid})
        return
    if not uid:
        raise RuntimeError("Station jobs require a visible RTX 3090")
    cards = read(args.work / "runs.json")[-1]["cards"]
    if not any(
        card["uuid"] == uid and card["versions"] == versions for card in cards.values()
    ):
        raise RuntimeError("Worker differs from the preflight environment")
    job = read(work / "spec.json")
    if (
        args.job != f"{bundle.STAGES[job['stage']]}-{job['id']}-{job['seed']}"
        or job["config"] != bundle.plan()["models"][job["id"]]
        or job["steps"] != bundle.STEPS[job["stage"]]
        or job["seed"] not in bundle.SEEDS[job["stage"]]
    ):
        raise ValueError("Unexpected job specification")
    identity = {"kit_sha256": fingerprint, "job": job, "versions": versions}
    start = now()
    report = search32.trial(args.work, work, args.kit09, identity, bundle.INDEX, device)
    row = dict(
        name=args.job,
        uuid=uid,
        started=start,
        finished=now(),
        report=report,
        **identity,
    )
    bundle.store(work, row)
    # Once the durable job marker exists, its model.pt is the complete inference checkpoint.
    (work / "training.pt").unlink(missing_ok=True)
    print("Completed", args.job, "AP", report["metrics"]["ap"], flush=True)


def invoke(app, args, identity, name, uid, work, fd):
    work.mkdir(parents=True, exist_ok=True)
    if work.is_symlink():
        raise ValueError("Refusing worker symlink")
    env = environment(work, uid)
    env.update(TMPDIR=str(work), TRITON_CACHE_DIR=str(work / "cache/triton"))
    command = [
        sys.executable,
        "-I",
        "-B",
        "-u",
        str(app),
        "_worker",
        "--work",
        str(args.work),
        "--kit09",
        str(args.kit09),
        "--expected",
        identity,
        "--job",
        name,
    ]
    limit = 900 if name in ("probe", "train", "val") else 6 * 3600
    with (work / "worker.log").open("ab") as log:
        subprocess.run(
            command,
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(fd,),
            timeout=limit,
            check=True,
        )


def probes(app, args, identity, fd):
    candidates = {"cpu": ("", "")} if args.cpu_check else available(args.gpus)

    def test(index):
        uid, driver = candidates[index]
        work = args.work / "probes" / index
        try:
            invoke(app, args, identity, "probe", uid, work, fd)
            record = read(work / "probe.json")
            if not isinstance(record, dict) or record.get("uuid") != uid:
                raise ValueError("Changed probe ID")
            return dict(record, driver=driver)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print("Probe failed", str(exc)[:240], work / "worker.log", flush=True)
            return None

    with ThreadPoolExecutor(len(candidates)) as pool:
        return {
            k: v
            for k, v in zip(candidates, pool.map(test, candidates), strict=True)
            if v
        }


def estimate(done, active, slots):
    """Use only measured training throughput, allowing for barriers between stages."""
    rates = [
        p["steps_per_second"]
        for p in active.values()
        if p.get("steps_per_second", 0) > 0
    ]
    if not rates or not slots:
        return None
    rate = statistics.median(rates)
    remaining = 0
    for i, stage in enumerate(bundle.STAGES):
        size = bundle.SURVIVORS[i] * len(bundle.SEEDS[i])
        unfinished = size - sum(name.startswith(stage + "-") for name in done)
        if not unfinished:
            continue
        partial = [
            p["step"] for name, p in active.items() if name.startswith(stage + "-")
        ]
        # A future stage may use fewer GPUs than the current stage.
        used = min(unfinished, slots)
        work = unfinished * bundle.STEPS[i] - sum(partial)
        remaining += max(work / used, bundle.STEPS[i] - min(partial, default=0))
    return remaining / (3600 * rate)


def status(root):
    path = root / "status.json"
    if not path.is_file():
        print("No run yet.", root)
        return
    row = read(path)
    state = row["status"]
    if state == "RUNNING":
        with (root / "run.lock").open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                state = "INTERRUPTED"
    print(state, row["stage"], f"{len(row['done'])}/{bundle.COUNT}", row["updated"])
    active = {}
    for gpu, key in row["active"].items():
        log = root / "jobs" / key / "worker.log"
        print(f"GPU {gpu}   {key}   {log}")
        progress = log.parent / "progress.json"
        if progress.is_file():
            p = active[key] = read(progress)
            rate = p.get("steps_per_second")
            timing = f"  {rate:.1f} steps/s" if rate else ""
            print(f"    {p['phase']} {p['step']}/{p['steps']}{timing}  {p['updated']}")
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                lines = stream.read().decode(errors="replace").strip().splitlines()
            if lines:
                print("   ", lines[-1][-230:])
    if state == "RUNNING":
        hours = estimate(row["done"], active, row["slots"])
        if hours is not None and math.isfinite(hours):
            print(
                f"Approx. {hours:.1f} h of training left at measured speed. Excludes evaluations and waits."
            )
    if row["failed"]:
        print("Failed", row["failed"])
    if row.get("result_sha256"):
        path = root / bundle.RESULT
        if sha(path) != row["result_sha256"]:
            raise ValueError("Result changed after packaging")
        print("Return", path, path.stat().st_size, "bytes", row["result_sha256"])
        with ZipFile(path) as z:
            models = json.loads(z.read("receipt.json"))["models"]
            print("Included models:", models)
            if not models:
                for key in row["done"]:
                    if key.startswith("final-") and key.endswith("-42"):
                        print(
                            "For local inference also return",
                            root / "jobs" / key / "model.bin",
                        )


def resume(root, identity):
    rows = {}
    for stage in range(4):
        jobs = bundle.stage_jobs(stage, rows)
        for key, job in jobs.items():
            row = bundle.completed(root / "jobs" / key, key, job, identity)
            if row:
                rows[key] = row
        if not jobs.keys() <= rows.keys():
            break
    return rows


def check_environment(cards, rows, runs):
    reference = next(iter(cards.values()))
    if len({c["uuid"] for c in cards.values()}) != len(cards):
        raise ValueError("Duplicate GPU")
    if any(
        (card["versions"], card["driver"])
        != (reference["versions"], reference["driver"])
        for card in cards.values()
    ):
        raise ValueError("Inconsistent GPU environments")
    if any(r["versions"] != reference["versions"] for r in rows.values()):
        raise ValueError("Keep the original software environment on resume")
    if rows and (
        not runs
        or any(
            c["driver"] != reference["driver"]
            for run in runs
            for c in run["cards"].values()
        )
    ):
        raise ValueError("Missing or changed driver history")


def space_budget(root, complete):
    """Reserve room for remaining work without demanding the original free space again."""
    if complete:
        return 256 * 2**20  # Only the return archive and its temporary version remain.
    indexed = (root / "train-index.json").is_file() and (
        root / "data/VisDrone2019-DET-train"
    ).is_dir()
    return (3 if indexed else 10) * 2**30


def supervise(args, app, fd):
    root, kit = args.work, args.kit09
    if root.is_relative_to(kit) or kit.is_relative_to(root):
        raise ValueError("Keep Pilot 09 separate")
    identity = bundle.check_app(app)
    config = root / "identity.json"
    if config.exists():
        if read(config) != {"kit_sha256": identity}:
            raise ValueError(
                "Different kit. Preserve existing files and use a new --work"
            )
    else:
        if set(root.iterdir()) - {root / "run.lock"}:
            raise ValueError("Use a new empty --work")
        save(config, {"kit_sha256": identity})
    rows = resume(root, identity)
    complete = bundle.verify_schedule(rows, identity)
    if (root / "status.json").exists() and read(root / "status.json")[
        "status"
    ] == "PASS":
        path = root / bundle.RESULT
        if not complete:
            raise ValueError("Completed jobs missing")
        if path.is_file() and sha(path) == read(root / "status.json")["result_sha256"]:
            return status(root)
        if path.exists():
            path.rename(root / f"previous-{time.time_ns()}.zip")
    check_inputs(kit)
    reserve = space_budget(root, complete)
    if shutil.disk_usage(root).free < reserve:
        raise OSError(f"Please reserve {reserve / 2**30:g} GiB of free disk space")
    if (
        args.offline
        and not complete
        and not (root / "data/VisDrone2019-DET-train").is_dir()
    ):
        archive(root, args.datasets, "train", offline=True)
    start = now()
    cards = {} if complete else probes(app, args, identity, fd)
    if not complete and not cards:
        raise RuntimeError(f"No successful probe. Inspect {root}/probes/*/worker.log")
    log = root / "runs.json"
    runs = read(log) if log.exists() else []
    if cards:
        check_environment(cards, rows, runs)

    def index(split):
        prepare(root, args.datasets, split, args.offline)
        invoke(app, args, identity, split, "", root / "index" / split, fd)
        print(now(), "Verified VisDrone", split, flush=True)

    if args.command == "check":
        for split in DATASETS:
            index(split)
        print("PASS check", sorted(cards), "No search jobs launched")
        return
    print("PASS preflight, GPUs", sorted(cards), "prior jobs", len(rows), flush=True)
    done = list(rows)
    stage_name = "preparation"

    def update(active, failed, status="RUNNING", result=None):
        save(
            root / "status.json",
            {
                "status": status,
                "stage": stage_name,
                "done": done,
                "slots": len(cards),
                "updated": now(),
                "active": active,
                "failed": failed,
                "result_sha256": result,
            },
        )

    def run_stage(jobs):
        """Keep callbacks bound to this stage's specifications and completion list."""
        done_here = [key for key in jobs if key in rows]

        def execute(_gpu, card, key):
            work = root / "jobs" / key
            if work.is_symlink():
                raise ValueError("Unexpected job symlink")
            work.mkdir(parents=True, exist_ok=True)
            save(work / "spec.json", jobs[key])
            try:
                invoke(app, args, identity, key, card["uuid"], work, fd)
            except subprocess.SubprocessError:
                if not bundle.completed(work, key, jobs[key], identity):
                    raise
            if not bundle.completed(work, key, jobs[key], identity):
                raise ValueError(f"Incomplete trial {key}")

        def progress(active, errors):
            done[:] = list(rows) + [key for key in done_here if key not in rows]
            update(active, errors)

        failed = schedule(root, jobs, done_here, cards, None, execute, progress)
        for key in done_here:
            rows[key] = bundle.completed(root / "jobs" / key, key, jobs[key], identity)
        done[:] = list(rows)
        return failed

    update({}, {})
    if args.command == "start" and not detach(root):
        return
    try:
        if cards:
            runs.append({"started": start, "cards": cards})
            save(log, runs)
        if not complete:
            index("train")
        failed = {}
        with ThreadPoolExecutor(1) as pool:
            validation = pool.submit(index, "val") if not complete else None
            for stage, stage_name in enumerate(bundle.STAGES):
                jobs = bundle.stage_jobs(stage, rows)
                if jobs.keys() <= rows.keys():
                    continue
                if stage == 3:
                    try:
                        validation.result()
                    except (
                        OSError,
                        ValueError,
                        BadZipFile,
                        subprocess.SubprocessError,
                    ) as exc:
                        failed = {"val": str(exc)[:350]}
                        print(
                            "Missing validation data. Restart after correcting the source.",
                            failed,
                            flush=True,
                        )
                        break
                print(now(), stage_name, len(jobs), "trials", flush=True)
                failed = run_stage(jobs)
                if failed:
                    break
                if stage < 3:
                    ranking = bundle.ranking(stage, rows)
                    save(root / (stage_name + "-ranking.json"), ranking)
                    print(
                        now(),
                        stage_name,
                        "promoted",
                        ranking[: bundle.SURVIVORS[stage + 1]],
                        flush=True,
                    )
        passed = bundle.verify_schedule(rows, identity)
        state = "PASS" if passed else "PARTIAL"
        used = {(r["uuid"], bundle.encode(r["versions"])) for r in rows.values()}
        keep = []
        # Retain the earliest probe of each device and software pair. A subsequent
        # restart must never put the only retained probe after an existing trial.
        for run in runs:
            keys = {
                (card["uuid"], bundle.encode(card["versions"]))
                for card in run["cards"].values()
            }
            if used & keys or not rows and not keep:
                keep.append(run)
                used -= keys
        if used:
            raise ValueError("Missing card receipt")
        receipt = {"status": state, "failed": failed, "runs": keep, "finished": now()}
        digest = bundle.package(root, identity, rows, receipt)
        update({}, failed, state, digest)
        status(root)
        if failed:
            raise SystemExit(2)
    except Exception as exc:
        update({}, {"supervisor": str(exc)[:480]}, "ERROR")
        raise


def main():
    if sys.argv[1:2] == ["verify"]:
        from tools.verify32 import main as verify

        del sys.argv[1]
        return verify(Path(sys.argv[0]).resolve(strict=True))
    if sys.argv[1:2] == ["detector"]:
        # Use the exact same sources to run inference or user fine-tuning on the station.
        bundle.check_app(Path(sys.argv[0]).resolve(strict=True))
        del sys.argv[1]
        from benchmarks.search32_adapter import main as cli

        raise SystemExit(cli())
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="See also 'detector --help' and 'verify --help'."
    )
    home = Path.home()
    parser.add_argument(
        "command",
        nargs="?",
        default="start",
        choices=("start", "run", "check", "status", "_worker"),
    )
    parser.add_argument("--kit09", type=Path, default=home / "vv-pilot09" / "kit")
    parser.add_argument("--datasets", type=Path, default=home / "vv-datasets")
    parser.add_argument("--work", type=Path, default=home / "vv-pilot32")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument(
        "--offline", action="store_true", help="Never fetch a missing VisDrone ZIP"
    )
    for key in ("expected", "job"):
        parser.add_argument("--" + key, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cpu_check and args.command != "check":
        parser.error("--cpu-check requires check")
    for name in ("work", "kit09", "datasets"):
        setattr(args, name, getattr(args, name).resolve())
    if args.command == "_worker":
        return worker(args)
    if args.command == "status":
        return status(args.work)
    if args.command == "start" and sys.platform != "linux":
        parser.error("Background runs require Linux")
    os.umask(0o077)
    args.work.mkdir(exist_ok=True, parents=True)
    with (args.work / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Pilot 32 is already active. Use status.")
        supervise(args, Path(sys.argv[0]).resolve(strict=True), lock.fileno())
