"""One detached VV Field Lab continuation queue. All model workers are offline."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from tools import fieldlab_bundle as bundle
from tools import launch32
from tools.launch29 import detach
from tools.launch31 import schedule
from tools.night09 import available, environment, now, read, save, sha


def worker(args):
    import platform
    from importlib.metadata import version

    def offline(event, _):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("Offline workers only")

    sys.addaudithook(offline)
    import torch

    import volokitin_vision
    from benchmarks import fieldlab_data, fieldlab_eval, fieldlab_train

    app, work = Path(sys.path[0]), Path.cwd()
    if any(
        not m.__file__.startswith(str(app) + "/")
        for m in (volokitin_vision, fieldlab_eval, fieldlab_data, fieldlab_train)
    ):
        raise ValueError("Unexpected module outside this kit")
    fingerprint = bundle.check_app(app)
    if fingerprint != args.expected:
        raise ValueError("Changed application")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.job in ("train", "val"):
        if (
            fieldlab_data.vis.index_frames(args.work, args.job)
            != bundle.INDEX[args.job]
        ):
            raise ValueError("Unexpected VisDrone index")
        if args.job == "train":
            fieldlab_data.partition(
                *fieldlab_data.vis.read_index(args.work, "train", bundle.INDEX["train"])
            )
        return
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    device = "cuda:0" if uid else "cpu"
    if uid:
        if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Expected one BF16-capable GPU per worker")
        props = torch.cuda.get_device_properties(0)
        if props.name != "NVIDIA GeForce RTX 3090" or str(
            props.uuid
        ).lower().removeprefix("gpu-") != uid.lower().removeprefix("gpu-"):
            raise RuntimeError("RTX 3090 identity mismatch")
    versions = {k: version(k) for k in ("torchvision", "numpy", "pillow")}
    versions.update(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
    )
    if args.job == "probe":
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            result = fieldlab_eval.probe(app, Path(tmp), device)
        save(work / "probe.json", {"versions": versions, "probe": result, "uuid": uid})
        return
    cards = read(args.work / "runs.json")[-1]["cards"]
    if not uid or not any(
        c["uuid"] == uid and c["versions"] == versions for c in cards.values()
    ):
        raise RuntimeError("Worker differs from CUDA preflight")
    job = read(work / "spec.json")
    if (
        bundle.digest(bundle.encode(job)) != args.spec_hash
        or work != args.work / "jobs" / args.job
    ):
        raise ValueError("Changed job specification")
    identity = {"kit_sha256": fingerprint, "job": job, "versions": versions}
    start = now()
    report = fieldlab_eval.trial(app, args.work, work, args.kit09, identity, device)
    row = dict(
        name=args.job,
        uuid=uid,
        started=start,
        finished=now(),
        report=report,
        **identity,
    )
    bundle.store(work, row)
    # Never remove the only recovery point for a job without a durable completion marker.
    (work / "training.pt").unlink(missing_ok=True)
    print(now(), "Completed", args.job, "AP", report["metrics"]["ap"], flush=True)


def invoke(app, args, identity, name, uid, work, fd, job=None):
    if work.is_symlink() or work.parent.is_symlink():
        raise ValueError("Unexpected worker symlink")
    work.mkdir(parents=True, exist_ok=True)
    env = environment(work, uid)
    env.update(
        TMPDIR=str(work),
        TRITON_CACHE_DIR=str(work / "cache/triton"),
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
    )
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
    if job is not None:
        save(work / "spec.json", job)
        command += ["--spec-hash", bundle.digest(bundle.encode(job))]
    with (work / "worker.log").open("ab") as log:
        subprocess.run(
            command,
            cwd=work,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(fd,),
            timeout=1800 if job is None else 12 * 3600,
            check=True,
        )


def probes(app, args, identity, fd):
    candidates = {"cpu": ("", "")} if args.cpu_check else available(args.gpus)

    def test(index):
        uid, driver = candidates[index]
        folder = args.work / "probes" / index
        try:
            invoke(app, args, identity, "probe", uid, folder, fd)
            record = read(folder / "probe.json")
            if (
                not isinstance(record, dict)
                or record.get("uuid") != uid
                or not isinstance(record.get("probe"), dict)
                or record["probe"].get("resumed") is not True
            ):
                raise ValueError("Failed preflight identity")
            return dict(record, driver=driver)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print("Probe failed", str(exc)[:240], folder / "worker.log", flush=True)
            return None

    with ThreadPoolExecutor(len(candidates)) as pool:
        return {
            key: result
            for key, result in zip(candidates, pool.map(test, candidates), strict=True)
            if result
        }


def forecast(done, active, slots):
    """Report only the active stage, as later stages can select different shapes and kernels."""
    timed = [p for p in active.values() if p.get("steps_per_second", 0) > 0]
    if not slots or not timed:
        return None
    stage = bundle.STAGES.index(next(iter(active)).split("-")[0])
    count = bundle.COUNTS[stage] - sum(
        key.startswith(bundle.STAGES[stage] + "-") for key in done
    )
    speed = statistics.median(p["steps_per_second"] for p in timed)
    remaining = count * bundle.STEPS[stage] - sum(p["step"] for p in active.values())
    if not count:
        return None
    return remaining / (speed * min(count, slots) * 3600)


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
        folder = root / "jobs" / key
        print("GPU", gpu, key, folder / "worker.log")
        if (folder / "progress.json").is_file():
            p = active[key] = read(folder / "progress.json")
            rate = p.get("steps_per_second")
            timing = f"  {rate:.2f} steps/s" if rate else ""
            print(f"    {p['phase']} {p['step']}/{p['steps']}{timing}  {p['updated']}")
        log = folder / "worker.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 4096))
                lines = stream.read().decode(errors="replace").strip().splitlines()
            if lines:
                print("    " + lines[-1][-230:])
    if state == "RUNNING":
        complete_steps = sum(
            bundle.STEPS[i]
            for i in range(4)
            for name in row["done"]
            if name.startswith(bundle.STAGES[i] + "-")
        )
        progress = complete_steps + sum(r["step"] for r in active.values())
        print(
            f"Optimizer steps {progress:,}/{bundle.UPDATES:,}  {100 * progress / bundle.UPDATES:.1f}%"
        )
        estimate = forecast(row["done"], active, row["slots"])
        if estimate is not None:
            print(
                f"Approx. {estimate:.2f} h of training LEFT IN THIS STAGE, excluding evaluation and waits."
            )
    if row["failed"]:
        print("Failed", row["failed"])
    if row.get("result_sha256"):
        path = root / bundle.RESULT
        if sha(path) != row["result_sha256"]:
            raise ValueError("Result changed after packaging")
        print("Return", path, path.stat().st_size, "bytes", row["result_sha256"])
        with ZipFile(path) as z:
            receipt = json.loads(z.read("receipt.json"))
        for key, name, message in (
            ("control_sha256", bundle.CONTROL, "Also return"),
            ("model_sha256", bundle.MODEL, "Deployable candidate"),
        ):
            if receipt[key]:
                if sha(root / name) != receipt[key]:
                    raise ValueError("Changed artifact " + name)
                print(
                    message,
                    root / name,
                    (root / name).stat().st_size,
                    "bytes",
                    receipt[key],
                )
        if receipt["selection"]:
            lock = receipt["selection"]
            print("Panel D", lock["winner"], "ahead of parent:", lock["ahead_on_d"])


def resume(root, identity):
    rows = {}
    for stage in range(len(bundle.STAGES)):
        jobs = bundle.stage_jobs(stage, rows)
        for key, job in jobs.items():
            row = bundle.completed(root / "jobs" / key, key, job, identity)
            if row:
                rows[key] = row
        if not jobs.keys() <= rows.keys():
            break
    return rows


def lock_model(root, app, rows):
    choice = bundle.decision(rows)
    file = root / "selection.json"
    if file.exists() and read(file) != choice:
        raise ValueError("Locked decision mismatch")
    if not file.exists():
        save(file, choice)
    key = choice["winner"]
    payload = (root / "jobs" / key / "weights.bin").read_bytes()
    if bundle.digest(payload) != choice["weight_sha256"]:
        raise ValueError("Changed deployable payload")
    digest = bundle.deploy(
        app, root / bundle.MODEL, payload, rows[key]["report"]["checkpoint_sha256"]
    )
    return choice, digest


def dataset_root(args, split):
    filename = f"VisDrone2019-DET-{split}.zip"
    old = Path.home() / "vv-pilot32"
    if (
        (old / filename).is_file()
        and not (args.datasets / filename).exists()
        and not (args.datasets / "raw" / filename).exists()
    ):
        return old
    return args.datasets


def supervise(args, app, fd):
    root, kit = args.work, args.kit09
    if root.is_relative_to(kit) or kit.is_relative_to(root):
        raise ValueError("Use a workspace separate from Pilot 09")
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
    complete = not bundle.verify_schedule(rows, identity)
    if (
        complete
        and (root / "status.json").exists()
        and read(root / "status.json")["status"] == "PASS"
    ):
        try:
            return status(root)
        except (ValueError, FileNotFoundError):
            print("Rebuilding verified handoff from completed jobs", flush=True)
    launch32.check_inputs(kit)
    bytes_needed = (
        256 * 2**20
        if complete
        else max(
            4 * 2**30,
            18 * 2**30
            - len(rows) * 37 * 2**20
            - (3 * 2**30 if (root / "train-index.json").exists() else 0),
        )
    )
    if args.command != "check" and shutil.disk_usage(root).free < bytes_needed:
        raise OSError(
            f"Please reserve {bytes_needed / 2**30:.1f} GiB of free disk space"
        )
    if (
        args.offline
        and not complete
        and not (root / "data/VisDrone2019-DET-train").is_dir()
    ):
        launch32.archive(root, dataset_root(args, "train"), "train", offline=True)
    if not complete and not (root / "data/VisDrone2019-DET-val").is_dir():
        try:
            launch32.archive(root, dataset_root(args, "val"), "val", offline=True)
        except FileNotFoundError:
            if args.offline:
                print(
                    "Validation is missing. Supply VisDrone2019-DET-val.zip before confirmation in",
                    args.datasets,
                    flush=True,
                )
            else:
                print(
                    "Will fetch the pinned validation ZIP after selection if still missing.",
                    flush=True,
                )
        except ValueError as exc:
            print(
                "Replace the invalid validation ZIP before confirmation.",
                exc,
                flush=True,
            )
    start = now()
    cards = {} if complete else probes(app, args, identity, fd)
    if not complete and not cards:
        raise RuntimeError(f"No successful probe. Inspect {root}/probes/*/worker.log")
    log = root / "runs.json"
    runs = read(log) if log.exists() else []
    if cards:
        launch32.check_environment(cards, rows, runs)

    def index(split):
        launch32.prepare(root, dataset_root(args, split), split, args.offline)
        invoke(app, args, identity, split, "", root / "index" / split, fd)
        print(now(), "Verified VisDrone", split, flush=True)

    if args.command == "check":
        for split in ("train", "val"):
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
            if shutil.disk_usage(root).free < 2 * 2**30:
                raise OSError("Less than 2 GiB free, preserving active checkpoints")
            try:
                invoke(app, args, identity, key, card["uuid"], work, fd, jobs[key])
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
        selected = model_sha = None
        for stage, stage_name in enumerate(bundle.STAGES):
            if stage == 5:
                # Validation extraction and scoring cannot begin until the choice is durable.
                selected, model_sha = lock_model(root, app, rows)
                print(now(), "Locked deployment", selected, flush=True)
            jobs = bundle.stage_jobs(stage, rows)
            if jobs.keys() <= rows.keys():
                continue
            if stage == 5:
                try:
                    update({}, {})
                    index("val")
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
                    ranking[: bundle.KEEP[stage + 1]],
                    flush=True,
                )
        passed = not bundle.verify_schedule(rows, identity)
        state = "PASS" if passed else "PARTIAL"
        used = {(r["uuid"], bundle.encode(r["versions"])) for r in rows.values()}
        keep = []
        for run in runs:
            keys = {
                (c["uuid"], bundle.encode(c["versions"])) for c in run["cards"].values()
            }
            if used & keys or not rows and not keep:
                keep.append(run)
                used -= keys
        if used:
            raise ValueError("Missing card receipt")
        receipt = {
            "status": state,
            "failed": failed,
            "runs": keep,
            "finished": now(),
            "selection": selected,
            "model_sha256": model_sha,
        }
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
        from tools.verify_fieldlab import main as verify

        del sys.argv[1]
        return verify(Path(sys.argv[0]).resolve(strict=True))
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="See also verify --help"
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
    parser.add_argument("--work", type=Path, default=home / bundle.WORK)
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument(
        "--offline", action="store_true", help="Never fetch a missing VisDrone ZIP"
    )
    for key in ("expected", "job", "spec-hash"):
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
            raise SystemExit("Field Lab is already active. Use status.")
        supervise(args, Path(sys.argv[0]).resolve(strict=True), lock.fileno())
