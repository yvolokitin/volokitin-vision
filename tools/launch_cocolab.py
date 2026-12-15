"""One private offline worker per RTX 3090, with verified COCO data and recovery."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from tools import cocolab_data
from tools import pack_cocolab as kit
from tools.launch29 import detach
from tools.launch31 import schedule
from tools.night09 import available, encode, environment, now, read, save, sha

RESULT = "VV-COCO-Lab-results.zip"


def offline(event, _):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("Training and evaluation are offline")


def evaluator(app, folder):
    """Use only the pinned Linux wheel in this worker's private directory."""
    with ZipFile(app) as z:
        payload = z.read("evaluator.whl")
    if kit.digest(payload) != kit.COCO_WHEEL:
        raise ValueError("Unexpected COCO API")
    with ZipFile(BytesIO(payload)) as z:
        z.extractall(folder)
    sys.path.insert(0, str(folder))
    from pycocotools import mask

    if not Path(mask.__file__).is_relative_to(folder):
        raise ImportError("Unexpected COCO API origin")


def worker(app, name, identity):
    sys.addaudithook(offline)
    if kit.check(app) != identity:
        raise ValueError("Worker received a different kit")
    work = Path.cwd()
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    device = "cuda" if uid else "cpu"
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        folder = Path(tmp)
        if uid:
            evaluator(app, folder)
        import torch

        import volokitin_vision
        from benchmarks import cocolab

        if any(
            not m.__file__.startswith(str(app) + "/")
            for m in (cocolab, volokitin_vision)
        ):
            raise ImportError("Unexpected worker import path")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        versions = cocolab.runtime(device)
        if name == "probe":
            result = cocolab.probe(app, device, folder)
            save(
                work / "probe.json",
                {
                    "uuid": uid,
                    "versions": versions,
                    "probe": result,
                    "kit_sha256": identity,
                },
            )
            return
        if not uid or name not in kit.JOBS or work.name != name:
            raise RuntimeError("COCO training requires a verified GPU and job")
        root = work.parent.parent
        run = read(root / "runs.json")[-1]
        if run["kit_sha256"] != identity or not any(
            row["uuid"] == uid and row["versions"] == versions
            for row in run["cards"].values()
        ):
            raise RuntimeError("Preflight identity changed")
        row = cocolab.trial(app, work, Path(run["data"]), name, device)
        row.update(kit_sha256=identity, job=name, uuid=uid, versions=versions)
        save(work / "complete.json", row)


def invoke(app, root, folder, uid, job, identity, fd):
    if folder.is_symlink() or folder.parent.is_symlink():
        raise ValueError("Invalid job folder")
    folder.mkdir(exist_ok=True, parents=True)
    env = environment(root, uid)
    with (folder / "worker.log").open("ab") as log:
        print(now(), job, uid, file=sys.stdout, flush=True)
        cmd = [
            sys.executable,
            "-I",
            "-B",
            "-u",
            str(app),
            "worker",
            "--job",
            job,
            "--expected",
            identity,
        ]
        proc = subprocess.run(
            cmd,
            check=False,
            cwd=folder,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            pass_fds=(fd,) if fd is not None else (),
        )
    if proc.returncode:
        with (folder / "worker.log").open("rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 1300))
            tail = f.read().decode(errors="replace").strip()
        raise RuntimeError(f"{folder}/worker.log exit {proc.returncode}\n{tail}")


def preflight(app, root, identity, gpus, fd):
    candidates = available(gpus)

    def test(index):
        uid, driver = candidates[index]
        folder = root / "probe" / index
        invoke(app, root, folder, uid, "probe", identity, fd)
        row = read(folder / "probe.json")
        if (
            row["uuid"] != uid
            or row["kit_sha256"] != identity
            or len(row["probe"]["loss"]) != 2
        ):
            raise ValueError(f"GPU {index} preflight failed")
        return dict(**row, driver=driver)

    with ThreadPoolExecutor(len(candidates)) as pool:
        futures = {idx: pool.submit(test, idx) for idx in candidates}
        cards = {}
        for idx, future in futures.items():
            try:
                cards[idx] = future.result()
            except (OSError, ValueError, RuntimeError) as exc:
                if gpus != "auto":
                    raise
                print("Excluded GPU", idx, str(exc), flush=True)
        if not cards:
            raise RuntimeError("No GPU passed preflight")
        return cards


def completed(folder, job, identity):
    path = folder / "complete.json"
    if not path.exists():
        return None
    row = read(path)
    kit.validate(row, job, identity)
    for n, h in row["files"].items():
        if sha(folder / n) != h:
            raise ValueError(f"Changed artifact {job}/{n}")
    if (
        sha(folder / "fit" / f"step-{kit.STEPS}.pt") != row["source_sha256"]
        or sha(folder / "fit" / "options.json") != row["options_sha256"]
        or sha(folder / "speed.json") != row["speed_sha256"]
    ):
        raise ValueError(f"Changed metadata or final weights for {job}")
    return row


def deliver(root, identity):
    payload = {
        "plan.json": encode(kit.plan()),
        "runs.json": encode(read(root / "runs.json")),
    }
    for name in kit.JOBS:
        work = root / "jobs" / name
        row = completed(work, name, identity)
        if row is None:
            raise RuntimeError(f"Missing completed job {name}")
        for key in (
            "complete.json",
            "speed.json",
            "fit/options.json",
            "fit/loss.jsonl",
        ):
            payload[f"{name}/{key}"] = (work / key).read_bytes()
    # One predeclared candidate fits in the mail budget together with every
    # score, training history and timing sample. Other streams stay on disk.
    proof = "wide-rank/VV-COCO-wide-rank.bin"
    payload[proof] = (root / "jobs" / proof).read_bytes()
    receipt = {
        "kit_sha256": identity,
        "files": {k: kit.digest(v) for k, v in payload.items()},
    }
    payload["receipt.json"] = encode(receipt)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / RESULT
        kit.archive(stage, payload)
        os.replace(stage, root / RESULT)
    return sha(root / RESULT)


def progress(folder):
    log = folder / "fit" / "loss.jsonl"
    if not log.is_file():
        return "preparing inputs"
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 8192))
        lines = f.readlines()
    valid = []
    for line in reversed(lines):
        try:
            row = json.loads(line)
            valid.append((row["step"], row["seconds"], row["loss"]))
        except (ValueError, TypeError, KeyError):
            continue
        if len(valid) == 1 and row["step"] == kit.STEPS:
            return f"{kit.STEPS}/{kit.STEPS} finalizing and scoring"
        if len(valid) > 1 and (
            row["seconds"] >= valid[-2][1] or row["step"] >= valid[-2][0]
        ):
            valid.pop()
            break
    if not valid:
        return "waiting for training log"
    step, seconds, loss = valid[0]
    eta = ""
    if len(valid) > 1:
        rate = (step - valid[-1][0]) / (seconds - valid[-1][1])
        eta = f" {rate:.2f} steps/s, ~{(kit.STEPS - step) / rate / 3600:.2f} h of training left on this job"
    return f"{step}/{kit.STEPS} loss {loss:.4f}" + eta


def status(root):
    if not (root / "status.json").is_file():
        print("No run yet.", root)
        return
    row = read(root / "status.json")
    state = row["status"]
    if state == "RUNNING":
        with (root / "run.lock").open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                state = "INTERRUPTED"
    if state == "PASS" and sha(root / RESULT) != row["result_sha256"]:
        raise ValueError("Changed result file")
    print(state, row["stage"], f"{len(row['done'])}/{len(kit.JOBS)}", row["at"])
    for gpu, name in row["active"].items():
        print("GPU", gpu, name, progress(root / "jobs" / name))
    for job in row["done"]:
        trial = read(root / "jobs" / job / "complete.json")
        m = trial["evaluation"]["metrics"]
        print(f"{job:10} AP {m['AP']:.2f}  AP50 {m['AP50']:.2f}  AP75 {m['AP75']:.2f}")
    if row["failed"]:
        print(row["failed"])
    if state == "PASS":
        print(root / RESULT, row["result_sha256"])
    print("Log", root / "run.log")


def space_needed(root, done):
    remaining = 2**31
    for job in kit.JOBS:
        if job in done:
            continue
        folder = root / "jobs" / job / "fit"
        used = 0
        if (folder / "resume.pt").is_file() or (folder / "recipe.json").is_file():
            for step in range(kit.TRAIN["save"], kit.STEPS + 1, kit.TRAIN["save"]):
                p = folder / f"step-{step}.pt"
                if p.is_file() and not p.is_symlink():
                    used += min(40 * 2**20, p.stat().st_size)
        remaining += 3 * 2**30 - used
    return remaining


def field_lab_finished(folder):
    """Observe the preceding queue without starting a worker or editing its files."""
    with (folder / "run.lock").open("rb") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        row = read(folder / "status.json")
        if (
            row["status"] != "PASS"
            or row["active"]
            or row["failed"]
            or len(set(row["done"])) != 214
            or sha(folder / "VV-Field-Lab-results.zip") != row["result_sha256"]
        ):
            raise RuntimeError(
                "Field Lab stopped without a verified PASS 214/214. Check its status."
            )
    return True


def supervise(app, root, args, fd):
    identity = kit.check(app)
    marker = root / "kit.sha256.json"
    if marker.exists():
        if read(marker) != identity:
            raise ValueError("Use the original kit for this directory")
    else:
        if any(p.name != "run.lock" for p in root.iterdir()):
            raise ValueError("Expected a fresh COCO Lab directory")
        save(marker, identity)
    done = [j for j in kit.JOBS if completed(root / "jobs" / j, j, identity)]
    stage = "preflight"

    def update(active, failed, state="RUNNING", result=None):
        save(
            root / "status.json",
            {
                "status": state,
                "at": now(),
                "stage": stage,
                "active": active,
                "done": done,
                "failed": failed,
                "result_sha256": result,
            },
        )

    if len(done) == len(kit.JOBS):
        stage = "complete"
        update({}, {}, "PASS", deliver(root, identity))
        return
    if (
        platform.system() != "Linux"
        or platform.machine() != "x86_64"
        or sys.version_info[:2] != (3, 12)
    ):
        raise RuntimeError("Use the workstation's Linux x86_64 Python 3.12 environment")
    previous = Path.home() / "vv-field-lab"
    queued = args.command == "after-field-lab" and not field_lab_finished(previous)
    if queued:
        stage = "waiting for Field Lab"
        print(
            "Queued until Field Lab exits with PASS 214/214. No GPUs reserved.",
            flush=True,
        )
        update({}, {})
        if not detach(root):
            return
    try:
        if queued:
            while not field_lab_finished(previous):
                time.sleep(30)
                update({}, {})
            stage = "preflight"
            update({}, {})
        cards = preflight(app, root, identity, args.gpus, fd)
        if args.command == "check":
            print("PASS preflight, GPUs", sorted(cards), "No training queued")
            return
        print(
            "PASS preflight, GPUs", sorted(cards), "prior jobs", len(done), flush=True
        )
        stage = "COCO data"
        update({}, {})
        if (
            not queued
            and args.command in ("start", "after-field-lab")
            and not detach(root)
        ):
            return
        data = cocolab_data.prepare(root, args.cache, offline=args.offline)
        required = space_needed(root, done)
        if shutil.disk_usage(root).free < required:
            raise OSError(
                "Allow up to 14 GiB for training and reports in addition to COCO"
            )
        history = root / "runs.json"
        runs = read(history) if history.exists() else []
        runs.append(
            {"start": now(), "kit_sha256": identity, "data": str(data), "cards": cards}
        )
        save(history, runs)
        stage = "COCO-80"

        def execute(index, card, job):
            work = root / "jobs" / job
            invoke(app, root, work, card["uuid"], job, identity, fd)
            if completed(work, job, identity) is None:
                raise RuntimeError(f"Incomplete trial {job}")

        failed = schedule(root, kit.JOBS, done, cards, None, execute, update)
        if failed:
            update({}, failed, "PARTIAL")
            print("PARTIAL", failed, flush=True)
            return 1
        stage = "complete"
        result = deliver(root, identity)
        update({}, {}, "PASS", result)
        print("PASS", len(done), root / RESULT, result, flush=True)
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        subprocess.SubprocessError,
        KeyboardInterrupt,
    ) as exc:
        update({}, {"supervisor": str(exc)[:700]}, "ERROR")
        traceback.print_exc()
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        choices=(
            "start",
            "after-field-lab",
            "run",
            "check",
            "check-cpu",
            "status",
            "worker",
        ),
        default="start",
    )
    parser.add_argument("--work", type=Path, default=Path.home() / "vv-coco-lab")
    parser.add_argument("--cache", type=Path, default=Path.home() / "vv-datasets")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    parser.add_argument("--expected", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.work.expanduser().absolute()
    args.cache = args.cache.expanduser().absolute()
    app = Path(sys.argv[0]).resolve()
    if args.command == "status":
        return status(root)
    if args.command == "worker":
        return worker(app, args.job, args.expected)
    if args.command == "check-cpu":
        with tempfile.TemporaryDirectory() as tmp:
            check = Path(tmp)
            invoke(app, check, check / "probe", "", "probe", kit.check(app), None)
            print("PASS CPU only", read(check / "probe" / "probe.json"))
            return
    if root.is_symlink():
        parser.error("Expected a private work directory")
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (root / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("COCO Lab is already running")
        return supervise(app, root, args, lock.fileno())
