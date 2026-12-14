"""One Pilot 31 handoff. One isolated worker per idle physical GPU."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from tools import bundle31 as bundle
from tools.launch17 import COUNTS, DATASETS, _members
from tools.launch29 import MANIFEST09, RF, check_inputs, detach
from tools.night09 import WEIGHTS, available, environment, now, read, save, sha, still_idle

TRAIN = "VisDrone2019-DET-train.zip"
TRAIN_BYTES = 1549875511
URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/" + TRAIN


def training_zip(raw, root, offline):
    """Reuse the user's cache read-only. Missing data can be fetched to the new workspace."""
    for name in (root/TRAIN, raw/TRAIN):
        if name.exists() or name.is_symlink():
            if sha(name) != DATASETS["train"]:
                raise ValueError(f"Incorrect SHA-256 for {name}")
            return name
    if offline:
        raise FileNotFoundError(raw/TRAIN)
    print(now(), "GET", URL, flush=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path = Path(tmp)/TRAIN
        subprocess.run(["curl", "-q", "--fail", "--location", "--proto", "=https",
                        "--retry", "3", "--retry-all-errors", "--connect-timeout", "30", "--max-time", "1800",
                        "--max-filesize", str(TRAIN_BYTES), "--silent", "--show-error",
                        "--output", str(path), URL], check=True, timeout=3600)
        if sha(path) != DATASETS["train"]:
            raise ValueError("Unexpected VisDrone download digest")
        path.rename(root/TRAIN)
    return root/TRAIN


def prepare(raw, root, offline):
    path = training_zip(raw, root, offline)
    dest = root/"data"
    if dest.is_symlink():
        raise ValueError("Unexpected training symlink")
    reuse = dest.exists()
    with tempfile.TemporaryDirectory(dir=root) as tmp, ZipFile(path) as z:
        target = dest if reuse else Path(tmp)
        expected = set()
        for member in _members(z, path.stem, COUNTS["train"]):
            local = target/member.filename
            expected.add(local)
            if reuse:
                with z.open(member) as f:
                    if sha(local) != hashlib.file_digest(f, "sha256").hexdigest():
                        raise ValueError(f"Changed input {local}")
            else:
                local.parent.mkdir(exist_ok=True, parents=True)
                with z.open(member) as f, local.open("xb") as out:
                    shutil.copyfileobj(f, out, 2**20)
        if reuse:
            if any(p.is_symlink() or not p.is_dir() and p not in expected for p in target.rglob("*")):
                raise ValueError("Unexpected data in training tree")
        else:
            target.rename(dest)
    print(now(), "Verified VisDrone training pairs:", COUNTS["train"], flush=True)


def worker(args):
    """All detector and training code runs here, with networking disabled."""
    import platform
    from importlib.metadata import version

    def offline(event, _):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("Pilot 31 inference and training must be offline")

    sys.addaudithook(offline)
    import torch
    import volokitin_vision
    from benchmarks import evidence31, rf31, lab31
    from torchvision.ops import nms
    from volokitin_vision.detectors.spatial_net import objective

    if any(not m.__file__.startswith(sys.path[0]+"/") for m in (volokitin_vision, evidence31, rf31, lab31)):
        raise ValueError("Unexpected code outside Pilot 31")
    app, root, kit = Path(sys.path[0]), args.work, args.kit09
    fingerprint, jobs = bundle.check_app(app)
    if jobs != bundle.plan() or fingerprint != args.expected or version("rfdetr") != "1.13.2":
        raise RuntimeError("Changed application, schedule or RF-DETR version")
    torch.set_num_threads(2)
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    device = "cuda:0" if uid else "cpu"
    if uid:
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one GPU per worker")
        props = torch.cuda.get_device_properties(0)
        if (props.name != "NVIDIA GeForce RTX 3090" or
                str(props.uuid).lower().removeprefix("gpu-") != uid.lower().removeprefix("gpu-")):
            raise RuntimeError("GPU identity mismatch")
    versions = {k: version(k) for k in ("torchvision", "numpy", "pillow", "rfdetr")}
    versions.update(python=platform.python_version(), torch=str(torch.__version__), cuda=str(torch.version.cuda))
    work = Path.cwd()
    if args.job == "probe":
        nms(torch.tensor([[0., 0., 1., 1.]], device=device), torch.ones(1, device=device), .5)
        for stride in (4, 8):
            spec = jobs[f"lab-native-{stride}-42"]
            model = lab31._model(spec).to(device)
            x = torch.zeros(2, 3, lab31.SIDE, lab31.SIDE, device=device)
            logits, boxes = lab31._forward(model, x, spec)
            target = torch.zeros(2, 6, *logits.shape[-2:], device=device)
            target[:, 0, 3, 3] = 1.
            target[:, 5, 3, 3] = 1.
            loss = objective((logits, boxes), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training probe")
        probe = rf31.smoke(args.weights, device)
        save(work/"probe.json", dict(versions=versions, rf=probe, uuid=uid))
        return
    if not uid:
        raise RuntimeError("Production jobs require a visible RTX 3090")
    name = args.job
    spec = jobs[name]
    start = now()
    data = kit/"data"
    common = dict(work=work, data=data, device=device)
    if name.startswith("rf-"):
        pred, report = rf31.run(spec, weights=args.weights, **common)
    else:
        pred, report = lab31.run(spec, vis=root/"data", **common)
    datasets = evidence31.cohorts(data)
    raw = evidence31.pack(datasets, pred)
    if name.startswith("rf-"):
        rf31.validate_report(spec, report, datasets, evidence31.unpack(datasets, raw))
    metrics = evidence31.summarize(datasets, raw)
    meta = dict(name=name, spec=spec, uuid=uid, versions=versions, started=start, finished=now(),
                kit_sha256=fingerprint, report=report, metrics=metrics)
    bundle.store(work, meta, raw)


def invoke(app, root, kit, fingerprint, index, uid, name, fd):
    probe = name == "probe"
    work = root/("probes" if probe else "jobs")/(index if probe else name)
    work.mkdir(parents=True, exist_ok=True)
    if work.is_symlink():
        raise ValueError("Unexpected worker symlink")
    env = environment(work, uid)
    env.update(TMPDIR=str(work), TRITON_CACHE_DIR=str(work/"cache/triton"))
    command = [sys.executable, "-I", "-B", "-u", str(app), "_worker", "--work", str(root),
               "--kit09", str(kit), "--expected", fingerprint, "--job", name,
               "--weights", str(root/RF)]
    with (work/"worker.log").open("ab") as log:
        subprocess.run(command, cwd=work, env=env, stdin=subprocess.DEVNULL, stdout=log,
                       stderr=subprocess.STDOUT, pass_fds=(fd,), timeout=420 if probe else 6*3600, check=True)
    if probe:
        row = read(work/"probe.json")
        if row["uuid"] != uid:
            raise ValueError("Incorrect probe UUID")
        return row


def probe_cards(app, root, kit, fingerprint, cards, fd):
    def one(index):
        uid, driver = cards[index]
        try:
            row = invoke(app, root, kit, fingerprint, index, uid, "probe", fd)
        except Exception as exc:
            print("Probe failed", index, str(exc)[:300], root/"probes"/index/"worker.log", flush=True)
            return None
        return dict(row, driver=driver)
    with ThreadPoolExecutor(len(cards)) as pool:
        return {k: v for k, v in zip(cards, pool.map(one, cards), strict=True) if v}


def schedule(root, jobs, done, cards, train, execute, update):
    """Keep the other cards busy after a failure. Retry unfinished work once per invocation."""
    pending = sorted((k for k in jobs if k not in done), key=lambda k: (k.startswith("lab-"), k))
    active, failed, attempts = {}, {}, {}
    retry_after = {}
    waiting_since = None
    train_ready = train is None
    with ThreadPoolExecutor(len(cards)) as pool:
        while pending or active:
            if not train_ready and train.done():
                train_ready = True
                try:
                    train.result()
                except Exception as exc:
                    error = f"Training data unavailable: {exc}"[:480]
                    print(now(), error, flush=True)
                    for key in list(pending):
                        if key.startswith("lab-"):
                            failed[key] = error
                            pending.remove(key)
            for index, (name, future) in list(active.items()):
                if not future.done():
                    continue
                del active[index]
                try:
                    future.result()
                except Exception as exc:
                    print(now(), "Failed", name, str(exc)[:500], flush=True)
                    if attempts[name] < 2:
                        pending.append(name)
                    else:
                        failed[name] = str(exc)[:480]
                else:
                    done.append(name)
                    print(now(), "Done", name, f"{len(done)}/{len(jobs)}", flush=True)
            for index, card in cards.items():
                if index in active or retry_after.get(index, 0) > time.monotonic():
                    continue
                key = next((k for k in pending if train_ready or k.startswith("rf-")), None)
                if key is None:
                    break
                if not still_idle(index, card["uuid"]):
                    retry_after[index] = time.monotonic() + 15
                    continue
                pending.remove(key)
                attempts[key] = attempts.get(key, 0) + 1
                print(now(), "GPU", index, key, "attempt", attempts[key], flush=True)
                active[index] = (key, pool.submit(execute, index, card, key))
            if not active and pending and (train_ready or any(k.startswith("rf-") for k in pending)):
                if waiting_since is None:
                    waiting_since = time.monotonic()
                if time.monotonic() - waiting_since >= 600:
                    failed.update(dict.fromkeys(pending, "No available GPU for 10 minutes"))
                    pending.clear()
            else:
                waiting_since = None
            update({i: pair[0] for i, pair in active.items()}, failed)
            if active or pending:
                time.sleep(2)
    return failed

def status(root):
    path = root/"status.json"
    if not path.is_file():
        print("No run yet.", root)
        return
    row = read(path)
    state = row["status"]
    if state == "RUNNING":
        with (root/"run.lock").open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                state = "INTERRUPTED"
    print(state, f"{len(row['done'])}/{bundle.COUNT}", "at", row["updated"])
    for gpu, key in row["active"].items():
        log = root/"jobs"/key/"worker.log"
        print(f"GPU {gpu}   {key}   {log}")
        if log.is_file():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size-4096))
                lines = f.read().decode(errors="replace").strip().splitlines()
            if lines:
                print("   ", lines[-1][-230:])
    if row["failed"]:
        print("Failed", row["failed"])
    if row.get("result_sha256"):
        path = root/bundle.RESULT
        if sha(path) != row["result_sha256"]:
            raise ValueError("Result changed after packaging")
        print("Return", path, path.stat().st_size, "bytes", row["result_sha256"])


def supervise(args, app, fd):
    root, kit = args.work, args.kit09
    fingerprint, jobs = bundle.check_app(app)
    identity = dict(kit_sha256=fingerprint, manifest09=MANIFEST09, train=DATASETS["train"])
    config = root/"identity.json"
    if config.exists():
        if read(config) != identity:
            raise ValueError("Different kit. Keep existing files and use a new --work")
    else:
        if set(root.iterdir()) - {root/"run.lock"}:
            raise ValueError("Use a new empty --work")
        save(config, identity)
    done = [k for k, spec in jobs.items() if bundle.completed(root/"jobs"/k, k, spec, fingerprint)]
    if (root/"status.json").exists() and read(root/"status.json")["status"] == "PASS":
        if len(done) != len(jobs):
            raise ValueError("Completed job files missing")
        path = root/bundle.RESULT
        if path.is_file() and sha(path) == read(root/"status.json")["result_sha256"]:
            return status(root)
        if path.exists():
            path.rename(root/f"previous-{time.time_ns()}.zip")
    if root.is_relative_to(kit) or kit.is_relative_to(root):
        raise ValueError("Keep Pilot 09 separate")
    check_inputs(kit)
    if shutil.disk_usage(root).free < 6*2**30:
        raise OSError("Please reserve 6 GiB free disk space")
    if not (root/RF).exists():
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            src = Path(tmp)/RF
            shutil.copyfile(kit/RF, src)
            src.rename(root/RF)
    if sha(root/RF) != WEIGHTS:
        raise ValueError("Changed weights")
    start = now()
    cards = {}
    if len(done) < len(jobs) or args.command == "check":
        selected = {"cpu": ("", "")} if args.cpu_check else available(args.gpus)
        cards = probe_cards(app, root, kit, fingerprint, selected, fd)
        if not cards:
            raise RuntimeError(f"No successful probe. Inspect {root}/probes/*/worker.log")
    if args.command == "check":
        prepare(args.datasets, root, args.offline)
        print("PASS check", sorted(cards), "No production jobs launched")
        return
    print("PASS preflight, GPUs", sorted(cards), "prior jobs", len(done), flush=True)
    if not (args.datasets/TRAIN).is_file() and not (root/TRAIN).is_file():
        print("VisDrone train not found.", "Offline: RF jobs only." if args.offline else
              "Background download to new workspace, 1.55 GB.", flush=True)

    def update(active, failed, state="RUNNING", result=None):
        save(root/"status.json", dict(status=state, done=done, updated=now(), active=active,
                                      failed=failed, result_sha256=result))

    def execute(index, card, key):
        try:
            invoke(app, root, kit, fingerprint, index, card["uuid"], key, fd)
        except subprocess.SubprocessError:
            # A worker may have committed the evidence before being interrupted on exit.
            if not bundle.completed(root/"jobs"/key, key, jobs[key], fingerprint):
                raise
        if not bundle.completed(root/"jobs"/key, key, jobs[key], fingerprint):
            raise ValueError(f"No verified output for {key}")

    update({}, {})
    if args.command == "start" and not detach(root):
        return
    try:
        # Keep the application and GPU probes for each invocation, including resumed runs.
        runs = root/"runs.json"
        attempts = read(runs) if runs.exists() else []
        attempts.append(dict(started=start, cards=cards))
        save(runs, attempts)
        with ThreadPoolExecutor(1) as pool:
            train = None
            if any(k.startswith("lab-") and k not in done for k in jobs):
                train = pool.submit(prepare, args.datasets, root, args.offline)
            failed = schedule(root, jobs, done, cards, train, execute, update)
        state = "PASS" if len(done) == len(jobs) else "PARTIAL"
        # Keep the original probe for every accepted record, even on repeated restarts.
        used = {(r["uuid"], bundle.encode(r["versions"]))
                for k in done for r in [read(root/"jobs"/k/"job.json")]}
        retained = []
        for attempt in reversed(attempts):
            matches = {(r["uuid"], bundle.encode(r["versions"])) for r in attempt["cards"].values()}
            if used & matches or not retained:
                retained.append(attempt)
                used -= matches
        receipt = dict(status=state, failed=failed, inputs=identity, runs=retained[::-1], finished=now())
        digest = bundle.package(root, fingerprint, jobs, receipt)
        update({}, failed, state, digest)
        status(root)
        if failed:
            raise SystemExit(2)
    except Exception as exc:
        update({}, {"supervisor": str(exc)[:480]}, "ERROR")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path.home()
    parser.add_argument("command", nargs="?", default="start",
                        choices=("start", "run", "status", "check", "_worker"))
    parser.add_argument("--kit09", type=Path, default=home/"vv-pilot09"/"kit")
    parser.add_argument("--datasets", type=Path, default=home/"vv-datasets")
    parser.add_argument("--work", type=Path, default=home/"vv-pilot31")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--offline", action="store_true", help="Never fetch a missing VisDrone train ZIP")
    for key in ("expected", "job", "weights"):
        parser.add_argument("--"+key, type=Path if key == "weights" else str, help=argparse.SUPPRESS)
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
    with (args.work/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Pilot 31 is already active. Use status.")
        supervise(args, Path(sys.argv[0]).resolve(strict=True), lock.fileno())
