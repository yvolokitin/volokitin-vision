"""Pilot 09 offline zipapp. The supervising process uses only the Python standard library."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from zipfile import ZIP_DEFLATED, ZipFile

RESULT = "VV-Pilot09-results.zip"
SEEDS = (17, 42, 91)
WEIGHTS = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"
VALID = {"uav": 32, "sea": 45}
OUTPUTS = ("reference/report.json", "reference/frames.jsonl", "fit/report.json",
           "fit/config.json", "fit/model.pt", "fit/manifest.json", "fit/predictions.jsonl",
           "eval/report.json", "eval/predictions.jsonl")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def encode(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n"


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        out.write(encode(data))
    os.replace(out.name, path)


def sha(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected regular file {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def extract(archive, root):
    """First install to private staging, then verify every byte on each restart."""
    dest = root / "kit"
    with ZipFile(archive) as z:
        manifest = json.loads(z.read("kit.json"))
        files = manifest["files"]
        if (manifest["format"] != "vv-pilot09/1" or files["rf-detr-small.pth"] != WEIGHTS
                or len(z.namelist()) != len(files) + 2
                or set(z.namelist()) != set(files) | {"kit.json", "__main__.py"}
                or hashlib.sha256(z.read("__main__.py")).hexdigest() != manifest["launcher_sha256"]):
            raise ValueError("Unexpected kit format or file list")
        for name in files:
            p = PurePosixPath(name)
            if not p.parts or p.is_absolute() or ".." in p.parts or str(p) != name or "\\" in name:
                raise ValueError(f"Bad archive path {name}")
        if not dest.exists():
            if dest.is_symlink():
                raise ValueError("Invalid kit path")
            if shutil.disk_usage(root).free < sum(i.file_size for i in z.infolist()) + 16 * 2**30:
                raise RuntimeError("Need at least 18 GiB free on the output disk")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "kit"
                for name in files:
                    p = stage / name
                    p.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(name) as src, p.open("xb") as target:
                        shutil.copyfileobj(src, target, 2**20)
                    if sha(p) != files[name]:
                        raise ValueError(f"Damaged kit file {name}")
                save(stage / "kit.json", manifest)
                stage.rename(dest)
        else:
            if dest.is_symlink() or read(dest / "kit.json") != manifest:
                raise ValueError("Different kit at this location. Choose a new --work directory.")
            actual = set()
            for item in dest.rglob("*"):
                if item.is_symlink():
                    raise ValueError("Unexpected symlink in kit")
                if item.is_file():
                    actual.add(item.relative_to(dest).as_posix())
            if actual != set(files) | {"kit.json"} or any(sha(dest / n) != h for n, h in files.items()):
                raise ValueError("Changed kit. Keep existing results and choose a new --work directory.")
    if read(dest / "plan.json") != plan():
        raise ValueError("The included job plan differs from this launcher")
    return hashlib.sha256(encode(manifest)).hexdigest()


def plan():
    jobs = {"reference": dict(kind="reference", warmup=10, repeats=5)}
    for variant in ("base", "detail"):
        jobs[f"gate-{variant}"] = dict(kind="center", variant=variant, overfit=True,
                                       seed=42, steps=500, dataset="uav")
    for dataset in VALID:
        for size in (512, 768):
            jobs[f"coco-{dataset}-{size}"] = dict(kind="coco", size=size, dataset=dataset)
    # Interleave domains, seeds and model families across workers.
    for seed in SEEDS:
        for dataset in VALID:
            for size in (512, 768):
                jobs[f"rf-{dataset}-{size}-{seed}"] = dict(kind="rf", size=size, seed=seed,
                    dataset=dataset, epochs=16 if dataset == "uav" else 3)
            for steps in ((500, 3000) if dataset == "uav" else (3000,)):
                for variant in ("base", "detail"):
                    jobs[f"{variant}-{dataset}-{steps}-{seed}"] = dict(
                        kind="center", variant=variant, seed=seed, steps=steps, dataset=dataset, overfit=False)
    return jobs


def _smi(query):
    return subprocess.check_output(["nvidia-smi", query, "--format=csv,noheader,nounits"],
                                   text=True, timeout=20).splitlines()


def available(requested):
    """Select idle cards by actual UUID, preserving a restricted visibility list."""
    rows = _smi("--query-gpu=index,uuid,name,memory.free,utilization.gpu,driver_version")
    busy = {s.strip() for s in _smi("--query-compute-apps=gpu_uuid")}
    limit = os.environ.get("CUDA_VISIBLE_DEVICES")
    permitted = {x.strip() for x in limit.split(",")} if limit is not None else None
    if permitted is not None and any(x.isdigit() for x in permitted):
        # CUDA numerical ordinals may not match the indices printed by nvidia-smi.
        command = ("import torch, json; print(json.dumps(['GPU-' + str(torch.cuda.get_device_properties(i).uuid)"
                   ".removeprefix('GPU-') for i in range(torch.cuda.device_count())]))")
        allowed = subprocess.check_output([sys.executable, "-I", "-B", "-c", command],
                                          text=True, timeout=90)
        permitted = set(json.loads(allowed.strip().splitlines()[-1]))
    wanted = requested.split(",") if requested != "auto" else None
    if wanted is not None and (len(wanted) > 4 or len(set(wanted)) != len(wanted)
                               or not all(i.isdigit() for i in wanted)):
        raise ValueError("Use distinct nvidia-smi indices, e.g. --gpus 0,1,2,3")
    result = {}
    for fields in csv.reader(rows):
        index, uid, name, free, util, driver = (v.strip() for v in fields)
        if permitted is not None and uid not in permitted:
            continue
        if wanted is not None and index not in wanted:
            continue
        if ("3090" not in name or uid in busy or not free.isdigit() or int(free) < 16384
                or not util.isdigit() or int(util) > 20):
            continue
        result[index] = (uid, driver)
    if wanted is not None and set(result) != set(wanted):
        raise RuntimeError("Requested GPUs are missing, busy or outside CUDA_VISIBLE_DEVICES")
    if not result:
        raise RuntimeError("No idle RTX 3090 with at least 16 GiB free. Check nvidia-smi.")
    return dict(list(result.items())[:4])


def environment(root, uid):
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(CUDA_VISIBLE_DEVICES=uid, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", PIP_NO_INDEX="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false",
               RF_HOME=str(cache / "rf"), HF_HOME=str(cache / "hf"), TORCH_HOME=str(cache / "torch"),
               MPLCONFIGDIR=str(cache / "mpl"), XDG_CACHE_HOME=str(cache))
    return env


def interpreter(root):
    return [sys.executable, "-I", "-B", "-u", str(root / "kit/worker.py")]


def preflight(root, cards, device):
    def probe(index):
        uid, driver = cards[index]
        cache = root / "cache" / index
        cache.mkdir(exist_ok=True, parents=True)
        env = environment(root, uid)
        env.update(TRITON_CACHE_DIR=str(cache / "triton"), TMPDIR=str(cache),
                   MPLCONFIGDIR=str(cache / "mpl"))
        proc = subprocess.run(interpreter(root) + ["probe", device], cwd=root,
                              env=env, capture_output=True, text=True, timeout=240)
        log = root / f"probe-{index}.log"
        log.write_text(proc.stdout + proc.stderr)
        if proc.returncode:
            raise RuntimeError(f"Device {index} preflight failed. See {log}\n{proc.stderr[-900:]}")
        info = json.loads(proc.stdout.strip().splitlines()[-1])
        return dict(info, driver=driver)
    with ThreadPoolExecutor(len(cards)) as pool:
        return dict(zip(cards, pool.map(probe, cards), strict=True))


def commands(root, job, work, device):
    common = ["--device", device]
    weights = ["--weights", str(root / "kit/rf-detr-small.pth")]
    kind = job["kind"]
    if kind == "reference":
        return [["reference09", *common, *weights, "--data", str(root / "kit/data"),
                 "--warmup", str(job["warmup"]), "--repeats", str(job["repeats"]),
                 "--output", str(work / "reference")]]
    common += ["--dataset", str(root / "kit/data" / job["dataset"])]
    fit = ["--output", str(work / "fit")]
    test = ["--output", str(work / "eval")]
    checkpoint = str(work / "fit/model.pt")
    if kind == "center":
        return [["detail09", *common, *fit, "--variant", job["variant"], "--seed", str(job["seed"]),
                 "--steps", str(job["steps"]), *(["--overfit"] if job["overfit"] else [])],
                ["detail09", *common, *test, "--reload", checkpoint]]
    common += ["--size", str(job["size"])]
    if kind == "coco":
        return [["transfer09", "evaluate", *weights, *common, *test]]
    return [["transfer09", "train", *weights, *common, *fit,
             "--seed", str(job["seed"]), "--epochs", str(job["epochs"])],
            ["transfer09", "evaluate", "--checkpoint", checkpoint, *common, *test]]


def check_reference(report, log, inputs, repeats):
    methods = {"whole-2048", "grid-512", "grid-1024", "context-512"}
    expected = set()
    for domain in ("uav", "native8"):
        ids = inputs[domain + "/valid"]
        group = report["cohorts"][domain]
        sources = {str(f["image_id"]): f["pixel_sha256"] for f in group["sources"]}
        if (group["frames"] != len(ids) or sources != ids or set(group["methods"]) != methods
                or any(row["samples"] != len(ids) * repeats for row in group["methods"].values())):
            raise ValueError("Invalid reference cohort")
        expected.update((domain, int(key), method, i)
                        for key in ids for method in methods for i in range(repeats))
    with log.open() as stream:
        for r in map(json.loads, stream):
            key = r["cohort"], r["image_id"], r["method"], r["repeat"]
            if key not in expected or not 0 < r["latency_ms"] < float("inf"):
                raise ValueError("Unexpected reference sample")
            expected.remove(key)
    if expected:
        raise ValueError("Missing reference sample")


def checked_report(path, job, device):
    """Reject partial records before publishing a job or trusting a cached receipt."""
    kind = job["kind"]
    inputs = read(path.parent.parent / "kit/inputs.json")
    if kind == "reference":
        r = read(path / "reference/report.json")
        if (r["quick"] or r["device"] != device or r["weights_sha256"] != WEIGHTS
                or r["warmup"] != job["warmup"] or r["repeats"] != job["repeats"]
                or r["requests"] != 36 * 4 * job["repeats"]
                or r["frames_sha256"] != sha(path / "reference/frames.jsonl")):
            raise ValueError("Reference measurements incomplete")
        check_reference(r, path / "reference/frames.jsonl", inputs, job["repeats"])
        return {"requests": r["requests"]}
    r = read(path / "eval/report.json")
    expected = 1 if job.get("overfit") else VALID[job["dataset"]]
    if r["device"] != device or r["metrics"]["fixed"]["frames"] != expected:
        raise ValueError("Evaluation split or device differs")
    log = path / "eval/predictions.jsonl"
    keys = inputs[job["dataset"] + "/valid"]
    if job.get("overfit"):
        train = inputs["uav/train"]
        first_id = min(train, key=int)
        keys = {first_id: train[first_id]}
    with log.open() as stream:
        rows = [(str(d["image_id"]), d["pixel_sha256"]) for d in map(json.loads, stream)]
    if len(rows) != expected or dict(rows) != keys:
        raise ValueError("Changed, missing or repeated evaluation frame")
    if kind == "center":
        first = read(path / "fit/report.json")
        keys = ("seed", "steps", "variant", "overfit")
        if (not r["reloaded"] or first["reloaded"] or any(
                first[k] != job[k] or r[k] != job[k] for k in keys)
                or first["checkpoint_sha256"] != r["checkpoint_sha256"]
                or r["checkpoint_sha256"] != sha(path / "fit/model.pt")
                or first["evaluation_sha256"] != r["evaluation_sha256"]
                or sha(path / "fit/predictions.jsonl") != sha(log)
                or first["metrics"]["fixed"] != r["metrics"]["fixed"]
                or (job["overfit"] and not r["gate_passed"])):
            raise ValueError("Failed center model replay")
    else:
        expected_hash = WEIGHTS
        if kind == "rf":
            fit = read(path / "fit/report.json")
            expected_hash = sha(path / "fit/model.pt")
            if (fit["checkpoint_sha256"] != expected_hash or fit["base_sha256"] != WEIGHTS
                    or any(fit["settings"][key] != job[key] for key in ("seed", "epochs"))
                    or not fit["steps"] or fit["settings"]["input_size"] != job["size"]):
                raise ValueError("Unexpected fine-tuning receipt")
        if (r["weights_sha256"] != expected_hash or r["input_size"] != job["size"]
                or r["predictions_sha256"] != sha(log) or r["checkpoint"] != (kind == "rf")):
            raise ValueError("Unexpected transfer result")
    return dict(ap_small=r["metrics"]["ap_small"], fixed=r["metrics"]["fixed"],
                matched=r["metrics"]["matched"])


def hashes(path):
    return {f: sha(path / f) for f in OUTPUTS if (path / f).exists()}


def completed(path, job, identity):
    receipt = read(path / "receipt.json")
    if (path.is_symlink() or receipt["identity"] != identity or receipt["job"] != job
            or receipt["sha256"] != hashes(path)
            or receipt["summary"] != checked_report(path, job, identity["device"])):
        raise ValueError(f"Result verification failed: {path.name}. Preserve it and choose a new --work.")
    return receipt


def package(root, identity, jobs, state):
    """Atomically refresh an allowlisted snapshot. Never export input images, logs or weights."""
    target = root / RESULT
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        temp = Path(tmp) / RESULT
        sums, table = {}, []
        with ZipFile(temp, "x", ZIP_DEFLATED, compresslevel=4) as z:
            def add(name, data):
                z.writestr(name, data)
                sums[name] = hashlib.sha256(data).hexdigest()

            for name, spec in jobs.items():
                path = root / "jobs" / name
                if not path.exists():
                    continue
                rec = completed(path, spec, identity)
                add(f"{name}/receipt.json", encode(rec))
                info = rec["summary"]
                fixed = info.get("fixed", {})
                table.append([name, rec["gpu"], rec["seconds"], info.get("ap_small", ""),
                              fixed.get("small_tp", ""), fixed.get("tp", ""), fixed.get("fp", ""),
                              fixed.get("fn", "")])
                for item, digest in rec["sha256"].items():
                    if item not in ("eval/report.json", "eval/predictions.jsonl", "fit/report.json",
                                    "reference/report.json", "reference/frames.jsonl"):
                        continue
                    data = (path / item).read_bytes()
                    if hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"{name}: result changed while packaging")
                    add(f"{name}/{item}", data)
            add("status.json", encode(state))
            add("plan.json", encode(jobs))
            add("environment.json", encode(read(root / "environment.json")))
            header = "job,gpu,seconds,ap_small,small_tp,tp,unmatched,fn\n"
            add("summary.csv", (header + "".join(",".join(map(str, row)) + "\n" for row in table)).encode())
            z.writestr("SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
        with ZipFile(temp) as z:
            if z.testzip() is not None:
                raise ValueError("Invalid archive")
        os.replace(temp, target)
    print(f"{now()} saved {target} ({len(table)}/{len(jobs)} verified)", flush=True)


def run_command(argv, work, env, log, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Time limit")
    with log.open("ab") as stream:
        process = subprocess.Popen(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT)
        try:
            code = process.wait(timeout=remaining)
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        if code:
            raise RuntimeError(f"Worker exit {code}")


def diagnosis(log):
    """Return only a known failure category. Keep paths and tracebacks on the station."""
    if not log.is_file():
        return "no log"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 16384))
        tail = stream.read().lower()
    for token, label in ((b"out of memory", "out of memory"),
                         (b"no space left", "disk full"),
                         (b"modulenotfounderror", "missing dependency"),
                         (b"importerror", "import error"),
                         (b"nonfinite", "nonfinite values"),
                         (b"cuda error", "CUDA error"),
                         (b'"gate_passed": false', "no training frame match")):
        if token in tail:
            return label
    return "see local run.log"


def run_job(root, name, job, gpu, uid, identity, deadline):
    work = Path(tempfile.mkdtemp(dir=root / "attempts", prefix=name + "-"))
    env = environment(root, uid)
    cache = root / "cache" / gpu
    cache.mkdir(exist_ok=True)
    env.update(TRITON_CACHE_DIR=str(cache / "triton"), TMPDIR=str(cache),
               MPLCONFIGDIR=str(cache / "mpl"))
    start = time.monotonic()
    for command in commands(root, job, work, identity["device"]):
        try:
            run_command(interpreter(root) + command, work, env, work / "run.log", deadline)
        except RuntimeError as exc:
            exc.diagnosis = diagnosis(work / "run.log")
            raise
    summary = checked_report(work, job, identity["device"])
    receipt = dict(identity=identity, job=job, gpu=gpu, finished=now(),
                   environment=read(root / "environment.json")[gpu],
                   seconds=round(time.monotonic() - start, 3), sha256=hashes(work), summary=summary)
    save(work / "receipt.json", receipt)
    work.rename(root / "jobs" / name)
    return receipt


def still_idle(gpu, uid):
    """Allow a just-exited worker's CUDA context to disappear from nvidia-smi."""
    for delay in (0, 1, 2):
        if delay:
            time.sleep(delay)
        try:
            busy = _smi("--query-compute-apps=gpu_uuid")
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"{now()} GPU {gpu} occupancy unknown: {exc}", flush=True)
            return False
        if uid not in {v.strip() for v in busy}:
            return True
    print(f"{now()} GPU {gpu} acquired by another process, retiring worker", flush=True)
    return False


def execute(root, cards, identity, hours):
    """One exclusive timing run, then independent full-frame checks and training jobs."""
    jobs = plan()
    deadline = time.monotonic() + hours * 3600
    start = now()
    mutex = threading.Lock()
    finished, errors, active, blocked = {}, {}, {}, {}
    for folder in ("jobs", "attempts"):
        (root / folder).mkdir(exist_ok=True)
    for name, spec in jobs.items():
        dest = root / "jobs" / name
        if dest.exists():
            finished[name] = completed(dest, spec, identity)["seconds"]

    def snapshot(status="RUNNING"):
        state = dict(status=status, started=start, updated=now(), identity=identity, pid=os.getpid(),
                     hours=hours, total=len(jobs), active=dict(active), done=dict(finished),
                     failed=dict(errors), skipped=dict(blocked))
        if status == "RUNNING":
            save(root / "status.json", state)
        return state

    def phase(names):
        pending = queue.Queue()
        for name in names:
            if name not in finished:
                pending.put(name)

        def worker(gpu):
            while time.monotonic() < deadline and not (root / "STOP").exists():
                # Check before claiming a job so another card can take it if busy.
                if pending.empty():
                    break
                if identity["device"] == "cuda" and not still_idle(gpu, cards[gpu][0]):
                    return
                if (root / "STOP").exists() or time.monotonic() >= deadline:
                    break
                try:
                    name = pending.get_nowait()
                except queue.Empty:
                    break
                with mutex:
                    active[gpu] = name
                    snapshot()
                    print(f"{now()} GPU {gpu} start {name}", flush=True)
                try:
                    rec = run_job(root, name, jobs[name], gpu, cards[gpu][0], identity, deadline)
                except Exception as exc:
                    with mutex:
                        errors[name] = getattr(exc, "diagnosis", type(exc).__name__)
                        print(f"{now()} GPU {gpu} FAILED {name}: {exc}. See attempts/{name}-*/run.log",
                              flush=True)
                else:
                    with mutex:
                        finished[name] = rec["seconds"]
                        print(f"{now()} GPU {gpu} verified {name} in {rec['seconds']} s", flush=True)
                finally:
                    with mutex:
                        active.pop(gpu)
                        snapshot()

        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            list(pool.map(worker, cards))
        package(root, identity, jobs, snapshot())

    snapshot()
    phase(["reference"])
    phase(["gate-base", "gate-detail"])
    remaining = []
    for name, job in jobs.items():
        if name == "reference" or name.startswith("gate-") or name in finished:
            continue
        if job["kind"] == "center" and "gate-" + job["variant"] not in finished:
            blocked[name] = "gate incomplete"
        else:
            remaining.append(name)
    phase(remaining)
    for name in jobs.keys() - finished.keys() - errors.keys() - blocked.keys():
        blocked[name] = ("stopped" if (root / "STOP").exists() else
                         "time limit" if time.monotonic() >= deadline else "no idle worker")
    status = "PASS" if len(finished) == len(jobs) else "PARTIAL"
    state = snapshot(status)
    package(root, identity, jobs, state)
    save(root / "status.json", state)
    print(f"{now()} {status} {len(finished)}/{len(jobs)}. Failed: {list(errors)}", flush=True)
    return 0 if status == "PASS" else 2


def show(root):
    path = root / "status.json"
    if not path.exists():
        print(f"No run status yet. See {root / 'run.log'}")
        return
    state = read(path)
    if state["status"] == "RUNNING":
        try:
            with lock(root):
                print("Interrupted. Run pack for a partial archive or start to resume.")
                state.update(status="INTERRUPTED", active={})
        except RuntimeError:
            pass
    print(f"{state['status']} {len(state['done'])}/{state['total']} at {state['updated']}")
    print("Active:", state["active"], "Failed:", state["failed"], "Skipped:", len(state["skipped"]))
    print("Results:", root / RESULT)


@contextmanager
def lock(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "run.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Pilot 09 already running here. Use status.") from None
        yield


def main():
    parser = argparse.ArgumentParser(description="Offline Pilot 09 for one to four idle RTX 3090s")
    parser.add_argument("action", nargs="?", choices=("start", "run", "check", "status", "pack"),
                        default="start", help="start detaches after preflight, run stays in foreground")
    parser.add_argument("--work", type=Path, default=Path.home() / "vv-pilot09")
    parser.add_argument("--gpus", default="auto", help="Idle nvidia-smi indices, e.g. 0,1,2,3")
    parser.add_argument("--hours", type=float, default=8, help="Maximum elapsed hours per launch")
    parser.add_argument("--cpu-check", action="store_true", help="check only, without CUDA")
    args = parser.parse_args()
    root = args.work.expanduser().resolve()
    if args.action == "status":
        show(root)
        return 0
    if not 0 < args.hours <= 24 or (args.cpu_check and args.action != "check"):
        parser.error("Use --hours in (0,24] and --cpu-check only with check")
    os.umask(0o077)
    if root.exists() and any(root.iterdir()) and not (root / "run.lock").is_file():
        raise ValueError("Choose an empty --work directory for the first run")
    with lock(root):
        fingerprint = extract(Path(sys.argv[0]), root)
        device = "cpu" if args.cpu_check else "cuda"
        identity = dict(kit_sha256=fingerprint, device=device)
        if args.action == "pack":
            state = read(root / "status.json")
            if state["identity"] != identity:
                raise ValueError("Different kit")
            jobs = plan()
            done = {name: completed(root / "jobs" / name, job, identity)["seconds"]
                    for name, job in jobs.items() if (root / "jobs" / name).exists()}
            failed = {k: v for k, v in state["failed"].items() if k not in done}
            skipped = {k: "incomplete" for k in jobs if k not in done and k not in failed}
            state.update(status="PASS" if len(done) == len(jobs) else "PARTIAL", active={},
                         done=done, updated=now(), failed=failed, skipped=skipped)
            package(root, identity, jobs, state)
            save(root / "status.json", state)
            return 0
        if (root / "STOP").exists():
            raise ValueError("STOP marker present. Remove it before resuming.")
        if args.action != "check":
            prior = {}
            for name, spec in plan().items():
                folder = root / "jobs" / name
                if folder.exists():
                    prior[name] = completed(folder, spec, identity)
            if len(prior) == len(plan()):
                state = read(root / "status.json")
                state.update(status="PASS", active={}, failed={}, skipped={}, updated=now(),
                             done={name: row["seconds"] for name, row in prior.items()})
                package(root, identity, plan(), state)
                save(root / "status.json", state)
                print("Already complete. All receipts verified.")
                return 0
        cards = {"cpu": ("", "")} if args.cpu_check else available(args.gpus)
        if args.action != "check" and shutil.disk_usage(root).free < 16 * 2**30:
            raise RuntimeError("Free at least 16 GiB before training.")
        print("Verifying the environment and assignment on", list(cards), flush=True)
        probes = preflight(root, cards, device)
        print(f"PASS: kit, dependencies and assignment. Devices {list(cards)}", flush=True)
        if args.action == "check":
            return 0
        save(root / "environment.json", probes)
        if args.action == "start":
            if sys.platform != "linux":
                raise ValueError("Use run for foreground operation on this platform")
            # No CUDA imports or live threads in this supervisor. The child retains
            # the open file description holding the exclusive run lock.
            log = root / "run.log"
            with log.open("a") as stream, open(os.devnull) as null:
                pid = os.fork()
                if pid:
                    print(f"Started PID {pid}. Log: {log}\nResults: {root / RESULT}", flush=True)
                    return 0
                os.setsid()
                signal.signal(signal.SIGHUP, signal.SIG_IGN)
                os.dup2(null.fileno(), 0)
                os.dup2(stream.fileno(), 1)
                os.dup2(stream.fileno(), 2)
        print(f"{now()} Pilot 09, {len(plan())} jobs, GPUs {list(cards)}, max {args.hours} h", flush=True)
        return execute(root, cards, identity, args.hours)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Pilot 09: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1)
