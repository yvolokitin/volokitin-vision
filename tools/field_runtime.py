"""Shared file, device and worker utilities for the two COCO training queues."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import time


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


def detach(root):
    if sys.platform != "linux":
        raise RuntimeError("Use run for foreground operation on this system")
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if pid:
        print(f"Started PID {pid}. Log: {root/'run.log'}", flush=True)
        return False
    os.setsid()
    with open(os.devnull, "rb") as source, (root/"run.log").open("ab") as log:
        os.dup2(source.fileno(), 0)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    return True


def schedule(jobs, done, cards, execute, update):
    """Keep the other cards busy after a failure. Retry unfinished work once per invocation."""
    pending = sorted(k for k in jobs if k not in done)
    active, failed, attempts = {}, {}, {}
    retry_after = {}
    waiting_since = None
    with ThreadPoolExecutor(len(cards)) as pool:
        while pending or active:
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
                if not pending:
                    break
                if not still_idle(index, card["uuid"]):
                    retry_after[index] = time.monotonic() + 15
                    continue
                key = pending.pop(0)
                attempts[key] = attempts.get(key, 0) + 1
                print(now(), "GPU", index, key, "attempt", attempts[key], flush=True)
                active[index] = (key, pool.submit(execute, index, card, key))
            if not active and pending:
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
