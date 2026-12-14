"""Offline Pilot 17 supervisor for up to four independent RTX 3090 workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from tools.night09 import available, diagnosis, encode, environment, now, read, save, sha, still_idle

DATASETS = {
    "train": "86a77eba93137bfc16e4993860de9245b0675c0dba0d3ab98fb458699e256f84",
    "val": "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9",
}
COUNTS = {"train": 6471, "val": 548}
SUMMARY = "VV-Pilot17-summary.zip"
RESULT = "VV-Pilot17-results.zip"
PART_SIZE = 15 * 2**20
METRICS = ("ap", "ap50", "ap75", "ar1", "ar10", "ar100", "ar500")
PRED = "eval/predictions.jsonl"


def plan():
    return {f"{mode}-{seed}": dict(mode=mode, seed=seed, steps=20000, batch=12)
            for seed in (42, 17, 91) for mode in ("appearance", "detail")}


def check_kit(app):
    with ZipFile(app) as z:
        meta = json.loads(z.read("kit.json"))
        files = meta["files"]
        if (meta["format"] != "vv-pilot17/1" or meta["datasets"] != DATASETS or
                json.loads(z.read("plan.json")) != plan() or len(z.namelist()) != len(files)+1 or
                set(z.namelist()) != set(files) | {"kit.json"} or
                any(hashlib.sha256(z.read(p)).hexdigest() != h for p, h in files.items())):
            raise ValueError("Invalid Pilot 17 kit")
    return dict(kit_sha256=sha(app), datasets=DATASETS)


def _members(z, name, count):
    names, pairs = set(), {"images": set(), "annotations": set()}
    for item in z.infolist():
        path = item.filename
        if stat.S_ISLNK(item.external_attr >> 16) or path in names:
            raise ValueError(f"Duplicate or symlink: {path}")
        names.add(path)
        if path in (name+"/", name+"/images/", name+"/annotations/", name+"/.DS_Store"):
            continue
        match = re.fullmatch(re.escape(name) + r"/(images|annotations)/([a-zA-Z0-9_]+)\.(jpg|txt)", path)
        if not match or item.file_size > 32*2**20:
            raise ValueError(f"Unexpected member {path}")
        folder, stem, suffix = match.groups()
        if (folder == "images") != (suffix == "jpg"):
            raise ValueError(f"Unexpected extension {path}")
        pairs[folder].add(stem)
        yield item
    if len(pairs["images"]) != count or pairs["images"] != pairs["annotations"]:
        raise ValueError("Missing or unpaired VisDrone entries")


def prepare(raw, root):
    """Check both ZIPs first. Compare every resumed file with the pinned ZIP."""
    dest = root / "data"
    if dest.is_symlink():
        raise ValueError("Refusing symlinked data tree")
    archives = {split: raw / f"VisDrone2019-DET-{split}.zip" for split in DATASETS}
    for split, path in archives.items():
        if sha(path) != DATASETS[split]:
            raise ValueError(f"Wrong SHA-256 for {path}")
    reuse = dest.exists()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        target = dest if reuse else Path(tmp)
        expected = set()
        for split, path in archives.items():
            with ZipFile(path) as z:
                for item in _members(z, path.stem, COUNTS[split]):
                    local = target / item.filename
                    expected.add(local)
                    if reuse:
                        with z.open(item) as src:
                            if sha(local) != hashlib.file_digest(src, "sha256").hexdigest():
                                raise ValueError(f"Changed data {item.filename}")
                    else:
                        local.parent.mkdir(exist_ok=True, parents=True)
                        with z.open(item) as src, local.open("xb") as out:
                            shutil.copyfileobj(src, out, length=2**20)
        if reuse:
            for path in target.rglob("*"):
                if path.is_symlink() or (not path.is_dir() and path not in expected):
                    raise ValueError(f"Unexpected data {path}")
        else:
            target.rename(dest)


def interpreter(app, code):
    return [sys.executable, "-I", "-B", "-u", "-c",
            "import sys; sys.path.insert(0,sys.argv.pop(1)); " + code, str(app)]


def probe(app, root, uid, driver, device="cuda"):
    code = """
import json, platform, torch, PIL, numpy
from benchmarks import vision17
from volokitin_vision.detectors import spatial
device = sys.argv[1]
if not all(m.__file__.startswith(sys.path[0] + "/") for m in (vision17, spatial)):
    raise RuntimeError("Module outside the kit")
if device == "cuda" and torch.cuda.device_count() != 1:
    raise RuntimeError("Expected one visible GPU")
side = spatial.SIDE
model = spatial.initialize(vision17.CATEGORIES, 42, "detail").to(device)
rgb = numpy.zeros((side, side, 3), dtype=numpy.uint8)
target = spatial.encode([(0, (90, 85, 100, 105))], [], side, len(vision17.CATEGORIES), spatial.HALO)
loss = spatial.update(model, torch.optim.AdamW(model.parameters()), [(rgb,target)], .002)
print(json.dumps(dict(device=device, torch=str(torch.__version__), python=platform.python_version(),
    cuda=torch.version.cuda, numpy=numpy.__version__, pillow=PIL.__version__, smoke_loss=loss,
    card=torch.cuda.get_device_name(0) if device == "cuda" else None)))
"""
    out = subprocess.check_output(interpreter(app, code)+[device], cwd=root,
                                  env=environment(root, uid), text=True, timeout=180)
    return dict(json.loads(out.splitlines()[-1]), driver=driver)


def commands(app, root, work, spec):
    base = interpreter(app, 'import runpy; runpy.run_module("benchmarks.vision17",run_name="__main__",alter_sys=True)')
    common = ["--root", str(root / "data"), "--device", "cuda"]
    fit = base + ["train", *common, "--output", str(work / "fit")]
    for key in ("mode", "steps", "batch", "seed"):
        fit.extend(["--"+key, str(spec[key])])
    evaluate = base + ["evaluate", *common, "--output", str(work / "eval"),
                       "--checkpoint", str(root / "jobs" / f"{spec['mode']}-{spec['seed']}" / "fit/model.pt")]
    return fit, evaluate


def _check_fit(path, spec):
    digest = sha(path / "model.pt")
    row = read(path / "report.json")
    expected = dict(**spec, checkpoint_sha256=digest, frames=COUNTS["train"], device="cuda",
                    visits=spec["steps"] * spec["batch"] // 4, seen=COUNTS["train"])
    if any(row[k] != v for k, v in expected.items()) or not math.isfinite(row["loss_final"]):
        raise ValueError("Unexpected training report")
    if not all(re.fullmatch(r"[a-f0-9]{64}", row[k]) for k in ("batches_sha256", "train_sha256")):
        raise ValueError("Missing training identity")
    return digest


def _check_eval(path, spec, digest, valid):
    row = read(path / "report.json")
    expected = dict(mode=spec["mode"], seed=spec["seed"], device="cuda", frames=COUNTS["val"],
                    checkpoint_sha256=digest, predictions_sha256=sha(path / "predictions.jsonl"))
    if any(row[k] != v for k, v in expected.items()) or any(not 0 <= row["metrics"][m] <= 100 for m in METRICS):
        raise ValueError("Unexpected evaluation report")
    remaining = dict(valid)
    with (path / "predictions.jsonl").open() as stream:
        for frame in map(json.loads, stream):
            if frame["name"] not in remaining or remaining.pop(frame["name"]) != frame["sha256"]:
                raise ValueError("Changed or repeated validation frame")
            dets = frame["detections"]
            if (not 0 <= frame["ms"] < math.inf or len(dets) > 500 or
                    not all(isinstance(frame[k], int) and frame[k] > 0 for k in ("width", "height"))):
                raise ValueError("Invalid frame")
            last = 1.
            for box in dets:
                if (len(box) != 8 or not all(map(math.isfinite, box)) or not 0 <= box[4] <= last or
                        box[5] not in range(1, 11) or min(box[2:4]) <= 0 or box[6:] != [-1, -1] or
                        min(box[:2]) < 0 or box[0]+box[2] > frame["width"]+1e-6 or
                        box[1]+box[3] > frame["height"]+1e-6):
                    raise ValueError("Invalid detection")
                last = box[4]
    if remaining:
        raise ValueError("Missing validation frames")
    return row["metrics"]["ap"]


def run_job(app, root, name, spec, gpu, card, valid, lock_fd=None):
    """Commit a verified fit before launching evaluation in a fresh process."""
    folder = root / "jobs" / name
    folder.mkdir(exist_ok=True, parents=True)
    work = Path(tempfile.mkdtemp(prefix=name+"-", dir=root / "attempts"))
    log = work / "run.log"
    uid, info = card
    env = environment(root, uid)
    cache = root / "cache" / gpu
    cache.mkdir(exist_ok=True)
    env.update(TMPDIR=str(cache), TORCH_HOME=str(cache), TRITON_CACHE_DIR=str(cache))
    for stage, argv in zip(("fit", "eval"), commands(app, root, work, spec), strict=True):
        dest = folder / stage
        if dest.exists():
            if stage != "fit":
                raise ValueError(f"Unexpected stage {dest}")
            digest = _check_fit(dest, spec)
            continue
        print(f"{now()} GPU {gpu} {name} {stage} {log}", flush=True)
        started = time.monotonic()
        with log.open("ab") as stream:
            try:
                # If only the supervisor is killed, do not start a second
                # queue while an orphaned fit or evaluation is still running.
                subprocess.run(argv, cwd=work, env=env, stdin=subprocess.DEVNULL,
                               pass_fds=() if lock_fd is None else (lock_fd,),
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            except subprocess.CalledProcessError:
                raise RuntimeError(f"{stage} exit: {diagnosis(log)}") from None
        current = work / stage
        timing = dict(gpu=gpu, runtime=info, finished=now(), seconds=time.monotonic()-started,
                      report_sha256=sha(current / "report.json"))
        if stage == "fit":
            digest = _check_fit(current, spec)
        else:
            ap = _check_eval(current, spec, digest, valid)
        save(current / "receipt.json", timing)
        current.rename(dest)
    return ap


def completed(root, valid):
    results, batches, training, evaluation = {}, {}, set(), set()
    for name, spec in plan().items():
        folder = root / "jobs" / name
        for stage in ("fit", "eval"):
            path = folder / stage
            if path.exists():
                if path.is_symlink() or read(path / "receipt.json")["report_sha256"] != sha(path / "report.json"):
                    raise ValueError(f"{name}: changed {stage}")
        if (folder / "fit").exists():
            digest = _check_fit(folder / "fit", spec)
            fit = read(folder / "fit/report.json")
            training.add(fit["train_sha256"])
            if batches.setdefault(spec["seed"], fit["batches_sha256"]) != fit["batches_sha256"]:
                raise ValueError("Paired jobs used different training batches")
            if (folder / "eval").exists():
                results[name] = _check_eval(folder / "eval", spec, digest, valid)
                evaluation.add(read(folder / "eval/report.json")["evaluation_sha256"])
        elif (folder / "eval").exists():
            raise ValueError(f"{name}: missing fit")
    if len(training) > 1 or len(evaluation) > 1:
        raise ValueError("Changed dataset across jobs")
    return results


def _archive(path, root, state, full):
    sums = {}
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=5) as z:
        def add(key, data):
            z.writestr(key, data)
            sums[key] = hashlib.sha256(data).hexdigest()

        add("status.json", encode(state))
        add("plan.json", encode(plan()))
        rows = [",".join(("job", *METRICS))]
        for name in sorted(state["done"]):
            folder = root / "jobs" / name
            metrics = read(folder / "eval/report.json")["metrics"]
            rows.append(",".join([name, *(str(metrics[k]) for k in METRICS)]))
            for stage in ("fit", "eval"):
                for file in ("report.json", "receipt.json"):
                    add(f"{name}/{stage}/{file}", (folder / stage / file).read_bytes())
            if full:
                data = (folder / PRED).read_bytes()
                if hashlib.sha256(data).hexdigest() != read(folder / "eval/report.json")["predictions_sha256"]:
                    raise ValueError("Predictions changed during export")
                add(f"{name}/{PRED}", data)
        add("summary.csv", ("\n".join(rows)+"\n").encode())
        z.writestr("SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sorted(sums.items())))
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid export")


def split(path, folder):
    """Emit raw binary slices with a compact verification manifest."""
    folder.mkdir()
    manifest = dict(sha256=sha(path), bytes=path.stat().st_size, parts=[])
    with path.open("rb") as stream:
        while chunk := stream.read(PART_SIZE):
            name = f"pilot17-{len(manifest['parts'])+1:03d}.part"
            (folder / name).write_bytes(chunk)
            manifest["parts"].append(hashlib.sha256(chunk).hexdigest())
    save(folder / "parts.json", manifest)


def join(folder, target):
    """Verify slices before publishing a new file without overwriting existing results."""
    manifest = read(folder / "parts.json")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        path = Path(tmp) / RESULT
        with path.open("xb") as out:
            for i, digest in enumerate(manifest["parts"], 1):
                part = folder / f"pilot17-{i:03d}.part"
                if part.stat().st_size > PART_SIZE or sha(part) != digest:
                    raise ValueError(f"Bad part {i}")
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, out)
        if sha(path) != manifest["sha256"] or path.stat().st_size != manifest["bytes"]:
            raise ValueError("Incomplete result")
        target.hardlink_to(path)


def package(root, state):
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        for file in (SUMMARY, RESULT):
            _archive(stage / file, root, state, file == RESULT)
        digest = sha(stage / RESULT)
        if (stage / RESULT).stat().st_size > PART_SIZE:
            parts = Path(tempfile.mkdtemp(prefix="parts-", dir=root))
            split(stage / RESULT, parts / "send")
            state["parts"] = f"{parts.name}/send"
        for file in (SUMMARY, RESULT):
            os.replace(stage / file, root / file)
        save(root / "exports.json", dict(summary_sha256=sha(root / SUMMARY), results_sha256=digest,
                                         parts=state.get("parts")))
        save(root / "status.json", state)
    print(f"{state['status']} {len(state['done'])}/{len(plan())}. Summary: {root / SUMMARY}", flush=True)
    if state.get("parts"):
        print("Send all parts including parts.json from", root / state["parts"], flush=True)


def schedule(app, root, cards, identity, valid, done, lock_fd=None):
    jobs = plan()
    pending = queue.Queue()
    for name in jobs:
        if name not in done:
            pending.put(name)
    mutex = threading.Lock()
    state = dict(status="RUNNING", started=now(), identity=identity, active={}, done=dict(done), failed={},
                 pid=os.getpid(), total=len(jobs))

    def publish():
        state["updated"] = now()
        save(root / "status.json", state)

    def worker(gpu):
        while not pending.empty() and not (root / "STOP").exists():
            if not still_idle(gpu, cards[gpu][0]) or (root / "STOP").exists():
                break
            try:
                name = pending.get_nowait()
            except queue.Empty:
                break
            with mutex:
                state["active"][gpu] = name
                publish()
            try:
                ap = run_job(app, root, name, jobs[name], gpu, cards[gpu], valid, lock_fd)
            except Exception as exc:
                print(now(), name, type(exc).__name__, exc, flush=True)
                with mutex:
                    state["failed"][name] = type(exc).__name__
            else:
                print(now(), name, "validated AP", ap, flush=True)
                with mutex:
                    state["done"][name] = ap
            finally:
                with mutex:
                    state["active"].pop(gpu)
                    publish()

    publish()
    if cards:
        with ThreadPoolExecutor(max_workers=len(cards)) as pool:
            list(pool.map(worker, cards))
    state["done"] = completed(root, valid)
    state["updated"] = now()
    state["status"] = "PASS" if len(state["done"]) == len(jobs) else "PARTIAL"
    package(root, state)
    return 0 if state["status"] == "PASS" else 2


@contextmanager
def lock(root):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "run.lock").open("a") as out:
        try:
            fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Pilot 17 already running here") from None
        yield out.fileno()


def show(root):
    if not (root / "status.json").exists():
        print(f"No status yet. See {root / 'run.log'}")
        return
    state = read(root / "status.json")
    if state["status"] == "RUNNING":
        try:
            with lock(root):
                state.update(status="INTERRUPTED", active={})
        except RuntimeError:
            pass
    print(f"{state['status']} {len(state['done'])}/{state['total']} at {state['updated']}")
    print("Active:", state["active"], "Failed:", state["failed"])
    if state["status"] in ("PASS", "PARTIAL"):
        print("Summary:", root / SUMMARY)
        print("Results:", root / (state.get("parts") or RESULT))


def detach(root):
    """Linux only. No imports of torch or live threads in the supervisor at fork."""
    if sys.platform != "linux":
        raise RuntimeError("Background launch requires Linux. Use run for foreground operation.")
    sys.stdout.flush()
    sys.stderr.flush()
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with (root / "run.log").open("ab") as log, open(os.devnull, "rb") as source:
        pid = os.fork()
        if pid:
            print(f"Started PID {pid}. Log: {root / 'run.log'}", flush=True)
            return False
        os.setsid()
        os.dup2(source.fileno(), 0)
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "status", "pack", "check", "join"),
                        nargs="?", default="start")
    parser.add_argument("--work", type=Path, default=Path.home() / "vv-pilot17")
    parser.add_argument("--data", type=Path, default=Path.home() / "vv-datasets")
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu_check and args.action != "check":
        parser.error("--cpu-check is for check only")
    app = Path(sys.argv[0]).resolve(strict=True)
    root = args.work.expanduser().resolve()
    if args.action == "status":
        show(root)
        return 0
    if args.action == "join":
        if not (args.parts and args.output):
            parser.error("Use join --parts DIR --output NEW.zip")
        join(args.parts, args.output)
        print("Verified", sha(args.output), args.output)
        return 0
    os.umask(0o077)
    identity = check_kit(app)
    if root.exists() and any(root.iterdir()) and not (root / "run.lock").is_file():
        raise ValueError("Choose an empty --work on first use")
    with lock(root) as lock_fd:
        if (root / "identity.json").exists():
            if read(root / "identity.json") != identity:
                raise ValueError("Kit changed. Use a fresh --work directory.")
        else:
            save(root / "identity.json", identity)
        # Workers use a local immutable-by-convention copy if the incoming
        # archive gets moved or replaced during a long queue.
        local = root / "kit.zip"
        if not local.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                frozen = Path(tmp) / "kit.zip"
                shutil.copyfile(app, frozen)
                frozen.rename(local)
        if sha(local) != identity["kit_sha256"]:
            raise ValueError("Changed private kit copy")
        app = local
        if args.action != "pack":
            print("Checking original datasets and local copies...", flush=True)
            prepare(args.data.expanduser().resolve(), root)
        valid = {f.stem: sha(f) for f in (root / "data/VisDrone2019-DET-val/images").glob("*.jpg")}
        if len(valid) != COUNTS["val"]:
            raise ValueError("Wrong validation set")
        done = completed(root, valid)
        if args.action == "pack" or (len(done) == len(plan()) and args.action != "check"):
            return schedule(app, root, {}, identity, valid, done)
        if (root / "STOP").exists() and args.action != "check":
            raise ValueError("STOP present. Remove it before resuming.")
        (root / "attempts").mkdir(exist_ok=True)
        detected = {"cpu": ("", "")} if args.cpu_check else available(args.gpus)
        cards = {}
        for gpu, (uid, driver) in detected.items():
            cards[gpu] = (uid, probe(app, root, uid, driver, "cpu" if args.cpu_check else "cuda"))
        print("PASS: kit, data, imports and devices", list(cards), flush=True)
        if args.action == "check":
            return 0
        if args.action == "start" and not detach(root):
            return 0
        return schedule(app, root, cards, identity, valid, done, lock_fd)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, BadZipFile, KeyError, subprocess.SubprocessError) as error:
        print(f"Pilot 17: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
