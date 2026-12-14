"""One offline Pilot 29 latency measurement on one idle physical RTX 3090."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile

from tools.night09 import WEIGHTS, _smi, available, encode, environment, now, read, save, sha, still_idle

HEAD = "VV-Vote-22.vvpt"
HEAD_SHA = "8b7025af2d090b3ac1683f5670e29338350e601fd0577fbaaa33135cd625f6ee"
MANIFEST09 = "4ccf03bf3cac755d8d168d822a9895599cd05294c113a3cdf1a90ed997721944"
RF = "rf-detr-small.pth"
RESULT = "VV-Pilot29-results.zip"
PART_SIZE = 15*2**20
DOMAINS = {"native8": 4, "uav": 32, "sea": 45}


def check_kit(path):
    """Read the kit as data. The externally recorded ZIP hash identifies the exact run."""
    with ZipFile(path) as z:
        if len(z.infolist()) > 100 or any(f.file_size > 2**20 for f in z.infolist()):
            raise ValueError("Oversized Pilot 29 kit")
        meta = json.loads(z.read("kit.json"))
        files = meta.get("files") if isinstance(meta, dict) else None
        if (not isinstance(files, dict) or meta.get("format") != "vv-pilot29/1" or files.get(HEAD) != HEAD_SHA
                or len(z.namelist()) != len(files)+1 or set(z.namelist()) != set(files) | {"kit.json"}
                or not {"__main__.py", "tools/launch29.py", "benchmarks/limits28.py", "LICENSE"} <= files.keys()
                or any(hashlib.sha256(z.read(p)).hexdigest() != h for p, h in files.items())):
            raise ValueError("Invalid Pilot 29 kit")
    return sha(path)


def check_inputs(kit):
    if sha(kit/"kit.json") != MANIFEST09 or sha(kit/RF) != WEIGHTS:
        raise ValueError("Expected the original extracted Pilot 09 kit and RF-DETR Small weights")
    files = read(kit/"kit.json")["files"]
    for domain, count in DOMAINS.items():
        subset = [p for p in files if p.startswith(f"data/{domain}/valid/")]
        if len(subset) != count+1 or any(sha(kit/p) != files[p] for p in subset):
            raise ValueError(f"Changed Pilot 09 {domain} validation files")


def select(request):
    if request != "auto" and not request.isdecimal():
        raise ValueError("Use one nvidia-smi index or auto")
    allowed = available(request)
    rows = csv.reader(_smi("--query-gpu=index,uuid,name"))
    for row in rows:
        index, uid, name = (x.strip() for x in row)
        if (name == "NVIDIA GeForce RTX 3090" and index in allowed
                and allowed[index][0] == uid and still_idle(index, uid)):
            return dict(index=int(index), uuid=uid, driver=allowed[index][1], name=name)
    raise RuntimeError("No eligible idle RTX 3090")


def worker():
    """Invoked only in a fresh isolated interpreter with a private cache."""
    from importlib.metadata import version
    import platform

    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("Pilot 29 is offline")

    sys.addaudithook(offline)
    if version("rfdetr") != "1.13.2":
        raise RuntimeError("Use the existing environment with rfdetr==1.13.2")
    import torch
    from rfdetr import RFDETRSmall  # noqa: F401
    from torchvision.ops import nms
    import volokitin_vision
    from benchmarks import budget27, limits28, vote_adapter

    if not all(m.__file__.startswith(sys.path[0]+"/") for m in (volokitin_vision, budget27, limits28)):
        raise RuntimeError("Unexpected module outside this kit")
    torch.set_num_threads(1)
    head, kit, tmp = map(Path, sys.argv[1:4])
    uid = os.environ["CUDA_VISIBLE_DEVICES"]
    device = "cuda" if uid else "cpu"
    if device == "cuda":
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible GPU")
        props = torch.cuda.get_device_properties(0)
        actual = str(props.uuid).removeprefix("GPU-")
        if props.name != "NVIDIA GeForce RTX 3090" or actual.lower() != uid.removeprefix("GPU-").lower():
            raise RuntimeError("CUDA device identity changed")
    if vote_adapter.load_head(head)[1]["seed"] != 42:
        raise ValueError("Expected the frozen cross-42 head")
    nms(torch.tensor([[0., 0., 1., 1.]], device=device), torch.ones(1, device=device), .5)
    versions = {k: version(k) for k in ("torchvision", "numpy", "pillow", "rfdetr")}
    versions.update(python=platform.python_version(), torch=str(torch.__version__), cuda=str(torch.version.cuda))
    save(tmp/"versions.json", versions)
    if sys.argv[4] == "measure":
        if device != "cuda" or sha(tmp/RF) != WEIGHTS or sha(head) != HEAD_SHA:
            raise RuntimeError("Changed inputs or missing CUDA device")
        limits28.run(kit/"data", tmp/RF, head, None, tmp/"output", device)


def invoke(app, kit, root, tmp, gpu, fd, measure=False):
    code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from tools.launch29 import worker; worker()"
    args = [sys.executable, "-I", "-B", "-u", "-c", code, str(app), str(root/HEAD), str(kit), str(tmp),
            "measure" if measure else "check"]
    env = environment(root, gpu["uuid"] if gpu else "")
    env.update(TMPDIR=str(tmp), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (root/"run.log").open("ab") as log:
        subprocess.run(args, cwd=tmp, env=env, stdin=subprocess.DEVNULL, stdout=log,
                       stderr=subprocess.STDOUT, pass_fds=(fd,), check=True, timeout=None if measure else 180)
    return read(tmp/"versions.json")


def split(path, folder):
    folder.mkdir()
    checks = []
    with path.open("rb") as stream:
        while piece := stream.read(PART_SIZE):
            (folder/f"pilot29-{len(checks)+1:03d}.part").write_bytes(piece)
            checks.append(hashlib.sha256(piece).hexdigest())
    save(folder/"parts.json", dict(sha256=sha(path), bytes=path.stat().st_size, parts=checks))


def join(folder, output):
    record = read(folder/"parts.json")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/RESULT
        with path.open("xb") as stream:
            for i, digest in enumerate(record["parts"], 1):
                part = folder/f"pilot29-{i:03d}.part"
                if part.stat().st_size > PART_SIZE or sha(part) != digest:
                    raise ValueError(f"Invalid part {i}")
                stream.write(part.read_bytes())
        if not record["parts"] or sha(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError("Incomplete result")
        output.hardlink_to(path)
    print("Verified", sha(output), output)


def package(root, tmp, fingerprint, gpu, versions, started):
    output = tmp/"output"
    config = read(output/"config.json")
    if (config["device"] != "cuda" or config["version"] != "1.13.2" or config["rf"] != WEIGHTS
            or config["checkpoint"] != HEAD_SHA or config["torch"] != versions["torch"]):
        raise ValueError("Unexpected measurement configuration")
    names = ["config.json"]
    for domain, count in DOMAINS.items():
        path = output/f"{domain}.jsonl"
        report = read(output/f"{domain}.json")
        with path.open("rb") as rows:
            if (report["file_sha256"] != sha(path) or sum(1 for _ in rows) != count*9
                    or type(report["cuda_gate"]) is not bool):
                raise ValueError(f"Missing measurements for {domain}")
        names.extend([path.name, f"{domain}.json"])
    files = {name: sha(output/name) for name in names}
    receipt = dict(format="vv-pilot29-results/1", kit_sha256=fingerprint, files=files,
                   gpu=gpu, versions=versions, started=started, finished=now())
    path = tmp/RESULT
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=6) as z:
        for name in names:
            z.write(output/name, name)
        z.writestr("receipt.json", encode(receipt))
    with ZipFile(path) as z:
        if any(hashlib.sha256(z.read(k)).hexdigest() != v for k, v in files.items()):
            raise ValueError("Changed return files")
    parts = None
    if path.stat().st_size > PART_SIZE:
        parts = Path(tempfile.mkdtemp(dir=root, prefix="parts-"))/"send"
        split(path, parts)
    (root/RESULT).hardlink_to(path)
    return dict(result_sha256=sha(path), parts=str(parts) if parts else None)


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


def status(root):
    if not (root/"status.json").exists():
        print(f"No status yet. See {root/'run.log'}")
        return
    record = read(root/"status.json")
    if record["status"] == "RUNNING":
        with (root/"run.lock").open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                record["status"] = "INTERRUPTED"
    print(encode(record).decode().strip())
    print("Log:", root/"run.log")
    if record["status"] == "PASS":
        print("Results:", root/RESULT)
        if record.get("parts"):
            print("Transfer all parts including parts.json from", record["parts"])


def execute(args):
    root, kit = args.work.expanduser().resolve(), args.kit09.expanduser().resolve()
    if args.action == "status":
        return status(root)
    if args.action == "join":
        if not (args.output and args.parts):
            raise ValueError("Use join --parts DIR --output NEW.zip")
        return join(args.parts, args.output)
    os.umask(0o077)
    src = Path(sys.argv[0]).resolve(strict=True)
    identity = check_kit(src)
    if (root.is_relative_to(kit) or root.is_relative_to((Path.home()/"vv-pilot09").resolve())
            or (root.exists() and any(root.iterdir()) and not (root/"run.lock").is_file())):
        raise ValueError("Use an empty --work outside the Pilot 09 directory")
    root.mkdir(exist_ok=True, parents=True)
    with (root/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Pilot 29 is already running") from None
        fd = lock.fileno()
        app = root/"kit.zip"
        if not app.exists():
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                frozen = Path(tmp)/"app.zip"
                shutil.copyfile(src, frozen)
                frozen.rename(app)
        if sha(app) != identity:
            raise ValueError("Different kit. Choose a new --work")
        if (root/RESULT).exists():
            if sha(root/RESULT) != read(root/"status.json").get("result_sha256"):
                raise ValueError("Unexpected existing return. Choose a new --work")
            return status(root)
        head = root/HEAD
        if not head.exists():
            with ZipFile(app) as z, head.open("xb") as target:
                target.write(z.read(HEAD))
        if sha(head) != HEAD_SHA:
            raise ValueError("Changed vote head")
        print("Checking Pilot 09 inputs and runtime...", flush=True)
        check_inputs(kit)
        gpu = None if args.cpu_check else select(args.gpu)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            versions = invoke(app, kit, root, Path(tmp), gpu, fd)
        print("PASS preflight", versions, gpu or "CPU", flush=True)
        if args.action == "check":
            return
        if args.action == "start" and not detach(root):
            return
        state = dict(status="RUNNING", started=now(), gpu=gpu, kit_sha256=identity, pid=os.getpid())
        save(root/"status.json", state)
        try:
            with tempfile.TemporaryDirectory(dir=root) as temp:
                tmp = Path(temp)
                # Keep the original kit read-only even for RF-DETR's weight checks.
                shutil.copyfile(kit/RF, tmp/RF)
                if not still_idle(str(gpu["index"]), gpu["uuid"]) or select(str(gpu["index"])) != gpu:
                    raise RuntimeError("Selected GPU is no longer idle")
                observed = invoke(app, kit, root, tmp, gpu, fd, True)
                if observed != versions or sha(app) != identity:
                    raise ValueError("Runtime changed during measurement")
                result = package(root, tmp, identity, gpu, versions, state["started"])
                state.update(status="PASS", **result)
        except Exception as exc:
            state.update(status="FAILED", reason=type(exc).__name__)
            raise
        finally:
            save(root/"status.json", dict(state, finished=now()))
        status(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "run", "status", "check", "join"),
                        nargs="?", default="start")
    parser.add_argument("--kit09", type=Path, default=Path.home()/"vv-pilot09/kit")
    parser.add_argument("--work", type=Path, default=Path.home()/"vv-pilot29")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu_check and args.action != "check":
        parser.error("--cpu-check requires check")
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError, BadZipFile, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Pilot 29: {exc}. See {args.work/'run.log'}\n")
