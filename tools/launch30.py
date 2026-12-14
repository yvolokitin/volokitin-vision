"""Measure Pilot 30 offline on one idle RTX 3090 and return a small verified archive."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.launch29 import DOMAINS, HEAD, HEAD_SHA, PART_SIZE, RF, check_inputs, detach, select
from tools.night09 import WEIGHTS, encode, environment, now, read, save, sha, still_idle


RESULT = "VV-Pilot30-results.zip"
ENTRY = b"from tools.launch30 import main\nmain()\n"
ROWS_PER_FRAME = 12 * 3
MAX_BYTES = 512 * 2**20


def check_kit(path):
    """Inspect as data. The externally recorded ZIP hash pins the trusted copy."""
    digest = sha(path)
    with ZipFile(path) as z:
        names = z.namelist()
        if len(names) > 100 or len(set(names)) != len(names):
            raise ValueError("Invalid or duplicate Pilot 30 members")
        for info in z.infolist():
            name = PurePosixPath(info.filename)
            if (info.file_size > 2**20 or info.filename != info.orig_filename or info.is_dir()
                    or info.flag_bits & 1 or info.compress_type not in (ZIP_DEFLATED, ZIP_STORED)
                    or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG)
                    or name.is_absolute() or ".." in name.parts or "\\" in str(name) or str(name) != info.filename
                    or (name.suffix != ".py" and str(name) not in
                        ("kit.json", HEAD, "LICENSE", "benchmarks/protocol30.md"))):
                raise ValueError(f"Invalid Pilot 30 member {info.filename}")
        required = {HEAD, "LICENSE", "kit.json", "__main__.py", "tools/__init__.py",
                    "tools/night09.py", "tools/launch29.py", "tools/launch30.py", "benchmarks/limits28.py",
                    "benchmarks/pilot30.py", "benchmarks/routes30.py", "benchmarks/protocol30.md",
                    "volokitin_vision/__init__.py"}
        if not required.issubset(names) or z.read("__main__.py") != ENTRY:
            raise ValueError("Incomplete Pilot 30 kit")
        files = {k: hashlib.sha256(z.read(k)).hexdigest() for k in names if k != "kit.json"}
        if files[HEAD] != HEAD_SHA or z.read("kit.json") != encode(dict(format="vv-pilot30/1", files=files)):
            raise ValueError("Invalid Pilot 30 kit or checkpoint")
    return digest


def worker():
    """Only this subprocess imports model libraries. No network or user site."""
    from importlib.metadata import version
    import platform

    def offline(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            raise RuntimeError("Pilot 30 is offline")

    sys.addaudithook(offline)
    if version("rfdetr") != "1.13.2":
        raise RuntimeError("Use the existing environment with rfdetr==1.13.2")
    import torch
    from rfdetr import RFDETRSmall  # noqa: F401
    from torchvision.ops import nms
    import volokitin_vision
    from benchmarks import limits28, pilot30, routes30, vote_adapter

    for module in (volokitin_vision, pilot30, routes30, limits28, vote_adapter):
        if not module.__file__.startswith(sys.path[0] + "/"):
            raise RuntimeError(f"Unexpected module outside this kit: {module.__name__}")
    if len(pilot30.METHODS) * pilot30.REPEATS != ROWS_PER_FRAME:
        raise RuntimeError("Measurement schedule changed")
    with ZipFile(sys.path[0]) as z:
        if hashlib.sha256(z.read("benchmarks/protocol30.md")).hexdigest() != pilot30.PROTOCOL:
            raise RuntimeError("Measurement protocol changed")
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
    if sha(head) != HEAD_SHA or vote_adapter.load_head(head)[1]["seed"] != 42:
        raise ValueError("Expected the frozen cross-42 head")
    nms(torch.tensor([[0., 0., 1., 1.]], device=device), torch.ones(1, device=device), .5)
    versions = {k: version(k) for k in ("torchvision", "numpy", "pillow", "rfdetr")}
    versions.update(python=platform.python_version(), torch=str(torch.__version__), cuda=str(torch.version.cuda))
    save(tmp/"versions.json", versions)
    if sys.argv[4] == "measure":
        if device != "cuda" or sha(tmp/RF) != WEIGHTS:
            raise RuntimeError("Changed inputs or missing CUDA device")
        pilot30.run(kit/"data", tmp/RF, head, tmp/"output", device)


def invoke(app, kit, root, tmp, gpu, fd, measure=False):
    code = "import sys; sys.path.insert(0,sys.argv.pop(1)); from tools.launch30 import worker; worker()"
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
            (folder/f"pilot30-{len(checks)+1:03d}.part").write_bytes(piece)
            checks.append(hashlib.sha256(piece).hexdigest())
    save(folder/"parts.json", dict(sha256=sha(path), bytes=path.stat().st_size, parts=checks))


def join(folder, output):
    index = folder/"parts.json"
    if index.stat().st_size > 64 * 1024:
        raise ValueError("Oversized parts manifest")
    record = read(index)
    size, checks = record["bytes"], record["parts"]
    if (type(size) is not int or not 0 < size <= MAX_BYTES or not isinstance(checks, list)
            or len(checks) != (size + PART_SIZE - 1) // PART_SIZE):
        raise ValueError("Invalid parts manifest")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/RESULT
        with path.open("xb") as stream:
            for i, digest in enumerate(checks):
                part = folder/f"pilot30-{i+1:03d}.part"
                if part.stat().st_size != min(PART_SIZE, size-i*PART_SIZE) or sha(part) != digest:
                    raise ValueError(f"Invalid part {i+1}")
                stream.write(part.read_bytes())
        if sha(path) != record["sha256"] or path.stat().st_size != size:
            raise ValueError("Incomplete result")
        output.hardlink_to(path)
    print("Verified", sha(output), output)


def package(root, tmp, fingerprint, gpu, versions, started):
    """Publish only complete records. A negative research result is still a valid return."""
    output = tmp/"output"
    config = read(output/"config.json")
    if (config["device"] != "cuda" or config["version"] != "1.13.2" or config["rf"] != WEIGHTS
            or config["checkpoint"] != HEAD_SHA or config["torch"] != versions["torch"]):
        raise ValueError("Unexpected measurement configuration")
    names = ["config.json"]
    gates, deployment = {}, {}
    for domain, count in DOMAINS.items():
        path = output/f"{domain}.jsonl"
        report = read(output/f"{domain}.json")
        with path.open("rb") as rows:
            if (report["file_sha256"] != sha(path) or sum(1 for _ in rows) != count * ROWS_PER_FRAME
                    or type(report["cuda_gate"]) is not bool or type(report["deployment_gate"]) is not bool):
                raise ValueError(f"Missing measurements for {domain}")
        gates[domain] = report["cuda_gate"]
        deployment[domain] = report["deployment_gate"]
        names.extend([path.name, f"{domain}.json"])
    files = {name: sha(output/name) for name in names}
    receipt = dict(format="vv-pilot30-results/1", kit_sha256=fingerprint, files=files,
                   gpu=gpu, versions=versions, started=started, finished=now())
    raw = encode(receipt)
    sizes = {name: (output/name).stat().st_size for name in names}
    if (sum(sizes.values()) + len(raw) > MAX_BYTES or
            any(size > (256 if name.endswith(".jsonl") else 8) * 2**20 for name, size in sizes.items())):
        raise ValueError("Measurement files exceed verifier limits")
    path = tmp/RESULT
    with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=9) as z:
        for name in names:
            z.write(output/name, name)
        z.writestr("receipt.json", raw)
    with ZipFile(path) as z:
        if z.read("receipt.json") != raw or path.stat().st_size > MAX_BYTES:
            raise ValueError("Unexpected result archive")
        for name, digest in files.items():
            with z.open(name) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(f"Changed return file {name}")
    parts = None
    if path.stat().st_size > PART_SIZE:
        parts = Path(tempfile.mkdtemp(dir=root, prefix="parts-"))/"send"
        split(path, parts)
    (root/RESULT).hardlink_to(path)
    return dict(result_sha256=sha(path), bytes=path.stat().st_size, parts=str(parts) if parts else None,
                cuda_gate=gates, all_cuda_gates=all(gates.values()),
                deployment_gate=deployment, all_deployment_gates=all(deployment.values()))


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
                # A status query never runs the detector or changes the stored evidence.
                attempt = record["attempt"]
                if Path(attempt).name != attempt or not attempt.startswith("attempt-"):
                    raise ValueError("Invalid run directory")
                total = 0
                for domain in DOMAINS:
                    path = root/attempt/"output"/f"{domain}.jsonl"
                    try:
                        with path.open("rb") as stream:
                            total += sum(chunk.count(b"\n") for chunk in iter(lambda: stream.read(2**20), b""))
                    except FileNotFoundError:
                        continue
                print(f"RUNNING {total}/{sum(DOMAINS.values()) * ROWS_PER_FRAME} requests")
            else:
                record["status"] = "INTERRUPTED"
    if record["status"] == "PASS" and sha(root/RESULT) != record.get("result_sha256"):
        raise ValueError("Changed result archive")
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
            or (root.exists() and any(root.iterdir()) and not (root/"kit.zip").is_file())):
        raise ValueError("Use an empty --work outside the Pilot 09 directory")
    root.mkdir(exist_ok=True, parents=True)
    with (root/"run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Pilot 30 is already running") from None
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
        try:
            with tempfile.TemporaryDirectory(dir=root, prefix="attempt-") as temp:
                tmp = Path(temp)
                save(root/"status.json", dict(state, attempt=tmp.name))
                # RF-DETR may check or update its inputs. Keep its only writable copy here.
                shutil.copyfile(kit/RF, tmp/RF)
                if not still_idle(str(gpu["index"]), gpu["uuid"]) or select(str(gpu["index"])) != gpu:
                    raise RuntimeError("Selected GPU is no longer idle")
                observed = invoke(app, kit, root, tmp, gpu, fd, True)
                if observed != versions or sha(app) != identity:
                    raise ValueError("Runtime changed during measurement")
                check_inputs(kit)
                result = package(root, tmp, identity, gpu, versions, state["started"])
                state.update(status="PASS", **result)
        except BaseException as exc:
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
    parser.add_argument("--work", type=Path, default=Path.home()/"vv-pilot30")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--parts", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.cpu_check and args.action != "check":
        parser.error("--cpu-check requires check")
    try:
        execute(args)
    except (OSError, ValueError, RuntimeError, BadZipFile, TypeError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Pilot 30: {exc}. See {args.work/'run.log'}\n")
