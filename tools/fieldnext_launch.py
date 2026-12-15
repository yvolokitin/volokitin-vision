"""Run a two-stage COCO experiment with one isolated worker per idle RTX 3090."""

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
import traceback
from pathlib import Path

from tools import cocolab_data
from tools import fieldnext_kit as kit
from tools import fieldnext_verify as verify
from tools.launch29 import detach
from tools.launch31 import schedule
from tools.launch_cocolab import evaluator, invoke, offline, preflight
from tools.night09 import encode, now, read, save, sha
from tools.pack_cocolab import archive, digest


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
        from benchmarks import cocolab, fieldnext_train

        if any(
            not m.__file__.startswith(str(app) + "/")
            for m in (fieldnext_train, volokitin_vision)
        ):
            raise ImportError("Unexpected worker import path")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        versions = cocolab.runtime(device)
        if name == "probe":
            result = fieldnext_train.probe(app, device, folder)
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
        stage, variant = kit.job_key(name)
        if not uid or work.name != name:
            raise RuntimeError("Training requires an assigned GPU and job")
        root = work.parent.parent
        run = read(root / "runs.json")[-1]
        if run["kit_sha256"] != identity or not any(
            row["uuid"] == uid and row["versions"] == versions
            for row in run["cards"].values()
        ):
            raise RuntimeError("Preflight identity changed")
        if stage == "final" and name not in read(root / "selection.json")["finalists"]:
            raise ValueError("Job was not selected on the training holdout")
        row = fieldnext_train.trial(
            app, work, Path(run["data"]), (stage, variant), device
        )
        row.update(
            kit_sha256=identity,
            job=name,
            uuid=uid,
            versions=versions,
            log_sha256=sha(work / "fit/loss.jsonl"),
        )
        verify.validate_row(row, name, identity)
        save(work / "complete.json", row)


def completed(folder, name, identity):
    path = folder / "complete.json"
    if not path.exists():
        return None
    row = verify.parse(path.read_bytes())
    verify.validate_row(row, name, identity)
    steps = kit.STEPS[kit.job_key(name)[0]]
    expected = {
        **row["files"],
        f"fit/step-{steps}.pt": row["source_sha256"],
        "fit/options.json": row["options_sha256"],
        "fit/loss.jsonl": row["log_sha256"],
        "speed.json": row["speed_sha256"],
    }
    for key, fingerprint in expected.items():
        if sha(folder / key) != fingerprint:
            raise ValueError(f"Changed artifact {name}/{key}")
    return row


def deliver(root, identity, selection):
    primary = selection["primary"]
    variant = kit.job_key(primary)[1]
    files = {
        "plan.json": encode(kit.plan()),
        "runs.json": (root / "runs.json").read_bytes(),
        "selection.json": encode(selection),
    }
    for name in (*kit.SCREEN, *selection["finalists"]):
        work = root / "jobs" / name
        if completed(work, name, identity) is None:
            raise RuntimeError(f"Incomplete trial {name}")
        for key in verify.FIELDS:
            files[f"{name}/{key}"] = (work / key).read_bytes()
    source = root / "jobs" / primary
    files[verify.PROOF] = (source / f"VV-COCO-{variant}.bin").read_bytes()
    receipt = {
        "kit_sha256": identity,
        "files": {k: digest(v) for k, v in files.items()},
    }
    files["receipt.json"] = encode(receipt)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        archive(stage / kit.RESULT, files)
        shutil.copyfile(source / f"VV-COCO-{variant}.zip", stage / kit.MODEL)
        verify.read_results((stage / kit.RESULT).read_bytes(), identity)
        outputs = {key: sha(stage / key) for key in (kit.RESULT, kit.MODEL)}
        for key in outputs:
            os.replace(stage / key, root / key)
    return outputs


def progress(folder):
    total = kit.STEPS[kit.job_key(folder.name)[0]]
    path = folder / "fit/loss.jsonl"
    if not path.is_file():
        return "preparing inputs"
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - 8192))
        lines = f.readlines()
    valid = []
    for line in reversed(lines):
        try:
            row = json.loads(line)
            valid.append((row["step"], row["seconds"], row["loss"]))
        except (ValueError, TypeError, KeyError):
            continue
        if len(valid) > 1 and (
            row["seconds"] >= valid[-2][1] or row["step"] >= valid[-2][0]
        ):
            valid.pop()
            break
    if not valid:
        return "waiting for training log"
    step, seconds, loss = valid[0]
    if step == total:
        return f"{step}/{total} exporting and scoring"
    note = ""
    if len(valid) > 1:
        rate = (step - valid[-1][0]) / (seconds - valid[-1][1])
        note = f" {rate:.2f} steps/s, ~{(total - step) / rate / 3600:.2f} h of training left on this job"
    return f"{step}/{total} loss {loss:.4f}" + note


def status(root):
    if not (root / "status.json").is_file():
        print("No run yet.", root)
        return
    row = read(root / "status.json")
    state = row["status"]
    if state == "RUNNING":
        with (root / "run.lock").open("rb") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                state = "INTERRUPTED"
    print(state, row["stage"], f"{len(row['done'])}/{kit.TOTAL}", row["at"])
    for gpu, name in row["active"].items():
        print("GPU", gpu, name, progress(root / "jobs" / name))
    for name in row["done"]:
        trial = read(root / "jobs" / name / "complete.json")
        m = trial["evaluation"]["metrics"]
        print(
            f"{name:16} {trial['evaluation']['split']:18} AP {m['AP']:.2f} AP50 {m['AP50']:.2f} AP75 {m['AP75']:.2f}"
        )
    if row["failed"]:
        print(row["failed"])
    if (root / "selection.json").exists():
        print(
            "Primary chosen before val2017:", read(root / "selection.json")["primary"]
        )
    if state == "PASS":
        for key in (kit.RESULT, kit.MODEL):
            if sha(root / key) != row["outputs"][key]:
                raise ValueError("Changed result file")
            print(
                "Return", root / key, (root / key).stat().st_size, row["outputs"][key]
            )
    print("Log", root / "run.log")


def default_cache(home):
    # The preceding kit often unpacked its archives in its own work directory.
    prior = home / "vv-coco-lab"
    if all(
        (prior / "coco2017" / d).is_dir()
        for d in ("train2017", "val2017", "annotations")
    ):
        return prior
    return home / "vv-datasets"


def supervise(app, root, args, fd):
    identity = kit.check(app)
    marker = root / "kit.sha256.json"
    if marker.exists():
        if read(marker) != identity:
            raise ValueError("Use the original Field Next kit for this directory")
    else:
        if any(p.name != "run.lock" for p in root.iterdir()):
            raise ValueError("Expected a fresh Field Next directory")
        save(marker, identity)
    done = []
    stage = "preflight"

    def update(active, failed, state="RUNNING", outputs=None):
        save(
            root / "status.json",
            {
                "status": state,
                "at": now(),
                "stage": stage,
                "active": active,
                "done": done,
                "failed": failed,
                "outputs": outputs,
            },
        )

    def restored(names):
        rows = {}
        for name in names:
            row = completed(root / "jobs" / name, name, identity)
            if row is not None:
                rows[name] = row
                if name not in done:
                    done.append(name)
        return rows

    def lock_selection():
        selected = kit.select(restored(kit.SCREEN))
        dest = root / "selection.json"
        if dest.exists():
            if read(dest) != selected:
                raise ValueError("Selection changed after the development screen")
        else:
            if any((root / "jobs").glob("final-*")):
                raise ValueError("Missing prior selection for existing finalists")
            save(dest, selected)
        print("Locked selection", selected, flush=True)
        return selected

    def finish(selection):
        nonlocal stage
        stage = "complete"
        outputs = deliver(root, identity, selection)
        update({}, {}, "PASS", outputs)
        print("PASS", len(done), outputs, flush=True)

    try:
        screen = restored(kit.SCREEN)
        selection = None
        if len(screen) == len(kit.SCREEN):
            selection = lock_selection()
            restored(selection["finalists"])
            if len(done) == kit.TOTAL:
                finish(selection)
                return
        elif (root / "selection.json").exists():
            raise ValueError("Screen evidence is missing after selection")
        if (
            platform.system() != "Linux"
            or platform.machine() != "x86_64"
            or sys.version_info[:2] != (3, 12)
        ):
            raise RuntimeError(
                "Use the workstation's Linux x86_64 Python 3.12 environment"
            )
        cards = preflight(app, root, identity, args.gpus, fd)
        print(
            "PASS preflight, GPUs", sorted(cards), "prior jobs", len(done), flush=True
        )
        if args.command == "check":
            return
        stage = "COCO data"
        update({}, {})
        if args.command == "start" and not detach(root):
            return
        data = cocolab_data.prepare(root, args.cache, offline=args.offline)
        required = (2**30) * 2 + (kit.TOTAL - len(done)) * 512 * 2**20
        if shutil.disk_usage(root).free < required:
            raise OSError(
                "Allow up to 8 GiB for training and reports in addition to COCO"
            )
        history = root / "runs.json"
        runs = read(history) if history.exists() else []
        runs.append(
            {"start": now(), "kit_sha256": identity, "data": str(data), "cards": cards}
        )
        save(history, runs)

        def execute(index, card, name):
            folder = root / "jobs" / name
            invoke(app, root, folder, card["uuid"], name, identity, fd)
            if completed(folder, name, identity) is None:
                raise RuntimeError(f"Incomplete trial {name}")

        if selection is None:
            stage = "screen"
            failed = schedule(root, kit.SCREEN, done, cards, None, execute, update)
            if failed:
                update({}, failed, "PARTIAL")
                return 1
            selection = lock_selection()
        stage = "final"
        jobs = (*kit.SCREEN, *selection["finalists"])
        failed = schedule(root, jobs, done, cards, None, execute, update)
        if failed:
            update({}, failed, "PARTIAL")
            return 1
        finish(selection)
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
        choices=("start", "run", "check", "check-cpu", "status", "worker"),
        default="start",
    )
    parser.add_argument("--work", type=Path, default=Path.home() / "vv-field-next")
    parser.add_argument("--cache", type=Path, default=default_cache(Path.home()))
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
    if root.is_symlink() or (
        root.exists()
        and not (root / "kit.sha256.json").exists()
        and any(p.name != "run.lock" for p in root.iterdir())
    ):
        parser.error(
            "Use an empty private work directory or the original Field Next directory"
        )
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    with (root / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Field Next is already running")
        return supervise(app, root, args, lock.fileno())
