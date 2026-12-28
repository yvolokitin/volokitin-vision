"""Local CPU checks for a source checkout. No downloads or remote actions."""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import random
import shutil
import statistics
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from tools.fetch_field import CURRENT_WEIGHTS

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "assets" / "volokitin-vision-1280x640.jpg"
OUTPUT = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "VV-PTL"
HISTORY = 100


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def axis_coverage(spans, extent, margin):
    """Count all legal integer starts, independently for each box side 20..30."""
    total = 0
    for side in range(20, 31):
        next_start = 0
        for left, right in spans:
            first = left + (margin if left else 0)
            last = right - side - (margin if right != extent else 0)
            if first > next_start:
                break
            next_start = max(next_start, last + 1)
        if next_start != extent - side + 1:
            raise ValueError(f"Uncovered {side}px interval at {next_start} of {extent}")
        total += next_start
    return total


def coverage(width, height, size, overlap):
    """Factor the full Cartesian grid into two exact, independent interval checks."""
    from volokitin_vision.tiling import grid

    windows = grid(width, height, size, overlap)
    xs = sorted({(x, r) for x, _, r, _ in windows})
    ys = sorted({(y, b) for _, y, _, b in windows})
    if not windows or windows != [(x, y, r, b) for y, b in ys for x, r in xs]:
        raise ValueError("Missing, repeated or out-of-order detail view")
    for spans, extent in ((xs, width), (ys, height)):
        if any(
            not (0 <= a < b <= extent and b - a == min(size, extent)) for a, b in spans
        ):
            raise ValueError("Invalid crop bounds")
        if any(prev[1] - cur[0] < overlap for prev, cur in itertools.pairwise(spans)):
            raise ValueError("Unexpected gap at seam")
    # Field v0.4.0 excludes a 4px internal edge and sides longer than overlap - 8.
    if overlap - 8 < 30:
        raise ValueError("Insufficient overlap for this audit")
    count = axis_coverage(xs, width, 4) * axis_coverage(ys, height, 4)
    return {
        "width": width,
        "height": height,
        "tile": size,
        "overlap": overlap,
        "views": 1 + len(windows),
        "integer_boxes": count,
    }


def geometry(cycle):
    rng = random.Random(cycle)
    odd = (2 * rng.randint(321, 4095) + 1, 2 * rng.randint(321, 2303) + 1)
    return [
        coverage(w, h, tile, overlap)
        for w, h in ((3840, 2160), (7680, 4320), odd)
        for tile, overlap in ((640, 256), (448, 192))
    ]


def plan(args):
    import volokitin_vision as vv

    src = ROOT / "src" / "volokitin_vision"
    if Path(vv.__file__).resolve().parent != src:
        raise ValueError("Install this checkout in editable mode with pip install -e .")
    files = [
        Path(__file__).resolve(),
        ROOT / "tools/fetch_field.py",
        ROOT / "tools/ptl_compare.py",
        *sorted(src.rglob("*.py")),
    ]
    fingerprint = hashlib.sha256()
    for path in files:
        fingerprint.update(
            path.relative_to(ROOT).as_posix().encode() + b"\0" + sha(path).encode()
        )
    packages = {}
    for package in ("volokitin-vision", "Pillow", "numpy", "torch", "torchvision"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    data = {
        "format": 1,
        "source": fingerprint.hexdigest(),
        "packages": packages,
        "python": platform.python_version(),
        "system": platform.platform(),
        "cpu": platform.processor(),
        "mode": "geometry",
    }
    if args.checkpoint:
        if sha(args.checkpoint) != CURRENT_WEIGHTS:
            raise ValueError("Expected the published VV Field 0.4.0 checkpoint")
        data.update(
            weights=CURRENT_WEIGHTS,
            threads=args.threads,
            mode=args.mode,
            score=0.25,
        )
        if args.mode == "compare":
            from tools.ptl_compare import CONDITIONS, METHODS, inputs

            hashes = [sha(p) for p in inputs(args.image or SAMPLE)]
            if len(hashes) != len(set(hashes)):
                raise ValueError("Duplicate photo content in comparison")
            data.update(
                images=hashes,
                methods=METHODS,
                batch_size=1,
                conditions=list(CONDITIONS),
                match_iou=0.5,
            )
        else:
            data.update(image=sha(args.image or SAMPLE), repeats=3)
    return data


def prepare_model(args, current):
    import torch

    from volokitin_vision import load_model

    torch.set_num_threads(args.threads)
    model = load_model("field", device="cpu", checkpoint=args.checkpoint)
    if model.adapter.weights_sha256 != current["weights"]:
        raise ValueError("Loaded checkpoint differs from the verified plan")
    if args.mode == "compare":
        from tools.ptl_compare import load_photo

        photo = load_photo(args.image or SAMPLE, current["images"], 0)
        model.predict(photo, mode="whole", score=0.25, batch_size=1)
    else:
        model.predict(args.image or SAMPLE, mode=args.mode, score=0.25)
    return model


def measure(model, args, expected):
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        result = model.predict(args.image or SAMPLE, mode=args.mode, score=0.25)
        samples.append(round((time.perf_counter() - start) * 1000, 3))
        rows = result.coco_results(1)
        digest = hashlib.sha256(
            json.dumps(rows, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        if expected is not None and digest != expected:
            raise ValueError(f"Detection drift: {expected} -> {digest}")
        expected = digest
    return {
        "detections": len(rows),
        "sha256": expected,
        "latency_ms": samples,
        "median_ms": statistics.median(samples),
    }


@contextmanager
def lock(folder):
    # The OS releases this lock even when the owner dies.
    with (folder / "ptl.lock").open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise BlockingIOError("Worker lock unavailable") from exc
        yield


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def save(path, state, phase):
    state.update(phase=phase, at=now())
    data = json.dumps(state, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as f:
        f.write(data + "\n")
    try:
        # On Windows a simultaneous status read can briefly prevent replacement.
        for retry in range(6):
            try:
                os.replace(f.name, path)
                break
            except PermissionError:
                if os.name != "nt" or retry == 5:
                    raise
                time.sleep(0.05)
    finally:
        Path(f.name).unlink(missing_ok=True)


def read(path):
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict) or state.get("tool") != "VV-PTL":
        raise ValueError("Unrecognized report, choose an unused output folder")
    return state


def run(args, folder):
    report = folder / "ptl.json"
    stop = folder / "ptl.stop"
    start = time.monotonic()
    budget = args.hours * 3600 if args.hours else math.inf
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder):
        if args.resume_only:
            if not report.exists() or stop.exists():
                return
            previous = read(report)
            if previous["phase"] not in (
                "STARTING",
                "WAITING",
                "RUNNING",
            ) or not previous.get("forever"):
                return
        current = plan(args)
        if report.exists():
            state = read(report)
            if state["plan"] != current or state["phase"] == "FAILED":
                raise ValueError(
                    "Failed or changed experiment. Preserve it and choose a new --output"
                )
        else:
            if any(p.name != "ptl.lock" for p in folder.iterdir()):
                raise ValueError("Use an empty output folder")
            state = {
                "tool": "VV-PTL",
                "plan": current,
                "completed": 0,
                "history": [],
                "created": now(),
            }
        if stop.is_symlink() or (stop.exists() and stop.stat().st_size != 0):
            raise ValueError("Unexpected content at ptl.stop")
        # Only a previously acknowledged stop may be cleared. A request
        # arriving while we validate an interrupted experiment must survive.
        if state.get("phase") == "STOPPED":
            stop.unlink(missing_ok=True)
        state.update(
            started=now(),
            hours=args.hours,
            forever=args.forever,
            interval_s=args.interval,
        )
        save(report, state, "STARTING")
        try:
            if stop.exists():
                save(report, state, "STOPPED")
                return
            model = prepare_model(args, current) if args.checkpoint else None
            while not stop.exists() and time.monotonic() - start < budget:
                if shutil.disk_usage(folder).free < 128 * 1024**2:
                    raise RuntimeError("Less than 128 MiB free")
                cycle = state["completed"] + 1
                save(report, state, "RUNNING")
                row = {"cycle": cycle, "geometry": geometry(cycle)}
                if model is not None and args.mode == "compare":
                    from tools.ptl_compare import compare

                    row["comparison"] = compare(
                        model, args.image or SAMPLE, cycle, state
                    )
                elif model is not None:
                    if sha(args.image or SAMPLE) != current["image"]:
                        raise ValueError("Image changed")
                    row["field"] = measure(model, args, state.get("baseline"))
                    state["baseline"] = row["field"]["sha256"]
                row["at"] = now()
                state["completed"] = cycle
                state["history"] = (state["history"] + [row])[-HISTORY:]
                save(report, state, "WAITING")
                print(json.dumps(row), flush=True)
                if not args.hours and not args.forever:
                    break
                wake = min(start + budget, time.monotonic() + args.interval)
                while not stop.exists() and (remaining := wake - time.monotonic()) > 0:
                    time.sleep(min(1, remaining))
            save(report, state, "STOPPED" if stop.exists() else "FINISHED")
        except KeyboardInterrupt:
            save(report, state, "STOPPED")
            raise
        except Exception as exc:
            state["error"] = str(exc)
            save(report, state, "FAILED")
            raise


def inspect(folder, stop):
    report = folder / "ptl.json"
    if not report.is_file():
        raise ValueError("No PTL report in this folder")
    state = read(report)
    try:
        with lock(folder):
            active = False
    except BlockingIOError:
        active = True
    if stop:
        if not active or state["phase"] not in ("STARTING", "RUNNING", "WAITING"):
            raise ValueError("No active worker in a stoppable phase")
        marker = folder / "ptl.stop"
        if marker.is_symlink():
            raise ValueError("Unexpected link at ptl.stop")
        marker.touch()
        print("Stop requested after the current cycle")
    else:
        info = {k: v for k, v in state.items() if k not in ("history", "pairs")}
        if state["plan"].get("mode") == "compare":
            info["pairs_completed"] = len(state.get("pairs", {}))
            info["pairs_planned"] = len(state["plan"]["images"]) * len(
                state["plan"]["conditions"]
            )
        if not active and state["phase"] in ("RUNNING", "WAITING", "STARTING"):
            info["phase"] = "INTERRUPTED"
        print(
            json.dumps(
                dict(info, active=active, last=(state["history"] or [None])[-1]),
                indent=2,
            )
        )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name, description in (
        ("run", "Run once, for a budget, or continuously"),
        ("status", "Read the local report"),
        ("stop", "Request a clean stop"),
    ):
        sub = commands.add_parser(name, help=description)
        sub.add_argument(
            "--output",
            type=Path,
            default=OUTPUT,
            help="Local report folder (default %(default)s)",
        )
        if name != "run":
            continue
        duration = sub.add_mutually_exclusive_group()
        duration.add_argument(
            "--hours", type=float, help="Time budget for starting cycles, in hours"
        )
        duration.add_argument(
            "--forever",
            action="store_true",
            help="Repeat until stopped or an error occurs",
        )
        sub.add_argument(
            "--resume-only",
            action="store_true",
            help="With --forever, restart only a previously interrupted continuous run",
        )
        sub.add_argument(
            "--interval",
            type=float,
            default=300,
            help="Seconds between cycles (default 300)",
        )
        sub.add_argument(
            "--checkpoint",
            type=Path,
            help="Also test the official 0.4.0 weights on CPU",
        )
        sub.add_argument(
            "--image",
            type=Path,
            help="Local photo or, in compare mode, directory of 1–32 JPEG/PNG files (default banner)",
        )
        sub.add_argument(
            "--mode",
            choices=("whole", "tiled", "compare"),
            default="whole",
            help="Compare pairs whole, 640 and 448 tiles on clean and degraded photos",
        )
        sub.add_argument(
            "--threads", type=int, default=2, help="Torch CPU threads (default 2)"
        )
    args = cli.parse_args(argv)
    if args.action == "run":
        if args.hours is not None and (
            not math.isfinite(args.hours * 3600) or args.hours <= 0
        ):
            cli.error("--hours must be finite and positive")
        if not math.isfinite(args.interval) or args.interval < 1 or args.threads < 1:
            cli.error("--interval and --threads must be at least one")
        if args.resume_only and not args.forever:
            cli.error("--resume-only requires --forever")
        if not args.checkpoint and (args.image or args.mode != "whole"):
            cli.error("--image, tiled and compare modes require --checkpoint")
    try:
        folder = args.output.resolve()
        if folder.is_relative_to(ROOT):
            raise ValueError("Keep PTL reports outside the checkout")
        if args.action == "run":
            run(args, folder)
        else:
            inspect(folder, args.action == "stop")
    except (OSError, RuntimeError, ImportError, ValueError, KeyError) as exc:
        cli.exit(1, f"PTL: {exc}\n")


if __name__ == "__main__":
    main()
