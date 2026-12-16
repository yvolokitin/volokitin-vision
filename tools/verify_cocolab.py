"""Verify station evidence and replay COCO AP without executing returned code or loading weights."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import re
import stat
import statistics
import sys
import tempfile
from datetime import datetime, timedelta
from itertools import pairwise
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile

from tools import cocolab_results as wire
from tools import pack_cocolab as kit
from tools.field_runtime import encode, sha

PROOF = "wide-rank/VV-COCO-wide-rank.bin"
FIELDS = ("complete.json", "speed.json", "fit/options.json", "fit/loss.jsonl")
RESULTS = {"receipt.json", "plan.json", "runs.json", PROOF} | {
    f"{job}/{key}" for job in kit.JOBS for key in FIELDS
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(raw):
    def unique(pairs):
        data = dict(pairs)
        require(len(data) == len(pairs), "Duplicate JSON key")
        return data

    def finite(value):
        number = float(value)
        require(math.isfinite(number), "Non-finite JSON value")
        return number

    return json.loads(
        raw, object_pairs_hook=unique, parse_float=finite, parse_constant=finite
    )


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def close(x, y):
    return number(x) and number(y) and math.isclose(x, y, rel_tol=0, abs_tol=1e-9)


def file_data(path):
    require(not path.is_symlink() and path.is_file(), f"Expected regular file {path}")
    with path.open("rb") as stream:
        data = stream.read(kit.LIMIT + 1)
    require(0 < len(data) <= kit.LIMIT, f"Bad transfer size for {path.name}")
    return data


def unpack(blob, expected):
    """Only read explicitly named regular files, never extract supplied paths."""
    with ZipFile(io.BytesIO(blob)) as z:
        entries = z.infolist()
        require(
            len(entries) == len(expected) and set(z.namelist()) == expected,
            "Missing, duplicate or unexpected ZIP member",
        )
        require(
            sum(e.file_size for e in entries) <= 2 * kit.LIMIT, "Oversized ZIP contents"
        )
        for e in entries:
            limit = (
                20 * 2**20
                if e.filename == "weights.bin"
                else (wire._MAX_BYTES if e.filename == PROOF else 2**21)
            )
            require(
                e.filename == e.orig_filename
                and 0 < e.file_size <= limit
                and stat.S_IFMT(e.external_attr >> 16) in (0, stat.S_IFREG)
                and not (e.flag_bits & 1)
                and e.compress_type in (ZIP_DEFLATED, ZIP_STORED),
                f"Invalid member {e.filename}",
            )
        return {key: z.read(key) for key in expected}


def results_data(blob, identity):
    require(re.fullmatch(r"[a-f0-9]{64}", identity), "Invalid kit SHA-256")
    files = unpack(blob, RESULTS)
    receipt = parse(files.pop("receipt.json"))
    require(
        receipt
        == {
            "kit_sha256": identity,
            "files": {k: kit.digest(v) for k, v in files.items()},
        },
        "Wrong kit identity or evidence hash",
    )
    require(
        encode(parse(files["plan.json"])) == encode(kit.plan()), "Different COCO plan"
    )
    return files


def timestamp(text):
    value = datetime.fromisoformat(text)
    require(value.utcoffset() == timedelta(0), "Expected a UTC timestamp")
    return value


def runs_history(runs, identity):
    history = []
    for run in runs:
        start = timestamp(run["start"])
        cards = run["cards"]
        require(
            run["kit_sha256"] == identity
            and PurePosixPath(run["data"]).is_absolute()
            and (not history or start >= history[-1][0])
            and 1 <= len(cards) <= 4,
            "Invalid run history",
        )
        devices = {}
        for index, card in cards.items():
            env, probe, uid = card["versions"], card["probe"], card["uuid"]
            require(
                index.isdecimal()
                and card["kit_sha256"] == identity
                and re.fullmatch(
                    r"GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}", uid
                )
                and uid not in devices
                and card["driver"]
                and set(env)
                == {
                    "cuda",
                    "torch",
                    "torchvision",
                    "pillow",
                    "python",
                    "numpy",
                    "pycocotools",
                }
                and all(isinstance(v, str) and v for v in env.values())
                and env["pycocotools"] == "2.0.11"
                and env["python"].startswith("3.12.")
                and re.fullmatch(r"\d+\.\d+", env["cuda"])
                and "+cpu" not in env["torch"]
                and len(probe["loss"]) == 2
                and all(number(v) and v >= 0 for v in probe["loss"])
                and 0 < probe["detections"] <= 500
                and 0 < probe["portable_bytes"] <= kit.LIMIT,
                "Invalid CUDA preflight",
            )
            devices[uid] = env
        history.append((start, devices, run["data"]))
    require(history, "Missing run history")
    return history


def check_workers(rows, history):
    intervals = {}
    for job, row in rows.items():
        start, end = timestamp(row["attempt_start"]), timestamp(row["finish"])
        require(history[0][0] <= start <= end, "Invalid attempt interval")
        current = max(i for i, run in enumerate(history) if run[0] <= start)
        _, devices, data = history[current]
        require(
            devices.get(row["uuid"]) == row["versions"]
            and (current + 1 == len(history) or end <= history[current + 1][0]),
            f"{job} does not match the recorded preflight",
        )
        intervals.setdefault(row["uuid"], []).append((start, end))
        post, resumed, peak = (
            row["post_fit"],
            row["resumed"],
            row["peak_allocated_bytes"],
        )
        require(
            type(post) is bool
            and type(resumed) is bool
            and not (post and resumed)
            and (
                peak is None if post else type(peak) is int and 0 < peak <= 24 * 2**30
            ),
            f"Invalid attempt metadata for {job}",
        )
        # A retry may have inherited updates from an earlier process.
        since = history[0][0] if post or resumed else start
        yield job, data, (end - since).total_seconds() + 1
    for spans in intervals.values():
        require(
            all(a[1] <= b[0] for a, b in pairwise(sorted(spans))),
            "Overlapping jobs on a GPU",
        )


def options(raw, row, data, labels):
    job = row["job"]
    o = parse(raw)
    folder = PurePosixPath(o["output"])
    require(
        folder.is_absolute() and folder.parts[-3:] == ("jobs", job, "fit"),
        "Incorrect job path",
    )
    expected = dict(kit.TRAIN)
    del expected["workers"]
    ids = sorted(labels.cats)
    expected.update(
        **kit.plan()["jobs"][job],
        root=data,
        coco=str(PurePosixPath(data) / "train2017"),
        output=str(folder),
        checkpoint=str(folder.parent / "parent.pt"),
        device="cuda",
        smoke=False,
        subset=None,
        cache=None,
        native=None,
        trial_id=row["trial_id"],
        sha256=o["sha256"],
        training={"coco80": [118253, 849779]},
        manifest=kit.MANIFEST,
        domains=["coco80"] * 10,
        category_ids=ids,
        names=[labels.cats[i]["name"] for i in ids],
    )
    require(
        kit.digest(raw) == row["options_sha256"]
        and encode(o) == encode(expected)
        and all(
            re.fullmatch(r"[a-f0-9]{64}", h)
            for h in (o["sha256"], row["source_sha256"])
        ),
        f"Different training settings for {job}",
    )
    return o["sha256"]


def training_log(raw, duration):
    """Validate cosine schedule, committed steps and optional first updates after retries."""
    n, save, lr = kit.STEPS, kit.TRAIN["save"], kit.TRAIN["lr"]
    steps = {1, n} | set(range(25, n + 1, 25)) | set(range(save, n + 1, save))
    require(raw.endswith(b"\n"), "Unfinished training log")
    last, elapsed = 0, 0.0
    for line in raw.splitlines():
        row = parse(line)
        s = row["step"]
        require(
            type(s) is int and last < s <= n and (s in steps or (s - 1) % save == 0),
            "Unexpected optimizer step",
        )
        expected = (
            lr
            * min(1.0, 0.1 + s / min(200, n * 0.1))
            * (0.56 + 0.44 * math.cos(math.pi * (s - 1) / n))
        )
        require(
            number(row["lr"])
            and math.isclose(row["lr"], expected, rel_tol=1e-12)
            and number(row["loss"])
            and row["loss"] >= 0
            and number(row["seconds"])
            and elapsed < row["seconds"] <= duration,
            f"Invalid learning rate, loss or timing at step {s}",
        )
        steps.discard(s)
        last, elapsed = s, row["seconds"]
    require(not steps, "Incomplete training history")
    return elapsed


def timing(raw, row, labels):
    data = parse(raw)
    require(
        kit.digest(raw) == row["speed_sha256"]
        and data["summary"] == row["speed"]
        and (data["warmup"], data["repeats"], data["score"]) == (4, 2, 0.25)
        and len(data["rows"]) == 256,
        "Different timing protocol",
    )
    panel = [labels.imgs[k] for k in sorted(labels.imgs)[:128]]
    times = []
    for i, sample in enumerate(data["rows"]):
        image = panel[i % 128]
        require(
            sample["repeat"] == i // 128
            and sample["file"] == image["file_name"]
            and sample["width"] == image["width"]
            and sample["height"] == image["height"]
            and type(sample["count"]) is int
            and 0 <= sample["count"] <= 500
            and number(sample["seconds"])
            and sample["seconds"] > 0,
            "Invalid COCO timing sample",
        )
        times.append(sample["seconds"])
    mean = statistics.fmean(times)
    expected = {
        "frames": 256,
        "fps": 1 / mean,
        "mean_ms": mean * 1000,
        "p50_ms": statistics.median(times) * 1000,
        "p95_ms": sorted(times)[243] * 1000,
    }
    require(
        row["speed"].keys() == expected.keys()
        and all(close(row["speed"][k], v) for k, v in expected.items()),
        "Inconsistent frame rate or latency",
    )
    return expected


def check_classes(evaluation, labels):
    rows = evaluation["by_category"]
    require(len(rows) == len(labels.cats) == 80, "Incomplete category report")
    for cid, item in zip(sorted(labels.cats), rows, strict=True):
        require(
            item["category_id"] == cid
            and item["name"] == labels.cats[cid]["name"]
            and number(item["ap"])
            and 0 <= item["ap"] <= 100,
            "Invalid class AP",
        )
    m = evaluation["metrics"]
    require(
        all(number(x) for x in m.values())
        and m["AR1"] <= m["AR10"] <= m["AR100"]
        and close(statistics.fmean(r["ap"] for r in rows), m["AP"]),
        "COCO metrics do not match class means or recall limits",
    )


def validate(files, identity, labels):
    rows = {job: parse(files[f"{job}/complete.json"]) for job in kit.JOBS}
    for job, row in rows.items():
        kit.validate(row, job, identity)
        check_classes(row["evaluation"], labels)
    history = runs_history(parse(files["runs.json"]), identity)
    checks = {}
    for job, data, duration in check_workers(rows, history):
        row = rows[job]
        parent = options(files[f"{job}/fit/options.json"], row, data, labels)
        checks[job] = {
            "parent_sha256": parent,
            "parameters": row["parameters"],
            "uuid": row["uuid"],
            "training_seconds": training_log(files[f"{job}/fit/loss.jsonl"], duration),
            "speed": timing(files[f"{job}/speed.json"], row, labels),
            "reported": row["evaluation"]["metrics"],
        }
    return rows, checks


def model_files(app, identity):
    """Compare every executable byte to the independently pinned original application."""
    data = file_data(app)
    require(kit.digest(data) == identity, "Incorrect original COCO Lab kit")
    with ZipFile(io.BytesIO(data)) as archive:
        require(
            sum(x.file_size for x in archive.infolist()) <= 2 * kit.LIMIT,
            "Unexpected size of original application",
        )
        code = {
            k: archive.read(k)
            for k in archive.namelist()
            if k.startswith("volokitin_vision/") or k == "LICENSE"
        }
        code["field_transport.py"] = archive.read("tools/pack_field32.py")
        wheel = archive.read("source-wheel.sha256").decode("ascii")
        require(
            "volokitin_vision/__init__.py" in code
            and "LICENSE" in code
            and re.fullmatch(r"[a-f0-9]{64}", wheel)
            and archive.read("plan.json") == encode(kit.plan()),
            "Invalid COCO Lab application",
        )
    code["__main__.py"] = (
        b"from field_transport import launch\nraise SystemExit(launch())\n"
    )
    return code, wheel


def check_model(blob, row, original):
    require(original is not None, "A portable ZIP requires the original --kit")
    code, wheel = original
    contents = unpack(blob, code.keys() | {"weights.bin", "manifest.json"})
    require(
        all(contents[k] == v for k, v in code.items()),
        "Model code differs from original kit",
    )
    manifest = parse(contents["manifest.json"])
    arch = "wide" if kit.JOBS[row["job"]][0] else "multi"
    require(
        manifest
        == {
            "format": "vv-field-transport/1",
            "source_sha256": row["source_sha256"],
            "payload_sha256": kit.digest(contents["weights.bin"]),
            "architecture": f"vv-field-{arch}/1",
            "wheel_sha256": wheel,
            "recipe_sha256": kit.digest(encode(kit.RECIPES)),
            "step": row["checkpoint_step"],
        },
        "Invalid portable model manifest",
    )


def load_labels(root):
    from pycocotools.coco import COCO

    path = root / "annotations/instances_val2017.json"
    require(sha(path) == kit.LABELS, "Expected original COCO val2017 labels")
    return COCO(str(path))


def score(labels, detections, classes):
    from benchmarks.field32_coco import score as coco_score

    return coco_score(labels, detections, category=None, breakdown=classes)


def replay(folder, blob, row, labels):
    folder.mkdir()
    packed, restored = folder / "detections.bin", folder / "predictions.jsonl"
    packed.write_bytes(blob)
    require(
        wire.restore_predictions(packed, restored) == row["transport"],
        "Different predictions metadata",
    )
    with restored.open("rb") as source:
        detections = wire._checked_rows(source, labels)
    classes = []
    metrics = score(labels, detections, classes)
    actual = {"metrics": metrics, "by_category": classes}
    check_classes(actual, labels)
    expected = row["evaluation"]
    require(
        all(close(v, metrics[k]) for k, v in expected["metrics"].items())
        and all(
            close(a["ap"], b["ap"])
            for a, b in zip(classes, expected["by_category"], strict=True)
        ),
        f"COCO replay differs for {row['job']}",
    )
    (folder / "report.json").write_bytes(encode(actual))
    return metrics


def verify(results, identity, root, output, artifacts=(), *, app=None):
    require(
        not output.exists() and not output.is_symlink(),
        "Output must be a new directory",
    )
    blob = file_data(results)
    files = results_data(blob, identity)
    original = model_files(app, identity) if app else None
    labels = load_labels(root)
    rows, checks = validate(files, identity, labels)
    allowed = {
        f"VV-COCO-{job}.{suffix}": job for job in rows for suffix in ("zip", "bin")
    }
    streams = {"wide-rank": files[PROOF]}
    models, supplied = [], set()
    for path in artifacts:
        name = path.name
        require(
            name in allowed and name not in supplied,
            f"Unknown or duplicate artifact {name}",
        )
        supplied.add(name)
        job = allowed[name]
        raw = file_data(path)
        require(kit.digest(raw) == rows[job]["files"][name], f"Wrong {name} SHA-256")
        if path.suffix == ".zip":
            check_model(raw, rows[job], original)
            models.append(job)
        elif job == "wide-rank":
            require(raw == streams[job], "External proof differs from mandatory proof")
        else:
            streams[job] = raw
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "verified"
        stage.mkdir()
        for job, raw in streams.items():
            checks[job]["recomputed"] = replay(stage / job, raw, rows[job], labels)
        report = {
            "kit_sha256": identity,
            "results_sha256": kit.digest(blob),
            "labels_sha256": kit.LABELS,
            "replayed": sorted(streams),
            "reported_only": sorted(rows.keys() - streams.keys()),
            "model_archives_checked": sorted(models),
            "jobs": checks,
            "scope": "Replayed predictions only where provided. GPU identity, training and timing are self-reported. No returned code or weights executed.",
        }
        (stage / "report.json").write_bytes(encode(report))
        output.mkdir()
        stage.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("results", "root", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--kit-sha256", required=True)
    parser.add_argument(
        "--kit",
        type=Path,
        help="Original COCO Lab ZIP, required for portable model verification",
    )
    parser.add_argument("--artifact", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = verify(
                args.results,
                args.kit_sha256,
                args.root,
                args.output,
                args.artifact,
                app=args.kit,
            )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
