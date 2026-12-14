"""Build the reproducible source-only Pilot 17 zipapp. No network or data required."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.launch17 import COUNTS, DATASETS, METRICS, PRED, check_kit, plan
from tools.night09 import encode, sha

ROOT = Path(__file__).resolve().parents[1]


def build(output, root=ROOT):
    source = root / "src"
    names = {p.relative_to(source).as_posix(): p for p in (source / "volokitin_vision").rglob("*.py")
             if "carmap" not in p.parts}
    names.update({"__main__.py": root / "tools/launch17.py", "tools/night09.py": root / "tools/night09.py",
                  "LICENSE": root / "LICENSE"})
    for name in ("__init__", "data17", "vismetric17", "vision17"):
        names[f"benchmarks/{name}.py"] = root / f"benchmarks/{name}.py"
    if "volokitin_vision/__init__.py" not in names:
        raise ValueError("Missing volokitin_vision sources")
    payload = {"tools/__init__.py": b"", "plan.json": encode(plan())}
    for key, path in names.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular file {path}")
        payload[key] = path.read_bytes()
        if key.endswith(".py"):
            compile(payload[key], key, "exec")
    files = {path: hashlib.sha256(data).hexdigest() for path, data in payload.items()}
    payload["kit.json"] = encode(dict(format="vv-pilot17/1", files=files, datasets=DATASETS))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "kit.zip"
        with ZipFile(target, "x") as archive:
            for name in sorted(payload):
                entry = ZipInfo(name, (2026, 12, 14, 0, 0, 0))
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, payload[name], compress_type=ZIP_DEFLATED, compresslevel=9)
        check_kit(target)
        output.hardlink_to(target)
    return sha(output)


def _read_frame_scores(data, hashes, sizes):
    observed = {}
    for frame in map(json.loads, data.splitlines()):
        key = frame["name"]
        rows = frame["detections"]
        if (key in observed or key not in hashes or hashes[key] != frame["sha256"]
                or sizes[key] != (frame["width"], frame["height"]) or len(rows) > 500 or
                any(a[4] < b[4] for a, b in zip(rows, rows[1:]))):
            raise ValueError(f"Bad validation frame {key}")
        observed[key] = rows
    if observed.keys() != hashes.keys():
        raise ValueError("Incomplete validation set")
    return observed


def _same_scores(actual, expected):
    if isinstance(actual, dict):
        return (isinstance(expected, dict) and actual.keys() == expected.keys() and
                all(_same_scores(v, expected[k]) for k, v in actual.items()))
    if isinstance(actual, float):
        return math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10)
    return actual == expected


def verify(kit, results, root):
    """Recount the full return on local val data. Neither ZIP is executed."""
    from PIL import Image
    from benchmarks import data17, vismetric17, vision17

    identity = check_kit(kit)
    jobs = plan()
    members = {"plan.json", "status.json", "summary.csv"}
    for name in jobs:
        for key in ("fit/report.json", "fit/receipt.json", "eval/report.json", "eval/receipt.json", PRED):
            members.add(f"{name}/{key}")
    with ZipFile(results) as z:
        if (len(z.namelist()) != len(members)+1 or set(z.namelist()) != members | {"SHA256SUMS"} or
                any(m.file_size > (100_000_000 if m.filename.endswith(PRED) else 2_000_000)
                    for m in z.infolist())):
            raise ValueError("Expected complete Pilot 17 results ZIP")
        sums = {}
        for key in sorted(members):
            with z.open(key) as f:
                sums[key] = hashlib.file_digest(f, "sha256").hexdigest()
        if z.read("SHA256SUMS") != "".join(f"{h}  {n}\n" for n, h in sums.items()).encode():
            raise ValueError("Result checksum mismatch")
        state = json.loads(z.read("status.json"))
        if (state["status"] != "PASS" or state["done"].keys() != jobs.keys() or
                state["identity"] != identity or state["failed"] or state["active"] or
                json.loads(z.read("plan.json")) != jobs):
            raise ValueError("Wrong Pilot 17 run or incomplete plan")
        frames = data17.read_split(root, "val")
        if len(frames) != COUNTS["val"]:
            raise ValueError("Wrong validation split")
        fingerprint, hashes = vision17.identity(frames)
        sizes, ground_truth = {}, {}
        for frame in frames:
            with Image.open(frame.path) as image:
                sizes[frame.name] = image.size
            ground_truth[frame.name] = frame.rows
        assessed, batches, training = {}, {}, set()
        rows = [",".join(("job", *METRICS))]
        for name, spec in sorted(jobs.items()):
            train, test = (json.loads(z.read(f"{name}/{stage}/report.json")) for stage in ("fit", "eval"))
            for stage in ("fit", "eval"):
                receipt = json.loads(z.read(f"{name}/{stage}/receipt.json"))
                if receipt["report_sha256"] != sums[f"{name}/{stage}/report.json"]:
                    raise ValueError(f"Changed report {name}")
            training.add(train["train_sha256"])
            if (any(train[k] != v for k, v in spec.items()) or train["frames"] != COUNTS["train"]
                    or test["frames"] != COUNTS["val"] or test["evaluation_sha256"] != fingerprint
                    or test["predictions_sha256"] != sums[f"{name}/{PRED}"]
                    or train["device"] != "cuda" or test["device"] != "cuda"
                    or any(test[k] != train[k] for k in ("checkpoint_sha256", "mode", "seed"))
                    or batches.setdefault(spec["seed"], train["batches_sha256"]) != train["batches_sha256"]):
                raise ValueError(f"Changed model or inputs {name}")
            predictions = _read_frame_scores(z.read(f"{name}/{PRED}"), hashes, sizes)
            actual = vismetric17.score(ground_truth, predictions, image_sizes=sizes)
            if not _same_scores(actual, test["metrics"]) or test["metrics"]["ap"] != state["done"][name]:
                raise ValueError(f"Different per-class or summary score for {name}")
            assessed[name] = {k: actual[k] for k in METRICS}
            rows.append(",".join([name, *(str(test["metrics"][k]) for k in METRICS)]))
        if len(training) != 1:
            raise ValueError("Mixed training data")
        if z.read("summary.csv") != ("\n".join(rows)+"\n").encode():
            raise ValueError("Wrong summary table")
    return assessed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    for key in ("kit", "results", "root"):
        parser.add_argument("--"+key, type=Path)
    args = parser.parse_args()
    compare = args.kit, args.results, args.root
    if args.output and not any(compare):
        print(f"{build(args.output)}  {args.output.name}")
    elif not args.output and all(compare):
        print(json.dumps(verify(*compare), indent=2, allow_nan=False))
    else:
        parser.error("Use --output NEW.zip to build, or --kit KIT --results FULL --root EXTRACTED to verify")
