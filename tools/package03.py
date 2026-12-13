"""Build the portable inference kit from a frozen Pilot 02 snapshot and Pilot 03 results."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import os
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
KIT = "VV-Pilot03-RTX"
# Freeze the original test suite. New repository tests can require packages
# (e.g. volokitin_vision and benchmarks) absent from this standalone kit.
PILOT_TESTS = (
    "data03", "dynamic", "holdout", "metrics03", "oracle03", "pilot",
    "pipeline", "report", "report03", "resume", "seams", "selector",
    "split03", "study03", "windows03",
)


def members(inputs, results):
    for pattern in ("vv/*.py", "vv/*.html", "vv/songdo40.json",
                    "tools/*.py", "experiments/*.md", "experiments/*.csv", "experiments/pilot03.json",
                    "README.md", "DATASETS.md", "requirements*.txt"):
        for path in sorted(ROOT.glob(pattern)):
            if path.name == "pilot05_queue.py":
                continue  # The CUDA queue needs benchmarks/ and the installed VV-HiRes library.
            yield str(path.relative_to(ROOT)), path
    for test in PILOT_TESTS:
        name = f"tests/test_{test}.py"
        yield name, ROOT / name
    yield "START.md", ROOT / "experiments/rtx03.md"
    for name in ("manifest.json", "index1000.json", "split/split.json", "split/orb.csv", "split/sift.csv"):
        yield "inputs/"+name, inputs / name
    for label in ("frozen25", "validation80"):
        for member in ("summary.csv", "timings.csv", "points.json"):
            yield f"reference/{label}/{member}", results / label / member
    # The snapshot has an explicit, pre-Pilot-03 list of content hashes.
    snapshot = inputs / "baseline02"
    yield "inputs/baseline02/SHA256SUMS", snapshot / "SHA256SUMS"
    for line in (snapshot / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split("  ", 1)
        path = snapshot / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Modified baseline file {name}")
        yield "inputs/baseline02/"+name, path
    for name in ("environment.json","thresholds.json","summary.csv","precision_recall.csv","replay02.json",
                 "operating_points.csv","reasons.csv","groups.csv","timings.csv","validation_gates.csv","oracle/summary.json"):
        yield "reference/"+name, results / name


def package(inputs, results, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    sums = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / dest.name
        with ZipFile(path, "x", ZIP_DEFLATED, compresslevel=6) as z:
            for name, file in members(inputs, results):
                if (name in sums or Path(name).is_absolute() or ".." in Path(name).parts or
                        file.is_symlink() or file.suffix.lower() in {".jpg",".jpeg",".png",".pth",".zip",".part"}
                        or (file.suffix == ".pt" and file.name != "selector.pt")):
                    raise ValueError(f"Unexpected member {name}")
                payload = file.read_bytes()
                if name == "START.md":
                    # The instructions are reused at the root of the portable kit.
                    payload = payload.replace(b"](songdo-03.md)", b"](experiments/songdo-03.md)")
                    payload = payload.replace(b"](../DATASETS.md)", b"](DATASETS.md)")
                sums[name] = hashlib.sha256(payload).hexdigest()
                z.writestr(KIT+"/"+name, payload)
            z.writestr(KIT+"/SHA256SUMS", "".join(f"{sha}  {name}\n" for name,sha in sums.items()))
        with ZipFile(path) as z:
            if z.testzip() is not None or len(z.infolist()) != len(sums)+1:
                raise ValueError("Corrupt archive")
        os.link(path, dest)
    print(hashlib.sha256(dest.read_bytes()).hexdigest(), dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    package(args.inputs, args.results, args.out)
