"""Bundle one local Rank 32 detector with the source CLI as an offline zipapp."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MAIN = '''"""Native CPU inference using the embedded Rank 32 detector."""
import hashlib
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import torch

from benchmarks.rank32_adapter import create
from volokitin_vision import register_adapter
from volokitin_vision.cli import main

if len(sys.argv) < 2 or sys.argv[1] not in ("predict", "classes", "evaluate"):
    print("Use: python -I VV-Rank32.pyz predict PHOTO.jpg --json boxes.json --overlay marked.jpg")
    raise SystemExit(0 if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help") else 2)
torch.set_num_threads(3)
register_adapter("rank32", create)
with ZipFile(sys.argv[0]) as z:
    raw = z.read("detector.vvpt")
if hashlib.sha256(raw).hexdigest() != "_MODEL_":
    raise ValueError("Unexpected embedded Rank 32 checkpoint")
with tempfile.TemporaryDirectory() as folder:
    model = Path(folder)/"detector.vvpt"
    model.write_bytes(raw)
    sys.argv.extend(["--device", "cpu", "--adapter", "rank32", "--checkpoint", str(model)])
    main()
'''


def build(checkpoint, output):
    from .rank32_adapter import unpack

    unpack(checkpoint)
    data = checkpoint.read_bytes()
    source = {
        "__main__.py": MAIN.replace("_MODEL_", sha256(data).hexdigest()).encode(),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
        "detector.vvpt": data,
    }
    for path in (ROOT / "src/volokitin_vision").rglob("*.py"):
        if "carmap" not in path.parts:
            source[path.relative_to(ROOT / "src").as_posix()] = path.read_bytes()
    for module in (
        "__init__",
        "data17",
        "lab31",
        "rank32",
        "rank32_cache",
        "rank32_patches",
        "rank32_adapter",
    ):
        name = f"benchmarks/{module}.py"
        source[name] = (ROOT / name).read_bytes()
    with ZipFile(output, "x") as out:
        for name, value in sorted(source.items()):
            out.writestr(ZipInfo(name), value, compress_type=ZIP_DEFLATED)
    return sha256(output.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(build(args.checkpoint, args.output), args.output.name)
