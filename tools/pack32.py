"""Reproducible, code-only CPU-checkable VV Pyramid search zipapp."""

import argparse
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools import bundle32 as bundle

ROOT = Path(__file__).resolve().parents[1]
MODULES = [
    "__init__",
    "baselines18",
    "collect",
    "data17",
    "detail09",
    "detail09_net",
    "pilot05",
    "protocol",
    "routing",
    "selection",
    "transfer09",
    "vision17",
    "vismetric17",
    "evidence31",
    "search32_net",
    "search32_data",
    "search32",
    "search32_adapter",
]


def build(output):
    files = {
        "LICENSE": ROOT / "LICENSE",
        "benchmarks/station32.md": ROOT / "benchmarks/station32.md",
    }
    for m in (
        "night09",
        "launch17",
        "launch29",
        "launch31",
        "bundle31",
        "launch32",
        "bundle32",
        "verify32",
    ):
        files[f"tools/{m}.py"] = ROOT / f"tools/{m}.py"
    for m in MODULES:
        files[f"benchmarks/{m}.py"] = ROOT / f"benchmarks/{m}.py"
    for path in (ROOT / "src/volokitin_vision").rglob("*.py"):
        if "carmap" not in path.parts:
            files[path.relative_to(ROOT / "src").as_posix()] = path
    payload = {
        "tools/__init__.py": b"",
        "__main__.py": bundle.ENTRY,
        "plan.json": bundle.encode(bundle.plan()),
    }
    for key, path in files.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Bad application member {path}")
        payload[key] = path.read_bytes()
        if key.endswith(".py"):
            compile(payload[key], key, "exec")
    inventory = {key: bundle.digest(value) for key, value in payload.items()}
    payload["kit.json"] = bundle.encode({"format": "vv-pilot32/1", "files": inventory})
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / bundle.APP
        with ZipFile(path, "x") as archive:
            for name in sorted(payload):
                entry = ZipInfo(name, (2026, 12, 14, 0, 0, 0))
                entry.external_attr = 0o100644 << 16
                archive.writestr(
                    entry, payload[name], compress_type=ZIP_DEFLATED, compresslevel=9
                )
        digest = bundle.check_app(path)
        output.hardlink_to(path)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"{build(args.output)}  {args.output.name}")
