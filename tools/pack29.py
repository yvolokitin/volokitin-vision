"""Build the offline Pilot 29 application with the frozen VV Vote head."""
import argparse
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from tools.launch29 import HEAD, HEAD_SHA, check_kit
from tools.night09 import encode, sha

ROOT = Path(__file__).resolve().parents[1]
# Import closure of limits28, including the adaptive route loaded on first use.
MODULES = """__init__ baselines18 budget27 collect data17 detail09 detail09_net
full14 fusion21 geometry10 limits28 pilot05 protocol rank10 routing scale11
selection train14 transfer09 transfer25 vision17 vismetric17 vote_adapter votes22""".split()


def build(checkpoint, output):
    if sha(checkpoint) != HEAD_SHA:
        raise ValueError("Expected the frozen VV-Vote-22 cross-42 checkpoint")
    files = {"LICENSE": ROOT/"LICENSE", HEAD: checkpoint}
    for key in ("night09", "launch29"):
        files[f"tools/{key}.py"] = ROOT/f"tools/{key}.py"
    for key in MODULES:
        files[f"benchmarks/{key}.py"] = ROOT/f"benchmarks/{key}.py"
    for path in (ROOT/"src/volokitin_vision").rglob("*.py"):
        if "carmap" not in path.parts:
            files[path.relative_to(ROOT/"src").as_posix()] = path
    payload = {"tools/__init__.py": b"", "__main__.py": b"from tools.launch29 import main\nmain()\n"}
    for name, path in files.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular file {path}")
        payload[name] = path.read_bytes()
        if name.endswith(".py"):
            compile(payload[name], name, "exec")
    inventory = {key: hashlib.sha256(blob).hexdigest() for key, blob in payload.items()}
    payload["kit.json"] = encode(dict(format="vv-pilot29/1", files=inventory))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)/"kit.zip"
        with ZipFile(path, "x") as archive:
            for name in sorted(payload):
                entry = ZipInfo(name, (2026, 12, 14, 0, 0, 0))
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, payload[name], compress_type=ZIP_DEFLATED, compresslevel=9)
        digest = check_kit(path)
        output.hardlink_to(path)
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(f"{build(args.checkpoint, args.output)}  {args.output.name}")
