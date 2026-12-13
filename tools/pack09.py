"""Build the private Pilot 09 zipapp from reviewed local inputs. Never send or upload it."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from tools.night09 import WEIGHTS, encode, plan, sha
from volokitin_vision.datasets.coco import _load_split, load_dataset

ROOT = Path(__file__).resolve().parents[1]
SOLVER = "642c5f71c74a52e6437f3c7b5232b45c2ed79d56d5c23110f938aaa64959030f"


def inventory(data):
    files, frames = {}, {}
    for name in ("uav", "native8", "sea"):
        if name == "native8":
            categories, valid = _load_split((data / name / "valid").resolve(strict=True))
            splits = {"valid": valid}
        else:
            ds = load_dataset(data / name, require_groups=True)
            categories = ds.categories
            splits = {"train": ds.train, "valid": ds.valid}
        if [(c.category_id, c.name) for c in categories] != [(1, "person")]:
            raise ValueError(f"Unexpected classes in {name}")
        for split, rows in splits.items():
            key = f"{name}/{split}"
            files[f"data/{key}/_annotations.coco.json"] = data / key / "_annotations.coco.json"
            frames[key] = {str(f.image_id): f.pixel_sha256 for f in rows}
            for f in rows:
                files["data/" + f.path.relative_to(data).as_posix()] = f.path
    for name in ("SOURCES-RU.md", "provenance.json", "provenance-sea.json"):
        files["data/" + name] = data / name
    if {k: len(v) for k, v in frames.items()} != {
            "uav/train": 5, "uav/valid": 32, "native8/valid": 4, "sea/train": 58, "sea/valid": 45}:
        raise ValueError("Unexpected cohort size")
    if len({h for subset in frames.values() for h in subset.values()}) != 144:
        raise ValueError("Repeated source image")
    return files, frames


def build(data, weights, solver, notes, output):
    if sha(weights) != WEIGHTS or sha(solver) != SOLVER:
        raise ValueError("Unexpected COCO checkpoint or solver wheel")
    files, frames = inventory(data.resolve(strict=True))
    files.update({"worker.py": ROOT / "tools/night09_worker.py", "rf-detr-small.pth": weights,
                  "README-RU.md": notes, "LICENSE": ROOT / "LICENSE"})
    for p in (ROOT / "src/volokitin_vision").rglob("*.py"):
        if "carmap" not in p.parts:
            files[p.relative_to(ROOT).as_posix()] = p
    for name in ("__init__", "collect", "protocol", "pilot05", "routing", "selection",
                 "detail09", "detail09_net", "transfer09", "reference09"):
        files[f"benchmarks/{name}.py"] = ROOT / f"benchmarks/{name}.py"
    for name in ("research-protocol.json", "research-protocol.sha256", "diagnostic.json"):
        files[f"configs/{name}"] = ROOT / f"configs/{name}"
    launcher = (ROOT / "tools/night09.py").read_bytes()
    inline = {"inputs.json": encode(frames), "plan.json": encode(plan())}
    with ZipFile(solver) as wheel:
        for name in wheel.namelist():
            if name.startswith(("torch_linear_assignment/", "torch_hungarian-0.1.0.dist-info/")):
                inline["vendor/" + name] = wheel.read(name)
    hashes = {}
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "kit.zip"
        with ZipFile(target, "x") as archive:
            def add(name, payload):
                info = ZipInfo(name, (2026, 12, 13, 0, 0, 0))
                info.compress_type = ZIP_STORED if name.endswith((".png", ".jpg", ".jpeg")) else ZIP_DEFLATED
                archive.writestr(info, payload, compresslevel=2)
                return hashlib.sha256(payload).hexdigest()

            main_hash = add("__main__.py", launcher)
            for name in sorted(files):
                path = files[name]
                if path.is_symlink() or not path.is_file():
                    raise ValueError(f"Expected regular file {name}")
                hashes[name] = add(name, path.read_bytes())
            for name, payload in sorted(inline.items()):
                hashes[name] = add(name, payload)
            add("kit.json", encode(dict(format="vv-pilot09/1", files=hashes, launcher_sha256=main_hash)))
        output.hardlink_to(target)
    print(f"Built {output.name}, {output.stat().st_size} bytes, SHA-256 {sha(output)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "weights", "solver", "notes", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
