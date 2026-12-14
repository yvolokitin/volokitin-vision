"""Stage an isolated historical MPS or RTX trial from a checkout and verified inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RTX = ROOT / "experiments/rtx"
PROOF = json.loads((RTX / "provenance.json").read_bytes())
SELECTOR = "pilot03/baseline02/runs/m4-selector108/selector.pt"
WEIGHT = "weights/rf-detr-small.pth"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def sources(version):
    for name, checksum in PROOF["sources"][version]["code_sha256"].items():
        if name in ("bench.py", "vv/fast04c.py"):
            path = RTX / version / Path(name).name
        else:
            path = ROOT / name
        yield name, verified(path, checksum)


def manifest(root, files, dest):
    with dest.open("x", encoding="utf-8") as file:
        for path in sorted(files):
            file.write(f"{digest(path)}  {path.relative_to(root).as_posix()}\n")


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def mac04(data, inputs):
    p3 = data / "pilot03"
    baseline = p3 / "baseline02"
    cfg = json.loads((baseline / "baseline.json").read_bytes())
    proof = {}
    for trial in ("m4-pilot01-adaptive-1024", "m4-pilot01-buffer-1024", "songdo02-pilot"):
        rows = json.loads((baseline / "comparisons" / trial / "report.json").read_bytes())
        proof[trial] = [row["id"] for row in rows["frames"]]
    proof["excluded_selector_ids"] = sorted(cfg["selectors"]["m4-pilot01-selector"]["ids"])
    save(inputs / "pilot01-proof.json", proof)
    rows = json.loads((p3 / "manifest.json").read_bytes())["frames"]
    frames = {name: [r for r in rows if r["split"] == name] for name in ("validation", "evaluation")}
    indexed = {r["id"]: r for r in rows}
    frames["pilot01"] = [indexed[i] for i in proof["songdo02-pilot"]]
    save(inputs / "frames.json", frames)
    order = {k: np.random.default_rng(42).permutation([r["id"] for r in v]).tolist()
             for k, v in frames.items()}
    save(inputs / "order.json", order)
    for name, sha in PROOF["mac"].items():
        verified(inputs.parent / name, sha)
    shutil.copyfile(p3 / "m4/frozen25/report.json", inputs / "frozen25.json")
    shutil.copyfile(p3 / "m4/frozen25/misses.csv", inputs / "frozen25-misses.csv")


def mac04b(parent, inputs):
    files = [verified(parent / name, PROOF["mac"][name]) for name in
             ("config.json", "inputs/frames.json", "inputs/order.json")]
    for path in files:
        shutil.copyfile(path, inputs / ("pilot04.json" if path.name == "config.json" else path.name))
    # Bind only the parent records used by the replay, comparison and verifier.
    ids = json.loads((inputs / "order.json").read_bytes())["evaluation"]
    for batch, methods, repeats in ((1, ("six_support", "pilot04", "grid_support"), (1,)),
                                    (8, ("grid", "fixed", "six", "pilot04"), (1, 2, 3))):
        for method in methods:
            for i in ids:
                for rep in repeats:
                    files.append(parent / f"records/evaluation/{i:05}-{method}-b{batch}-r{rep}.json")
    manifest(parent, files, inputs / "pilot04.sha256")


def _stage(build, out, *args):
    """Keep the public run name free until every input and manifest passes."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp) / "run"
        build(staged, *args)
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        staged.rename(out)


def stage_mac(data, target, out, parent):
    _stage(_build_mac, out, data, target, parent)


def _build_mac(out, data, target, parent):
    if target == "04b" and parent is None:
        raise ValueError("Supply the completed Pilot 04 --parent for 04b")
    for name, sha in PROOF["inputs"].items():
        verified(data / name, sha)
    for row in json.loads((data / "pilot03/index1000.json").read_bytes()):
        verified(data / "songdo-v2/train/images" / row["file"], row["jpeg_sha256"])
    out.mkdir()
    for path in ("src/vv", "inputs", "cache", "logs"):
        (out / path).mkdir(parents=True)
    for path in sorted((ROOT / "vv").glob("*.py")):
        shutil.copyfile(path, out / "src/vv" / path.name)
    shutil.copyfile(ROOT / f"experiments/config{target}.json", out / "config.json")
    shutil.copyfile(ROOT / f"experiments/protocol{target}.md", out / "protocol.md")
    if target == "04":
        mac04(data, out / "inputs")
    else:
        mac04b(parent, out / "inputs")
    names = [p for p in out.rglob("*") if p.is_file()]
    manifest(out, names, out / ("before.sha256" if target == "04" else "protocol.sha256"))
    if target == "04b":
        manifest(out, [out / "src/vv/replay04b.py", out / "protocol.sha256"], out / "replay.sha256")


def stage_rtx(data, version, out):
    _stage(_build_rtx, out, data, version)


def _build_rtx(out, data, version):
    files = dict(sources(version))
    files["experiments/config04.json"] = verified(ROOT / "experiments/config04.json",
                                                  PROOF["mac"]["config.json"])
    for name in ("pilot03/index1000.json", "pilot03/manifest.json", SELECTOR, WEIGHT):
        key = name.replace("pilot03/", "inputs/")
        files[key] = verified(data / name, PROOF["inputs"][name])
    result = "VV-RTX03-results.zip"
    files["home/vv-rtx03/results.zip"] = verified(data / result, PROOF["archives"][result])
    out.mkdir()
    for key, path in files.items():
        dest = out / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    # The frozen benchmarks resolve Path.home()/vv-rtx03. Give them a private HOME.
    images = data / "songdo-v2/train/images"
    link = out / "home/vv-rtx03/data/songdo-v2/train"
    link.mkdir(parents=True)
    (link / "images").symlink_to(images.resolve(strict=True), target_is_directory=True)
    manifest(out, [out / k for k in files], out / "before.sha256")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("mac04", "mac04b", "rtx04", "rtx04b", "rtx04c"))
    parser.add_argument("--data", type=Path, required=True, help="Local VV_DATA directory")
    parser.add_argument("--out", type=Path, required=True, help="Fresh run directory")
    parser.add_argument("--parent", type=Path, help="Completed Pilot 04 run for mac04b")
    args = parser.parse_args()
    try:
        if args.target.startswith("rtx"):
            stage_rtx(args.data, args.target[3:], args.out)
        else:
            stage_mac(args.data, args.target[3:], args.out, args.parent)
        print(f"Prepared {args.out}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
