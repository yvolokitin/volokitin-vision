"""One-device smoke test on controlled UVG fixtures using an isolated installed wheel.

Invoke through the bundle launcher. Only structured measurements are returned.
Private logs, local paths, input pixels and checkpoints stay on the workstation.
"""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile


COCO_SHA256 = "d81979a9213a2109345158ce9232668df4c1ae52e9b8db3f2ec0a8cbad959b33"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True)


def save_results(dest, report, rows):
    """No directory traversal or log capture. Only fixed in-memory records are exported."""
    files = {
        "report.json": encode(report) + "\n",
        "predictions.jsonl": "".join(encode(row) + "\n" for row in rows),
        "run.log": "\n".join(report["stages"]) + "\n",
    }
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(value.encode()).hexdigest()}  {name}\n" for name, value in files.items())
    with ZipFile(dest, "x", ZIP_DEFLATED) as archive:
        for name, value in files.items():
            archive.writestr(name, value)


def timing(samples):
    ordered = sorted(samples)
    n = len(ordered)
    return dict(n=n, p50_ms=statistics.median(ordered),
                p95_ms=ordered[math.ceil(0.95 * n) - 1] if n >= 20 else None)


def driver_version():
    """Limit nvidia-smi output to a numeric driver version, excluding host and serial IDs."""
    try:
        run = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader,nounits"],
                             check=True, capture_output=True, text=True, timeout=10)
        values = {row.strip() for row in run.stdout.splitlines()}
        if len(values) == 1 and re.fullmatch(r"[0-9.]+", next(iter(values))):
            return values.pop()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        pass
    return None


def runtime(device):
    import torch

    info = dict(device=device, python=platform.python_version(), os=platform.system(),
                packages={name: version(name) for name in
                          ("volokitin-vision", "torch", "torchvision", "rfdetr", "Pillow", "numpy")},
                cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    if device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected one visible CUDA device. Check CUDA_VISIBLE_DEVICES and PyTorch.")
        props = torch.cuda.get_device_properties(0)
        info.update(gpu=props.name, gpu_bytes=props.total_memory, capability=[props.major, props.minor],
                    nvidia_smi_driver=driver_version())
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    return info


def peak(device, reset=False):
    if device == "cuda":
        import torch

        if reset:
            torch.cuda.reset_peak_memory_stats()
        else:
            return torch.cuda.max_memory_allocated()
    return None


def frames(fixtures):
    """The 8K composition repeats the measured native 4K frame without resizing."""
    from PIL import Image

    boxes = json.loads((fixtures / "floorball.json").read_text(encoding="utf-8"))["boxes_xyxy"]
    with Image.open(fixtures / "floorball.png") as original:
        frame = original.convert("RGB")
    if frame.size != (3840, 2160) or len(boxes) != 5:
        raise ValueError("Expected the five-person native FloorballGame fixture")
    yield "native-4k", frame, boxes
    composite = Image.new("RGB", (7680, 4320))
    truth = []
    for x, y in ((0, 0), (3840, 0), (0, 2160), (3840, 2160)):
        composite.paste(frame, (x, y))
        truth.extend((a + x, b + y, c + x, d + y) for a, b, c, d in boxes)
    yield "repeated-4k-on-8k", composite, truth


def quality(boxes, detections):
    from volokitin_vision.evaluation import match

    hits, extra, missed = match(boxes, detections, 0.5)
    return dict(tp=len(hits), fp=len(extra), fn=len(missed))


def measure(model, tag, image, truth, mode, warmup, repeats, rows):
    from volokitin_vision.tiling import nms

    adapter = model.adapter
    options = dict(mode=mode, classes=["person"], input_size=512, score=0.25, iou=0.5, batch_size=4)
    if mode == "tiled":
        options.update(tile_size=1024, overlap=192)
    for _ in range(warmup):
        model.predict(image, **options)
    adapter.synchronize()
    peak(adapter.device, reset=True)
    samples, checks = [], []
    for index in range(repeats):
        start = perf_counter()
        result = model.predict(image, **options)
        adapter.synchronize()
        samples.append((perf_counter() - start) * 1000)
        actual = quality(truth, result.detections)
        checks.append(actual)
        rows.append(dict(frame=tag, mode=mode, repeat=index, elapsed_ms=samples[-1],
                         measured=actual, ordinary_nms=quality(truth, nms(result.candidates, 0.5)),
                         candidates=len(result.candidates), stages_ms=result.stats["timings_ms"],
                         windows=len(result.stats["windows"]), batches=result.stats["batch_sizes"],
                         detections=[asdict(det) for det in result.detections]))
    return dict(**timing(samples), peak_allocated_bytes=peak(adapter.device), options=options,
                min_tp=min(q["tp"] for q in checks), max_fp=max(q["fp"] for q in checks),
                max_fn=max(q["fn"] for q in checks))


def snapshot(model, image):
    result = model.predict(image, mode="tiled", score=0.01, batch_size=2)
    return dict(categories=[asdict(c) for c in model.categories],
                detections=[dict(id=d.category_id, score=d.score, xyxy=d.xyxy) for d in result.detections])


def compare(before, after):
    left, right = before["detections"], after["detections"]
    same = (before["categories"] == after["categories"] and bool(left)
            and [d["id"] for d in left] == [d["id"] for d in right])
    score = delta = None
    if same:
        score = max(abs(a["score"] - b["score"]) for a, b in zip(left, right, strict=True))
        delta = max(abs(x - y) for a, b in zip(left, right, strict=True)
                    for x, y in zip(a["xyxy"], b["xyxy"], strict=True))
    return dict(before=len(left), after=len(right), max_score_error=score, max_xyxy_error=delta,
                passed=same and score <= 1e-4 and delta <= 0.5)


def train_and_reload(model, args, folder):
    device = args.device
    dataset = args.bundle / "fixtures" / "dataset"
    peak(device, reset=True)
    start = perf_counter()
    run = model.train(dataset, 1, folder / "train", batch_size=2, require_groups=True)
    model.adapter.synchronize()
    elapsed = (perf_counter() - start) * 1000
    allocated = peak(device)
    training = json.loads(run.report.read_text(encoding="utf-8"))
    before = snapshot(run.model, dataset / "valid/valid.jpg")
    # Use an empty model cache and a separate interpreter outside the source tree.
    command = [sys.executable, "-I", str(Path(__file__).resolve()), "--bundle", str(args.bundle),
               "--installation", str(args.installation), "--device", device, "--reload"]
    env = dict(os.environ, HF_HUB_OFFLINE="1", RF_HOME=str(folder / "empty-cache"))
    subprocess.run(command, cwd=folder, env=env, check=True)
    after = json.loads((folder / "restored.json").read_text(encoding="utf-8"))
    return dict(epoch_ms=elapsed, peak_allocated_bytes=allocated, categories=before["categories"],
                steps=training["steps"], losses=training["losses"],
                classifier_max_abs_update=training["classifier_max_abs_update"],
                checkpoint_sha256=digest(run.checkpoint), reload=compare(before, after))


def smoke(args, report, rows):
    from volokitin_vision import load_model

    def stage(name):
        print(name, flush=True)
        report["stages"].append(name)

    stage("runtime")
    report["runtime"] = runtime(args.device)
    stage("load-weights")
    if args.weights and digest(args.weights) != COCO_SHA256:
        raise ValueError("Expected RF-DETR Small COCO weights with the documented SHA-256")
    model = load_model(device=args.device, weights=args.weights)
    report["weights_sha256"] = model.adapter.weights_sha256
    if model.adapter.device != args.device or model.adapter.weights_sha256 != COCO_SHA256:
        raise RuntimeError("Unexpected device or RF-DETR Small COCO checkpoint")
    warmup, repeats = (1, 1) if args.quick else (10, 20)
    report.update(warmup=warmup, repeats=repeats, results={})
    for tag, image, truth in frames(args.bundle / "fixtures"):
        for mode in ("whole", "tiled"):
            name = f"{tag}-{mode}"
            stage(name)
            report["results"][name] = measure(model, tag, image, truth, mode, warmup, repeats, rows)
    stage("train-and-reload")
    with TemporaryDirectory() as work:
        report["training"] = train_and_reload(model, args, Path(work))
    tiled = report["results"]["native-4k-tiled"]
    report["checks"] = dict(seams_4k=tiled["min_tp"] == 5 and tiled["max_fp"] <= 1,
                            persons_on_composite=report["results"]["repeated-4k-on-8k-tiled"]["min_tp"] > 0,
                            reload=report["training"]["reload"]["passed"])
    report["passed"] = all(report["checks"].values())
    stage("finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--installation", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--quick", action="store_true", help="One warm-up and one measured pass")
    parser.add_argument("--reload", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.bundle = args.bundle.resolve(strict=True)
    args.installation = args.installation.resolve(strict=True)
    sys.path.insert(0, str(args.installation))
    import volokitin_vision as vv

    if not Path(vv.__file__).resolve().is_relative_to(args.installation):
        raise RuntimeError("Expected the freshly installed wheel")
    if args.reload:
        runtime(args.device)
        model = vv.load_model(device=args.device, checkpoint=Path("train/model.pt"))
        restored = snapshot(model, args.bundle / "fixtures/dataset/valid/valid.jpg")
        Path("restored.json").write_text(encode(restored), encoding="utf-8")
        return 0
    manifest = args.bundle / "manifest.json"
    details = json.loads(manifest.read_text(encoding="utf-8"))
    revision = details["revision"]
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Expected a complete Git revision")
    report = dict(format="vv-cuda-smoke/1", revision=revision, manifest_sha256=digest(manifest),
                  local_probe=bool(details.get("local_probe")),
                  passed=False, stages=[])
    rows = []
    dest = args.bundle / f"VV-CUDA-smoke-results-{revision[:8]}.zip"
    if dest.exists():
        raise FileExistsError(f"Move the previous results before running again: {dest}")
    try:
        smoke(args, report, rows)
    except Exception as exc:
        # Keep tracebacks and environment-specific messages out of the results archive.
        report["failure"] = type(exc).__name__
        raise
    finally:
        save_results(dest, report, rows)
        print(f"Result archive: {dest}", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
