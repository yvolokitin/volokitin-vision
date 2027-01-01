"""Reproduce the VV Field single-view evaluation on the original COCO val2017 JPEGs."""

import hashlib
import json
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock

import torch
from PIL import Image

from . import FieldDetector

LABELS = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
METRICS = "AP AP50 AP75 AP_S AP_M AP_L AR1 AR10 AR100 AR_S AR_M AR_L".split()


def _tf32_switches():
    """Return the settings that report TF32 in this PyTorch and their "off" value.

    PyTorch 2.9 replaced the allow_tf32 flags with fp32_precision settings
    that inherit from the level above. An operator level reports the value in
    force, whether its own or inherited, so the operator levels are read here.
    """
    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision") and hasattr(cudnn, "conv"):
        leaves = [cudnn.conv, matmul] + ([cudnn.rnn] if hasattr(cudnn, "rnn") else [])
        return [(leaf, "fp32_precision") for leaf in leaves], "ieee"
    return [(cudnn, "allow_tf32"), (matmul, "allow_tf32")], False


def tf32_disabled():
    """Whether TF32 is off for every CUDA operator at this moment."""
    switches, off = _tf32_switches()
    return all(getattr(owner, name) == off for owner, name in switches)


def autocast_active(device):
    """Whether automatic mixed precision is on for the device or for the CPU."""
    return any(torch.is_autocast_enabled(kind) for kind in {torch.device(device).type, "cpu"})


def precision_in_force(device):
    """Return "FP32", or "mixed" when autocast or reduced precision in oneDNN is on."""
    onednn = getattr(torch.backends, "mkldnn", None)
    levels = [getattr(onednn, name, None) for name in ("conv", "matmul", "rnn")]
    reduced = any(getattr(level, "fp32_precision", "none") not in ("none", "ieee") for level in levels)
    return "mixed" if reduced or autocast_active(device) else "FP32"


def _older_flags():
    """The flags before PyTorch 2.9, as (read, write, value that means off).

    The matmul name keeps "medium" apart from "high", which the flag cannot.
    """
    cudnn = torch.backends.cudnn
    return [
        (lambda: cudnn.allow_tf32, lambda value: setattr(cudnn, "allow_tf32", value), False),
        (torch.get_float32_matmul_precision, torch.set_float32_matmul_precision, "highest"),
    ]


def _follows(level, parent, kept, second="tf32"):
    """Whether a level takes its value from the level above.

    PyTorch returns the inherited value for a level that holds none of its
    own and offers no way to tell the two apart. So move the parent for a
    moment and see whether the level moves with it.
    """
    seen = level.fp32_precision
    if seen == "none":
        return True
    try:
        parent.fp32_precision = "ieee" if seen != "ieee" else second
        return level.fp32_precision != seen
    finally:
        parent.fp32_precision = kept


def _own(level, parent, kept, second="tf32"):
    """The value to write back to a level: its own, or "none" when it follows its parent."""
    return "none" if _follows(level, parent, kept, second) else level.fp32_precision


class _OneDNN:
    """The oneDNN backend level.

    Its attribute in torch.backends writes the top level instead (PyTorch
    2.15 and 2.16), so the value goes through set_flags().
    """

    @property
    def fp32_precision(self):
        return torch.backends.mkldnn.fp32_precision

    @fp32_precision.setter
    def fp32_precision(self, value):
        torch.backends.mkldnn.set_flags(_fp32_precision=value)


def _levels():
    """Each level the block writes, paired with the value to write back.

    For CUDA and for oneDNN these are the backend level, the convolution and
    RNN levels that hold a value of their own, and the matmul level. A
    convolution or RNN level that follows its parent is left alone: the CUDA
    ones start in an unset state that PyTorch cannot write back, and they
    get "ieee" through the parent anyway.
    """
    backends = torch.backends
    top = backends.fp32_precision  # the top level reports only its own value
    cudnn, onednn = backends.cudnn, getattr(backends, "mkldnn", None)
    groups = [(cudnn, (cudnn.conv, getattr(cudnn, "rnn", None)), backends.cuda.matmul, "tf32")]
    if hasattr(onednn, "matmul"):
        groups.append((_OneDNN(), (onednn.conv, onednn.rnn), onednn.matmul, "bf16"))
    found = []
    for parent, operators, matmul, second in groups:
        kept = _own(parent, backends, top, second)
        found.append((parent, kept))
        for level in operators:
            if level is not None and not _follows(level, parent, kept, second):
                found.append((level, level.fp32_precision))
        found.append((matmul, _own(matmul, parent, kept, second)))
    return found


# The backends and redirect_stdout are process-wide. Take the lock before
# reading settings and hold it through restoration, including on exceptions.
_PRECISION_LOCK = RLock()


@contextmanager
def full_precision(device="cpu"):
    """Serialize evaluations while retaining same-thread nesting."""
    with _PRECISION_LOCK, _precision_settings(device):
        yield


@contextmanager
def _precision_settings(device):
    """Run FP32 without TF32, as in the published protocol, then put every setting back.

    Inside the block reduced precision is off for convolutions, RNNs and
    matrix products in CUDA and in oneDNN, and automatic mixed precision is
    off for the device and the CPU. PyTorch enables TF32 for cuDNN
    convolutions by default. The settings are accepted on every build.

    From PyTorch 2.9 the block writes the levels listed by _levels(). If the
    caller chose a matmul precision other than "highest" through the older
    call, that name is set to "highest" as well, because cuBLAS refuses to
    run while the two disagree. On exit the name returns first and each
    level then gets back what it held, so a level that followed its parent
    follows it again.

    The older cuDNN flag is never written. Writing it would fix the
    convolution levels for the rest of the process. Reading that flag inside
    the block can therefore fail. Nothing in the evaluation reads it.
    """
    _, off = _tf32_switches()
    current = off == "ieee"
    levels = _levels() if current else []
    older, name = [], None
    try:
        with ExitStack() as stack:
            for kind in sorted({torch.device(device).type, "cpu"}):
                stack.enter_context(torch.autocast(device_type=kind, enabled=False))
            if current:
                for level, _ in levels:
                    level.fp32_precision = "ieee"
                try:
                    # Readable now that both matmul levels agree.
                    asked = torch.get_float32_matmul_precision()
                except RuntimeError:
                    asked = "highest"
                if asked != "highest":
                    name = asked
                    torch.set_float32_matmul_precision("highest")
            else:
                for read, write, value in _older_flags():
                    older.append((write, read()))
                    write(value)
            yield
    finally:
        for write, value in older:
            write(value)
        if name is not None:
            torch.set_float32_matmul_precision(name)
        for level, value in levels:
            level.fp32_precision = value


def environment(device):
    """Record what a third party needs to compare two reports."""
    packages = {}
    for name in ("volokitin-vision", "torch", "torchvision", "numpy", "Pillow", "pycocotools"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "threads": torch.get_num_threads(),
    }
    if device == "cuda":
        info["cuda"] = torch.version.cuda
        info["cudnn"] = torch.backends.cudnn.version()
        info["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
    return info


def evaluate(adapter, root, output, batch_size=8):
    """Write the full prediction stream and report together in a fresh directory."""
    from ..v05 import FieldDetector as E60Detector

    if not isinstance(adapter, (FieldDetector, E60Detector)):
        raise ValueError("evaluate-coco requires a VV Field v0.4.0, v0.5.0, v0.6.0 or E60 checkpoint")
    if type(batch_size) is not int or not 1 <= batch_size <= adapter.max_batch_size:
        raise ValueError("Expected a batch size of 1 to 8")
    target = Path(output).expanduser().absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"Expected a new evaluation directory: {target}")
    root = Path(root).expanduser()
    labels = root / "annotations/instances_val2017.json"
    with labels.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != LABELS:
            raise ValueError("Expected the original instances_val2017.json")
    from pycocotools.coco import COCO

    with _PRECISION_LOCK, redirect_stdout(sys.stderr):
        gt = COCO(str(labels))
    if [(c.category_id, c.name) for c in adapter.categories] != sorted(
        (k, c["name"]) for k, c in gt.cats.items()
    ):
        raise ValueError("Evaluation requires the COCO-80 label set")

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        stage = Path(tmp) / "evaluation"
        stage.mkdir()
        with full_precision(adapter.device):
            report = _measure(adapter, gt, root / "val2017", batch_size, stage)
        (stage / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Evaluation directory appeared during evaluation: {target}")
        stage.rename(target)
    return report["metrics"]


def _measure(adapter, gt, images_dir, batch_size, stage):
    from pycocotools.cocoeval import COCOeval

    def load(key):
        item = gt.imgs[key]
        # The official annotations use the raw JPEG orientation.
        with Image.open(images_dir / item["file_name"]) as im:
            if im.size != (item["width"], item["height"]):
                raise ValueError(f"Wrong COCO dimensions for image {key}")
            return im.convert("RGB")

    ids = sorted(gt.imgs)
    digest = hashlib.sha256()
    rows = []
    with ThreadPoolExecutor(3) as pool, (stage / "predictions.jsonl").open("xb") as stream:
        for i in range(0, len(ids), batch_size):
            keys = ids[i : i + batch_size]
            results = adapter.coco_batch(list(pool.map(load, keys)), keys)
            for key, boxes in zip(keys, results, strict=True):
                rows.extend(boxes)
                line = (json.dumps({"id": key, "rows": boxes}, allow_nan=False) + "\n").encode()
                stream.write(line)
                digest.update(line)
            if i % 256 == 0:
                print(i, len(ids), file=sys.stderr, flush=True)

    with redirect_stdout(sys.stderr):
        if rows:
            detections = gt.loadRes(rows)
        else:
            detections = type(gt)()
            detections.dataset = {**gt.dataset, "annotations": []}
            detections.createIndex()
        ev = COCOeval(gt, detections, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    per_class = []
    for i, cid in enumerate(ev.params.catIds):
        p = ev.eval["precision"][:, :, i, 0, -1]
        per_class.append(
            {
                "category_id": int(cid),
                "name": gt.cats[cid]["name"],
                "ap": float(p[p >= 0].mean()) * 100,
            }
        )
    return {
        **adapter.info,
        "metrics": {k: float(v) * 100 for k, v in zip(METRICS, ev.stats, strict=True)},
        "labels_sha256": LABELS,
        "predictions_sha256": digest.hexdigest(),
        "frames": len(ids),
        "device": adapter.device,
        "batch_size": batch_size,
        # Both read, not assumed: evaluate() wraps this call in full_precision().
        "precision": precision_in_force(adapter.device),
        "tf32": not tf32_disabled(),
        "torch": str(torch.__version__),
        "environment": environment(adapter.device),
        "by_category": per_class,
        "category": "COCO-80",
        "maxDets": 100,
        "detections": len(rows),
    }
