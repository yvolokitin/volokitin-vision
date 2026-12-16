"""One isolated COCO-80 trial. Validate exactly the checkpoint users can unpack."""

from __future__ import annotations

import fcntl
import os
import platform
import tempfile
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from benchmarks import field32_coco, field32_person, field32_speed
from tools import pack_cocolab as kit
from tools import pack_field32
from tools.cocolab_results import pack_predictions
from tools.field_runtime import now, read, save, sha
from volokitin_vision import load_model
from volokitin_vision.detectors.field import multi, net
from volokitin_vision.detectors.field.train import update


def runtime(device):
    versions = {
        k: version(k) for k in ("torchvision", "numpy", "pillow", "pycocotools")
    }
    versions.update(
        python=platform.python_version(),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
    )
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        uid = os.environ["CUDA_VISIBLE_DEVICES"].lower().removeprefix("gpu-")
        if (
            torch.cuda.device_count() != 1
            or not torch.cuda.is_bf16_supported()
            or props.name != "NVIDIA GeForce RTX 3090"
            or str(props.uuid).lower().removeprefix("gpu-") != uid
        ):
            raise RuntimeError("Expected the selected BF16-capable RTX 3090")
    return versions


def parent(app):
    with ZipFile(app) as z:
        record = pack_field32.extract(z.read("weights.bin"), "fast", False)
    if record["source_sha256"] != kit.PARENT or len(record["names"]) != 80:
        raise ValueError("Unexpected parent")
    return record


def probe(app, device, folder):
    from PIL import Image
    from pycocotools import mask
    from pycocotools.cocoeval import COCOeval

    boxes = [[0.0, 0.0, 12.0, 16.0]]
    if (
        mask.iou(boxes, boxes, [0])[0, 0] != 1
        or COCOeval(iouType="bbox").params.maxDets[-1] != 100
    ):
        raise RuntimeError("COCO API probe failed")
    torch.manual_seed(91)
    model = multi.widen(net.build(parent(app))).to(
        device, memory_format=torch.channels_last
    )
    model.stem.requires_grad_(False).eval()
    side, batch = (640, 10) if device == "cuda" else (160, 2)
    data = np.array([[79, 8, 7, side - 4, side - 4], [0, 20, 20, 44, 51]], np.float32)
    y = multi.encoder(model, compact=True)(data, [], side, 80, (0, 0, side, side))
    pixels = np.random.default_rng(42).integers(
        0, 256, (batch, side, side, 3), dtype=np.uint8
    )

    def optimizer():
        return torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),
            lr=0.0001,
            fused=device == "cuda",
            foreach=False,
        )

    opt = optimizer()
    losses = []
    for i in range(2):
        losses.append(
            update(
                model,
                [(p, y) for p in pixels],
                opt,
                compact=True,
                rank_mix=0.65,
                bf16=True,
            )
        )
        if not i:
            torch.save(opt.state_dict(), folder / "optimizer.pt")
            opt = optimizer()
            opt.load_state_dict(
                torch.load(
                    folder / "optimizer.pt", map_location=device, weights_only=True
                )
            )
    record = parent(app)
    record.update(
        format=multi.WIDE_FORMAT, state=model.state_dict(), step=record["step"] + 2
    )
    torch.save(record, folder / "probe.pt")
    saved = net.load_record(folder / "probe.pt")
    restored = kit.portable(app, saved, sha(folder / "probe.pt"), folder / "model.zip")
    torch.save(restored, folder / "portable.pt")
    detector = load_model("field", checkpoint=folder / "portable.pt", device=device)
    preds = detector.adapter.predict_frame(Image.fromarray(pixels[0]), 0.0)
    if not preds or not np.isfinite(losses).all():
        raise ValueError("COCO probe failed")
    return {
        "loss": losses,
        "detections": len(preds),
        "portable_bytes": (folder / "model.zip").stat().st_size,
    }


def fit(app, work, data, job, device, *, smoke=False):
    """Resume only a complete optimizer snapshot from this immutable kit."""
    source = work / "parent.pt"
    base = parent(app)
    if source.exists():
        existing = net.load_record(source)
        if (
            any(existing.get(k) != v for k, v in base.items() if k != "state")
            or set(existing["state"]) != set(base["state"])
            or any(
                not torch.equal(existing["state"][k], v)
                for k, v in base["state"].items()
            )
        ):
            raise ValueError("Changed initial weights")
    else:
        save_torch(source, base)
    folder = work / "fit"
    settings = dict(kit.TRAIN)
    ticket = kit.trial_id(sha(app), job)
    wide, mix = kit.JOBS[job]
    if smoke:
        settings.update(steps=2, finish=1, side=160, workers=1, save=1)
    resume = (folder / "resume.pt").is_file()
    args = SimpleNamespace(
        **settings,
        wide=wide,
        rank_mix=mix,
        root=data,
        coco=data / "train2017",
        output=folder,
        checkpoint=source,
        device=device,
        smoke=smoke,
        subset=None,
        cache=None,
        native=None,
        resume=resume,
        trial_id=ticket,
    )
    if not (folder / "recipe.json").exists():
        if folder.exists() and not resume:
            folder.rename(work / f"interrupted-{time.time_ns()}")
        field32_person.train(args)
    options = read(folder / "options.json")
    expected = folder / f"step-{settings['steps']}.pt"
    for key, v in vars(args).items():
        if key not in ("workers", "resume") and options[key] != (
            str(v) if isinstance(v, Path) else v
        ):
            raise ValueError(f"Different fitted configuration: {key}")
    if (
        sha(expected) != read(folder / "recipe.json")["sha256"]
        or options["sha256"] != sha(source)
        or (not smoke and options["manifest"] != kit.MANIFEST)
        or net.load_record(expected).get("trial_id") != ticket
    ):
        raise ValueError("Invalid completed fit")
    return expected


def save_torch(path, record):
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    os.replace(tmp, path)


def trial(app, work, data, job, device):
    start = now()
    post_fit = (work / "fit" / "recipe.json").is_file()
    resumed = (work / "fit" / "resume.pt").is_file() and not post_fit
    checkpoint = fit(app, work, data, job, device)
    source = sha(checkpoint)
    record = net.load_record(checkpoint)
    wide, _ = kit.JOBS[job]
    if (
        record["step"] != 76000 + kit.STEPS
        or record["format"] != (multi.WIDE_FORMAT if wide else multi.FORMAT)
        or record["parent_sha256"] != sha(work / "parent.pt")
    ):
        raise ValueError("Different training chain")
    peak = (
        torch.cuda.max_memory_allocated() if device == "cuda" and not post_fit else None
    )
    with tempfile.TemporaryDirectory(dir=work) as directory:
        stage = Path(directory)
        model = stage / f"VV-COCO-{job}.zip"
        boxes = stage / f"VV-COCO-{job}.bin"
        row = kit.portable(app, record, source, model)
        saved = stage / "portable.pt"
        torch.save(row, saved)
        loaded = load_model("field", checkpoint=saved, device=device)
        parameters = sum(p.numel() for p in loaded.adapter.net.parameters())
        speed = field32_speed.measure(
            loaded.adapter, sorted((data / "val2017").glob("*.jpg"))[:128], 4, 2, 0.25
        )
        del loaded
        # Serialize official scoring to avoid four simultaneous COCO API memory peaks.
        with (work.parent / "evaluate.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            scoring = stage / "val"
            field32_coco.run(
                SimpleNamespace(
                    root=data,
                    checkpoint=saved,
                    device=device,
                    output=scoring,
                    per_category=True,
                )
            )
        report = read(scoring / "report.json")
        binary = pack_predictions(scoring / "predictions.jsonl", boxes)
        if binary["predictions_sha256"] != report["predictions_sha256"]:
            raise RuntimeError("Prediction round trip failed")
        files = {
            p.name: sha(p) for p in (model, boxes, saved, scoring / "predictions.jsonl")
        }
        for path in (model, boxes, saved, scoring / "predictions.jsonl"):
            os.replace(path, work / path.name)
        save(work / "speed.json", speed)
        return {
            "attempt_start": start,
            "finish": now(),
            "source_sha256": source,
            "parameters": parameters,
            "trial_id": record["trial_id"],
            "post_fit": post_fit,
            "resumed": resumed,
            "speed_sha256": sha(work / "speed.json"),
            "options_sha256": sha(work / "fit" / "options.json"),
            "peak_allocated_bytes": peak,
            "checkpoint_step": record["step"],
            "files": files,
            "speed": speed["summary"],
            "evaluation": report,
            "transport": binary,
        }
