"""Reproduce the registered Songdo Pilot 03 comparison on MPS, CUDA or CPU."""
import argparse
from importlib.metadata import version
import platform
from pathlib import Path
import sys

from . import oracle03, report03
from .capture03 import IMAGES, digest, models, raw_pass, read_npz
from .data03 import restore
from .manifest03 import read, save, validate
from .study03 import score, validation
from .timing03 import benchmark, summary
from .verify03 import check
from .windows03 import LABELS


def environment(device):
    import torch
    versions = {k: version(k) for k in ("torch","torchvision","rfdetr","numpy","pillow","supervision")}
    return dict(python=sys.version, system=platform.platform(), device=device, versions=versions,
                threads=torch.get_num_threads(), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if device == "cuda" else None)


def run_study(inputs, run, runtime, device, config, frames, frozen):
    valid = [s for s in frames if s["split"] == "validation"]
    selected = [s for s in frames if s["split"] != "excluded"]
    save(run / "environment.json", environment(device))
    print("Calibrating on validation only", flush=True)
    lock, expected = validation(valid, run, config, inputs / "manifest.json", frozen)
    print("Locked", lock["thresholds"], flush=True)
    save(run / "replay02.json", check(inputs / "baseline02", run))
    heats = {s["id"]: read_npz(run / "heat" / f"{s['id']:05}.npz")["v2"] for s in selected}
    oracle03.run(selected, heats, run / "oracle")
    methods, evaluation = score(frames, run, lock, expected)
    benchmark(runtime, lock, evaluation, valid, run)
    summary(methods, evaluation, config, run)
    save(run / "report.json", dict(device=device, target=config["target"], methods=methods,
                                   frames=evaluation, protocol=config,
                                   lock_sha256=digest(run / "thresholds.json")))
    print(report03.build(run, IMAGES))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New directory for all results")
    parser.add_argument("--config", type=Path, default=Path("experiments/pilot03.json"))
    parser.add_argument("--device", choices=["mps","cuda","cpu"], required=True)
    parser.add_argument("--lock", type=Path, help="Replay thresholds calibrated on a different device")
    args = parser.parse_args()
    inputs, run = args.inputs, args.out
    if not args.config.is_file():
        parser.error("Pass --config /path/to/experiments/pilot03.json from the repository or kit")
    config = read(args.config)
    if (config["methods"] != list(LABELS) or config["threshold_step"] != .0025 or
            config["iou"] != .5 or config["warmup_frames"] < 1 or config["repeats"] < 1):
        parser.error("Protocol incompatible with this version of Pilot 03")
    frames = validate(inputs, read(inputs / "manifest.json"))
    restore(inputs / "index1000.json")
    run.mkdir(parents=True, exist_ok=False)
    runtime = models(inputs / "baseline02", args.device, config["seed"])
    raw_pass(*runtime[:2], frames, run)
    run_study(inputs, run, runtime, args.device, config, frames, args.lock)


if __name__ == "__main__":
    main()
