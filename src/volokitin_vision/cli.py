"""Volokitin Vision command line. Model dependencies are loaded on demand."""
import argparse
from contextlib import contextmanager, redirect_stdout
import signal
import sys
import threading
from dataclasses import asdict
import json
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version

from . import __version__, load_model
from .export import encode_json
from .export.files import aliases, stage_outputs, validate_paths
from .detectors.rfdetr.classes import COCO


@contextmanager
def _termination_signals():
    """Unwind staged exports and training on termination, including a terminal hangup."""
    def terminate(signum, frame):
        raise SystemExit(128 + signum)

    installed = []
    try:
        if threading.current_thread() is threading.main_thread():
            for name in ("SIGTERM", "SIGHUP"):
                sig = getattr(signal, name, None)
                # Preserve nohup and handlers installed by an embedding process.
                if sig is not None and signal.getsignal(sig) == signal.SIG_DFL:
                    signal.signal(sig, terminate)
                    installed.append(sig)
        yield
    finally:
        for sig in installed:
            signal.signal(sig, signal.SIG_DFL)


def _doctor():
    info = {"python": platform.python_version(), "system": platform.platform()}
    for package in ("volokitin-vision", "torch", "torchvision", "rfdetr", "Pillow", "numpy"):
        try:
            info[package] = version(package)
        except PackageNotFoundError:
            info[package] = None
    if info["torch"]:
        import torch

        info.update(mps=torch.backends.mps.is_available(), cuda=torch.cuda.is_available())
    return info


def _parser():
    parser = argparse.ArgumentParser(prog="volokitin-vision", description="High-resolution object detection")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("doctor", help="Show environment and available accelerators")
    coco = subs.add_parser("evaluate-coco", allow_abbrev=False,
                           help="Evaluate VV Field v0.4.0 or E60 box AP on COCO val2017")
    coco.add_argument("--checkpoint", "--weights", required=True, type=Path)
    coco.add_argument("--root", required=True, type=Path, help="COCO root with annotations/ and val2017/")
    coco.add_argument("--output", required=True, type=Path, help="A new evaluation directory")
    coco.add_argument("--batch-size", type=int, default=8, choices=range(1, 9))
    coco.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"])
    for action, description in (
        ("classes", "List dataset IDs, names and detection head indices"),
        ("train", "Train an adapter on COCO train/valid"),
        ("predict", "Detect in one image"),
        ("evaluate", "Score merged boxes on full validation frames"),
    ):
        sub = subs.add_parser(action, help=description, allow_abbrev=False)
        sub.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
        sub.add_argument("--adapter", default="rfdetr", help="rfdetr, detail, spatial, field or an installed detector plugin")
        group = sub.add_mutually_exclusive_group()
        group.add_argument("--weights", type=Path, help="Local model weights")
        group.add_argument("--checkpoint", type=Path,
                           help="Initial model.pt for a trainable adapter" if action == "train" else "Standalone model.pt")
        if action == "classes":
            continue
        sub.add_argument("--tile-size", type=int, default=1024 if action == "train" else None)
        sub.add_argument("--overlap", type=int, default=192 if action == "train" else None, help="Minimum overlap in source pixels")
        sub.add_argument("--batch-size", type=int, default=2 if action == "train" else 4,
                         help="Training batch" if action == "train" else "Window batch (native adapters schedule internally)")
        sub.add_argument("--input-size", type=int, help="Override the detector input side")
        if action in ("train", "evaluate"):
            sub.add_argument("--require-groups", action="store_true", help="Require a group key on every frame")
            sub.add_argument("--dataset", type=Path, required=True)
        if action == "train":
            sub.add_argument("--min-side", type=float, default=1.0)
            sub.add_argument("--min-visibility", type=float, default=0.25)
            sub.add_argument("--epochs", type=int, default=1)
            sub.add_argument("--output-dir", type=Path, required=True, help="A new directory")
            sub.add_argument("--lr", type=float, help="Learning rate (VV Field v0.4.0 defaults to 0.0003, others to 0.0001)")
            sub.add_argument("--seed", type=int, default=42)
            continue
        sub.add_argument("--mode", choices=["whole", "tiled", "context", "native"],
                         help="VV Field v0.4.0 and E60 default to whole, earlier releases to native. RF-DETR defaults to tiled.")
        sub.add_argument("--score", type=float, default=0.25,
                         help="Exclusive operating threshold (default 0.25). AP always uses scores above zero.")
        sub.add_argument("--iou", type=float, help="Merge IoU (default 0.5, VV Field v0.4.0 and E60 use fixed 0.55 in whole mode)")
        sub.add_argument("--json", type=lambda s: None if s == "-" else Path(s),
                         help="Output file, or - for stdout (default)")
        if action == "predict":
            sub.add_argument("image", type=Path)
            sub.add_argument("--classes", nargs="+", help="Space-separated class names, quote multi-word names")
            sub.add_argument("--overlay", type=Path)
            sub.add_argument("--coco", type=Path)
            sub.add_argument("--image-id", type=int, help="Required for --coco")
        else:
            sub.add_argument("--ap", action="store_true", help="Compute full-frame AP and pixel-size strata")
            sub.add_argument("--max-detections", type=int, default=500, help="Post-merge AP limit per frame")
            sub.add_argument("--match-iou", type=float, default=0.5, help="Minimum IoU for an evaluation match")
    return parser


def _run(args):
    opts = vars(args).copy()
    action = opts.pop("action")
    if action == "doctor":
        return _doctor()
    if action == "evaluate-coco":
        from .detectors.field.v04.coco import evaluate

        model = load_model("field", device=args.device, checkpoint=args.checkpoint)
        return evaluate(model.adapter, args.root, args.output, args.batch_size)
    device, weights = opts.pop("device"), opts.pop("weights")
    checkpoint, adapter = opts.pop("checkpoint", None), opts.pop("adapter")
    if action == "classes" and adapter == "rfdetr" and weights is None:
        categories = COCO
        if checkpoint:
            from .detectors.rfdetr import checkpoint_categories

            categories = checkpoint_categories(checkpoint)
        return [asdict(c) for c in categories]
    model = load_model(adapter, device=device, weights=weights, checkpoint=checkpoint)
    if action == "classes":
        return [asdict(c) for c in model.categories]
    if action == "train":
        run = model.train(**opts)
        return {"checkpoint": str(run.checkpoint), "report": str(run.report)}
    opts.pop("json")
    if action == "predict":
        for name in ("overlay", "coco", "image_id"):
            opts.pop(name)
        return model.predict(**opts)
    return model.evaluate(**opts)


def _export(args, outputs):
    # Preflight every target before model loading. Publish structured results
    # first so an image decode, render or encoding failure cannot discard them.
    stdout = sys.stdout
    with redirect_stdout(sys.stderr), stage_outputs(overlay=outputs["overlay"]) as preview:
        with stage_outputs(json=outputs["json"], coco=outputs["coco"]) as staged:
            result = _run(args)
            data = result.to_dict() if args.action == "predict" else result
            if "json" in staged:
                encode_json(staged["json"], data)
                data = {"json": str(outputs["json"])}
            if "coco" in staged:
                encode_json(staged["coco"], result.coco_results(args.image_id))
            # ASCII escapes are valid JSON even on a non-UTF-8 terminal.
            body = json.dumps(data, indent=2, allow_nan=False)
        print(body, file=stdout, flush=True)
        if preview:
            result.render_overlay().save(preview["overlay"], quality=95)


def main():
    parser = _parser()
    args = parser.parse_args()
    outputs = {key: getattr(args, key, None) for key in ("json", "coco", "overlay")}
    inputs = [getattr(args, key, None) for key in ("weights", "checkpoint", "image")]
    if args.action == "train" and args.checkpoint and args.adapter in ("rfdetr", "detail"):
        parser.error("This adapter does not support training from --checkpoint")
    if args.action == "predict" and args.coco and args.image_id is None:
        parser.error("--coco requires --image-id")
    if args.action == "predict" and args.image_id is not None and not args.coco:
        parser.error("--image-id requires --coco")
    if any(outputs[key] == Path("-") for key in ("overlay", "coco")):
        parser.error("Use a filename for --overlay and --coco. Only --json supports stdout (-).")
    if getattr(args, "mode", None) == "whole" and (args.tile_size is not None or args.overlap is not None):
        parser.error("--tile-size and --overlap do not apply to --mode whole")
    try:
        try:
            validate_paths(inputs, outputs.values())
        except ValueError as exc:
            parser.error(str(exc))
        if args.action == "evaluate" and args.json:
            root = args.dataset.expanduser().resolve()
            ancestors = args.json.expanduser().resolve().parents
            if any(aliases(parent, root / split) for parent in ancestors for split in ("train", "valid")):
                parser.error("Write evaluation results outside the dataset splits")
        with _termination_signals():
            _export(args, outputs)
    except KeyboardInterrupt:
        parser.exit(130, f"{parser.prog}: Interrupted\n")
    except ImportError as exc:
        if args.action == "evaluate-coco":
            parser.exit(1, f"{parser.prog}: {exc}. Install with python -m pip install -e '.[field,coco]'\n")
        adapter = getattr(args, "adapter", None)
        if adapter not in ("rfdetr", "detail", "spatial", "field"):
            parser.exit(1, f"{parser.prog}: {exc}\n")
        extra = "train" if adapter == "rfdetr" and args.action == "train" else adapter
        if extra == "spatial":
            extra = "detail"
        parser.exit(1, f"{parser.prog}: {exc}. From the source checkout run python -m pip install -e '.[{extra}]'\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
