"""Volokitin Vision command line. Model dependencies are loaded on demand."""
import argparse
import json
import platform
import signal
import sys
import threading
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from . import __version__, load_model
from .detectors.rfdetr.classes import COCO
from .export import encode_json
from .export.files import aliases, stage_outputs, validate_paths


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


def _install_hint(extra):
    """The package installs from release files or a checkout, so name both routes."""
    return (
        f"Install the '{extra}' extra. With a wheel run "
        f'python -m pip install "WHEEL_FILE[{extra}]". '
        f"In a source checkout run python -m pip install -e '.[{extra}]'."
    )


def _parser():
    parser = argparse.ArgumentParser(
        prog="volokitin-vision",
        description="Object detection, evaluation and fine-tuning. Use COMMAND --help for options.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""To use VV Field, supply --adapter field --checkpoint VV-Field-v0.5.0.pt
or another Field file. The default adapter is rfdetr. The evaluate-coco
command selects Field.

From a source checkout
  python -m tools.research --help   check, find, show (docs/agent-guide.md)
  python -m tools.ptl --help        run, status, stop (docs/ptl-windows.md)
  python -m tools.ptl run --help    CPU geometry, timing and paired photo tests
  PTL.cmd help                      Windows 11 launcher, from the checkout root
  See docs/commands.md for examples and docs/toolbox.md for research tools.""",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser(
        "doctor", help="Show versions and accelerator availability",
        description="Print Python, system and package versions as JSON. With PyTorch installed, "
                    "also report CUDA and MPS availability. This check runs no model.",
    )
    device_help = "Default auto tries CUDA, MPS, then CPU"
    coco = subs.add_parser(
        "evaluate-coco", allow_abbrev=False,
        help="Evaluate VV Field v0.4.0/v0.5.0/v0.6.0 or E60 on COCO val2017",
        description="Measure box AP and AR on the 0-100 scale with pycocotools. "
                    "Use original val2017 files and a COCO-80 Field checkpoint.",
    )
    coco.add_argument("--checkpoint", "--weights", required=True, type=Path,
                      help="Trusted local Field v0.4.0/v0.5.0/v0.6.0 or E60 file")
    coco.add_argument("--root", required=True, type=Path,
                      help="COCO root with val2017/ and annotations/instances_val2017.json")
    coco.add_argument("--output", required=True, type=Path, help="New directory for report.json and predictions.jsonl")
    coco.add_argument("--batch-size", type=int, default=8, choices=range(1, 9),
                      help="Images per batch (default %(default)s)")
    coco.add_argument("--device", default="auto", choices=["auto", "mps", "cpu", "cuda"], help=device_help)
    for action, summary, description in (
        ("classes", "List category IDs, names and head indices",
         ("With no arguments, print the built-in RF-DETR COCO-80 table without loading weights. "
         "For Field use --adapter field --checkpoint with your Field file.")),
        ("train", "Train on local COCO-format train/valid splits",
         ("Write model.pt, config.json and report.json to a new directory. "
         "Field v0.4.0/v0.5.0/v0.6.0 updates the detection heads on whole images. Omit crop settings. "
         "The E60 preview supports inference only.")),
        ("predict", "Detect objects in one image",
         ("Return JSON in original upright image coordinates. For Field v0.4.0/v0.5.0/v0.6.0 use whole or tiled mode. "
         "E60 accepts whole mode only. Use fresh filenames for all exports.")),
        ("evaluate", "Score full validation images on a local dataset",
         ("Check train/valid splits and score valid images. Use --ap for additional ranked metrics "
         "on the 0-1 scale. Write results outside both splits.")),
    ):
        sub = subs.add_parser(action, help=summary, description=description, allow_abbrev=False)
        sub.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto", help=device_help)
        sub.add_argument("--adapter", default="rfdetr",
                         help="rfdetr (default), field, detail, spatial or an installed detector plugin")
        group = sub.add_mutually_exclusive_group()
        group.add_argument("--weights", type=Path, help="Trusted local weights accepted by the adapter")
        group.add_argument("--checkpoint", type=Path,
                           help="Initial Field or Spatial model with a fresh optimizer" if action == "train"
                           else "Trusted local checkpoint, e.g. VV-Field-v0.5.0.pt for --adapter field")
        if action == "classes":
            continue
        sub.add_argument("--tile-size", type=int, default=1024 if action == "train" else None,
                         help="Training crop side in pixels (default %(default)s)" if action == "train"
                         else "Source crop side in pixels (Field v0.4.0/v0.5.0/v0.6.0 tiled mode uses 640 or 448)")
        sub.add_argument("--overlap", type=int, default=192 if action == "train" else None,
                         help="Minimum overlap in source pixels (default %(default)s)" if action == "train"
                         else "Minimum overlap in source pixels (Field v0.4.0/v0.5.0/v0.6.0 uses 256 at 640 or 192 at 448)")
        sub.add_argument("--batch-size", type=int, default=2 if action == "train" else 4,
                         help="Training batch (default %(default)s)" if action == "train"
                         else "Windows per batch (default %(default)s, Field v0.4.0/v0.5.0/v0.6.0 and E60 allow 1-8)")
        sub.add_argument("--input-size", type=int,
                         help="Network input side in pixels where supported (Field v0.4.0/v0.5.0/v0.6.0 and E60 use 640)")
        if action in ("train", "evaluate"):
            sub.add_argument("--require-groups", action="store_true", help="Require a common group key on every frame")
            sub.add_argument("--dataset", type=Path, required=True,
                             help="Root with train/ and valid/, each containing _annotations.coco.json")
        if action == "train":
            sub.add_argument("--min-side", type=float, default=1.0,
                             help="Minimum clipped box side in crop pixels (default %(default)s)")
            sub.add_argument("--min-visibility", type=float, default=0.25,
                             help="Minimum fraction of a box visible in a crop (default %(default)s)")
            sub.add_argument("--epochs", type=int, default=1, help="Training epochs (default %(default)s)")
            sub.add_argument("--output-dir", type=Path, required=True, help="New directory for the training run")
            sub.add_argument("--lr", type=float, help="Learning rate (VV Field v0.4.0/v0.5.0/v0.6.0 defaults to 0.0003, others to 0.0001)")
            sub.add_argument("--seed", type=int, default=42, help="Training seed (default %(default)s)")
            continue
        sub.add_argument("--mode", choices=["whole", "tiled", "context", "native"],
                         help="VV Field v0.4.0/v0.5.0/v0.6.0 and E60 default to whole, earlier releases to native. RF-DETR defaults to tiled.")
        sub.add_argument("--score", type=float,
                         help="Exclusive operating threshold (default 0.283 for Field v0.6.0, otherwise 0.25). "
                              "AP always uses scores above zero.")
        sub.add_argument("--iou", type=float, help="Merge IoU (default 0.5, VV Field v0.4.0/v0.5.0/v0.6.0 and E60 use fixed 0.55 in whole mode)")
        sub.add_argument("--json", type=lambda s: None if s == "-" else Path(s),
                         help="Output file, or - for stdout (default)")
        if action == "predict":
            sub.add_argument("image", type=Path, help="Path to one 8-bit image")
            sub.add_argument("--classes", nargs="+", help="Space-separated class names, quote multi-word names")
            sub.add_argument("--overlay", type=Path, help="New image file with annotated detections")
            sub.add_argument("--coco", type=Path, help="New COCO results file, requires --image-id")
            sub.add_argument("--image-id", type=int, help="Required for --coco")
        else:
            sub.add_argument("--ap", action="store_true", help="Compute full-frame AP and pixel-size strata")
            sub.add_argument("--max-detections", type=int, default=500,
                             help="Post-merge AP limit per frame across classes (default %(default)s)")
            sub.add_argument("--match-iou", type=float, default=0.5,
                             help="Minimum IoU for operating-point matches (default %(default)s)")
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
            parser.exit(1, f"{parser.prog}: {exc}. {_install_hint('field,coco')}\n")
        adapter = getattr(args, "adapter", None)
        if adapter not in ("rfdetr", "detail", "spatial", "field"):
            parser.exit(1, f"{parser.prog}: {exc}\n")
        extra = "train" if adapter == "rfdetr" and args.action == "train" else adapter
        if extra == "spatial":
            extra = "detail"
        hint = _install_hint(extra)
        # The default adapter is RF-DETR. A local file usually means Field was intended.
        if adapter == "rfdetr" and (getattr(args, "weights", None) or getattr(args, "checkpoint", None)):
            hint += " For a VV Field checkpoint add --adapter field."
        parser.exit(1, f"{parser.prog}: {exc}. {hint}\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
