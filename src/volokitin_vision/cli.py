"""Volokitin Vision command line. Model dependencies are loaded on demand."""
import argparse
from contextlib import redirect_stdout
import sys
from dataclasses import asdict
import json
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version

from . import __version__, load_model
from .export import encode_json
from .export.files import aliases, stage_outputs, validate_paths
from .detectors.rfdetr.classes import COCO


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
    for action, description in (
        ("classes", "List dataset IDs, names and detection head indices"),
        ("train", "Train an adapter on COCO train/valid"),
        ("predict", "Detect in one image"),
        ("evaluate", "Score merged boxes on full validation frames"),
    ):
        sub = subs.add_parser(action, help=description)
        sub.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
        sub.add_argument("--adapter", default="rfdetr", help="rfdetr, detail, spatial or an installed detector plugin")
        group = sub.add_mutually_exclusive_group()
        group.add_argument("--weights", type=Path, help="Local RF-DETR Small COCO weights")
        group.add_argument("--checkpoint", type=Path,
                           help="Initial VV Spatial model.pt" if action == "train" else "Standalone model.pt")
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
            sub.add_argument("--lr", type=float, default=0.0001)
            sub.add_argument("--seed", type=int, default=42)
            continue
        sub.add_argument("--mode", choices=["whole", "tiled", "context", "native"],
                         help="RF-DETR defaults to tiled. Context adds a full-frame seam check. Frame detectors use native.")
        sub.add_argument("--score", type=float, help="Exclusive threshold (0.25, or 0 for --ap)")
        sub.add_argument("--iou", type=float, default=0.5, help="Window NMS IoU (native adapters merge internally)")
        sub.add_argument("--json", type=Path, help="Output file, default stdout")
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


def _run(args, staged):
    opts = vars(args).copy()
    action = opts.pop("action")
    if action == "doctor":
        return _doctor()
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
    path = opts.pop("json")
    if opts["score"] is None:
        opts["score"] = 0.0 if opts.get("ap") else 0.25
    if action == "predict":
        overlay, coco, image_id = opts.pop("overlay"), opts.pop("coco"), opts.pop("image_id")
        result = model.predict(**opts)
        data = result.to_dict()
    else:
        data = model.evaluate(**opts)
    if path:
        encode_json(staged["json"], data)
    if action == "predict":
        if coco:
            encode_json(staged["coco"], result.coco_results(image_id))
        if overlay:
            result.render_overlay().save(staged["overlay"], quality=95)
    return {"json": str(path)} if path else data


def main():
    parser = _parser()
    args = parser.parse_args()
    outputs = {key: getattr(args, key, None) for key in ("json", "coco", "overlay")}
    inputs = [getattr(args, key, None) for key in ("weights", "checkpoint", "image")]
    if args.action == "train" and args.checkpoint and args.adapter != "spatial":
        parser.error("Training from --checkpoint requires --adapter spatial")
    if args.action == "predict" and args.coco and args.image_id is None:
        parser.error("--coco requires --image-id")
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
        # Third-party initialization can print progress and bind logging handlers.
        with redirect_stdout(sys.stderr), stage_outputs(**outputs) as staged:
            body = json.dumps(_run(args, staged), indent=2, ensure_ascii=False, allow_nan=False)
        print(body)
    except ImportError as exc:
        adapter = getattr(args, "adapter", None)
        if adapter not in ("rfdetr", "detail", "spatial"):
            parser.exit(1, f"{parser.prog}: {exc}\n")
        extra = "train" if adapter == "rfdetr" and args.action == "train" else adapter
        if extra == "spatial":
            extra = "detail"
        requirement = f"volokitin-vision[{extra}]=={__version__}" if __version__ != "source" else f".[{extra}]"
        parser.exit(1, f"{parser.prog}: {exc}. Install with python -m pip install '{requirement}'\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
