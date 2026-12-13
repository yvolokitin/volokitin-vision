"""Volokitin Vision command line. Model dependencies are loaded on demand."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
from importlib.metadata import PackageNotFoundError, version

from . import VVHiResSmall
from .export import write_json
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
    parser = argparse.ArgumentParser(prog="vv", description="High-resolution detection with RF-DETR Small")
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("doctor", help="Show environment and available accelerators")
    for action, description in (
        ("classes", "List dataset IDs, names and detection head indices"),
        ("train", "Fine-tune a new head and decoder on COCO train/valid"),
        ("predict", "Detect in one image"),
        ("evaluate", "Score merged boxes on full validation frames"),
    ):
        sub = subs.add_parser(action, help=description)
        sub.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
        group = sub.add_mutually_exclusive_group()
        group.add_argument("--weights", type=Path, help="Local RF-DETR Small COCO weights")
        if action != "train":
            group.add_argument("--checkpoint", type=Path, help="Standalone VV model.pt from vv train")
        if action == "classes":
            continue
        sub.add_argument("--tile-size", type=int, default=1024)
        sub.add_argument("--overlap", type=int, default=192, help="Minimum overlap in source pixels")
        sub.add_argument("--batch-size", type=int, default=2 if action == "train" else 4)
        if action in ("train", "evaluate"):
            sub.add_argument("--dataset", type=Path, required=True)
        if action == "train":
            sub.add_argument("--epochs", type=int, default=1)
            sub.add_argument("--output-dir", type=Path, required=True, help="A new directory")
            sub.add_argument("--lr", type=float, default=0.0001)
            sub.add_argument("--seed", type=int, default=42)
            continue
        sub.add_argument("--mode", choices=["whole", "tiled"], default="tiled")
        sub.add_argument("--score", type=float, default=0.25, help="Keep scores strictly above this value")
        sub.add_argument("--iou", type=float, default=0.5, help="Same-class NMS IoU")
        sub.add_argument("--input-size", type=int, default=512, help="Detector input side, multiple of 32")
        sub.add_argument("--json", type=Path, help="Output file, default stdout")
        if action == "predict":
            sub.add_argument("image", type=Path)
            sub.add_argument("--classes", nargs="+", help="Space-separated class names, quote multi-word names")
            sub.add_argument("--overlay", type=Path)
            sub.add_argument("--coco", type=Path)
            sub.add_argument("--image-id", type=int, help="Required for --coco")
        else:
            sub.add_argument("--match-iou", type=float, default=0.5, help="Minimum IoU for an evaluation match")
    return parser


def _run(args):
    opts = vars(args).copy()
    action = opts.pop("action")
    if action == "doctor":
        return _doctor()
    device, weights = opts.pop("device"), opts.pop("weights")
    checkpoint = opts.pop("checkpoint", None)
    if action == "classes" and weights is None:
        categories = COCO
        if checkpoint:
            import torch
            from .detectors.rfdetr import validate_checkpoint

            categories = validate_checkpoint(torch.load(checkpoint, map_location="meta", weights_only=True))
        return [asdict(c) for c in categories]
    if checkpoint:
        model = VVHiResSmall.from_checkpoint(checkpoint, device=device)
    else:
        model = VVHiResSmall(device=device, weights=weights)
    if action == "classes":
        return [asdict(c) for c in model.categories]
    if action == "train":
        run = model.train(**opts)
        return {"checkpoint": str(run.checkpoint), "report": str(run.report)}
    path = opts.pop("json")
    if action == "predict":
        overlay, coco, image_id = opts.pop("overlay"), opts.pop("coco"), opts.pop("image_id")
        result = model.predict(**opts)
        if overlay:
            result.save_overlay(overlay)
        if coco:
            result.save_coco(coco, image_id)
        data = result.to_dict()
    else:
        data = model.evaluate(**opts)
    if path:
        write_json(path, data)
        return {"json": str(path)}
    return data


def main():
    parser = _parser()
    args = parser.parse_args()
    if args.action == "predict":
        if args.coco and args.image_id is None:
            parser.error("--coco requires --image-id")
    if args.action in ("predict", "evaluate"):
        outputs = [getattr(args, key, None) for key in ("overlay", "json", "coco")]
        inputs = [getattr(args, key, None) for key in ("weights", "checkpoint", "image")]
        paths = [p.expanduser().resolve() for p in inputs + outputs if p]
        if len(set(paths)) != len(paths):
            parser.error("Choose distinct image, model and output paths")
        if args.action == "evaluate" and args.json:
            root = args.dataset.expanduser().resolve()
            if any(args.json.resolve().is_relative_to(root / split) for split in ("train", "valid")):
                parser.error("Write evaluation results outside the dataset splits")
    try:
        print(json.dumps(_run(args), indent=2, ensure_ascii=False))
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
