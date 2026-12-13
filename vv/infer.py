"""Run the Songdo adaptive detector on a single unlabelled 4K image."""
import argparse
import json
import os
from pathlib import Path

from PIL import Image

from .compare import predict
from .dynamic import Policy, choose_crops, supported
from .paths import DATA
from .prepare import windows
from .revisit import residual, revisit
from .seams import filter_seams
from .selector import heatmap, load_weights
from .train import _name


GRID, STRIDE, THRESHOLD = 1024, 832, .25
SUPPORT = dict(floor=.15, min_heat=.05)


def device_sync(device):
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    return {"cpu": lambda: None, "cuda": torch.cuda.synchronize, "mps": torch.mps.synchronize}[device]


def detect(model, image, selector, policy=Policy(), support=SUPPORT, *, grid=False, retry=False):
    """Return predictions, first-pass side and origins, total calls and extra (x, y, side)."""
    if retry and (grid or not support):
        raise ValueError("Revisiting requires adaptive detection with selector support")
    heat = heatmap(selector, image) if selector is not None else None
    if grid:
        side = GRID
        origins = windows(*image.size, side, STRIDE)
    else:
        if heat is None:
            raise ValueError("Adaptive detection needs a selector")
        side, origins = choose_crops(heat, *image.size, policy)
    floor = support["floor"] if heat is not None and support else THRESHOLD
    preds, calls = predict(model, image, 3, floor, side, origins=origins)
    preds = filter_seams(preds, origins, side, *image.size)
    if heat is not None and support:
        preds = supported(preds, heat, *image.size, THRESHOLD, support["min_heat"])
    extra = []
    if retry:
        remaining = residual(heat, *image.size, origins, side, preds)
        if remaining is not None:
            preds, extra = revisit(model, image, heat, remaining, preds, THRESHOLD, support)
    return preds, side, origins, calls + len(extra), extra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--selector", type=_name, required=True)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON file")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--revisit", action="store_true", help="Experimental second pass on conflicting dense regions")
    mode.add_argument("--strict", action="store_true", help="Only keep RF-DETR scores above 0.25")
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Choose a new file. Cannot use {args.output}")
    with Image.open(args.image) as im:
        if sorted(im.size) != [2160, 3840]:
            parser.error("Expected a 3840 × 2160 or 2160 × 3840 frame")
        image = im.convert("RGB")
    device_sync(args.device)
    from rfdetr import RFDETRSmall
    net = load_weights(DATA / "runs" / args.selector / "selector.pt")
    support = None if args.strict else SUPPORT
    preds, tile, origins, calls, extra = detect(RFDETRSmall(device=args.device), image, net,
                                               support=support, retry=args.revisit)
    output = dict(file_name=args.image.name, width=image.width, height=image.height, selector=args.selector,
                  tile=tile, origins=origins, revisit=args.revisit, extra_xy_side=extra,
                  calls=calls, threshold=THRESHOLD, support=support, xyxy_score=preds.tolist())
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(output, file, indent=2, allow_nan=False)
    print(f"{len(preds)} car detections in {calls} windows. {args.output}")


if __name__ == "__main__":
    main()
