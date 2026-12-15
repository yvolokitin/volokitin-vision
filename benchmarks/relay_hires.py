"""Optional adapter for a separately supplied, local non-commercial Relay bundle."""

from __future__ import annotations

import numpy as np
from PIL import Image

from volokitin_vision.detectors import Category, Prediction

from .query_source import IDS, VOCAB, detections


class RelayAdapter:
    """Plug the local model into the same window and seam logic as other detectors."""

    version = "relay-research-1"
    default_input_size = 640
    categories = tuple(Category(c, name, i) for i, (c, name) in enumerate(VOCAB))

    def __init__(self, variant="R3", device="cpu", *, implementation=None):
        if variant not in ("R3", "R4") or device not in ("cpu", "mps", "cuda"):
            raise ValueError("Expected R3 or R4 and an explicit device")
        if implementation is None:
            import vv_relay_local as implementation
        if list(implementation.IDS) != IDS:
            raise ValueError("Incompatible COCO category order")
        self.device = device
        self.backend = f"VV Relay {variant}"
        self.net = implementation.open_detector(variant, device)
        self.weights_sha256 = implementation.HASHES[variant]
        self.normalize = implementation.norm

    def synchronize(self):
        import torch

        if self.device == "mps":
            torch.mps.synchronize()
        if self.device == "cuda":
            torch.cuda.synchronize()

    def predict_batch(self, images, score, *, input_size=None):
        import torch

        if input_size not in (None, 640):
            raise ValueError("Relay is calibrated for 640 pixels")
        if not images:
            return []
        pixels = [
            np.asarray(im.convert("RGB").resize((640, 640), Image.Resampling.BILINEAR))
            for im in images
        ]
        with torch.inference_mode():
            logits, boxes = self.net(self.normalize(pixels, self.device))
            batches = []
            for im, z, b in zip(images, logits.cpu(), boxes.cpu(), strict=True):
                items = []
                for row in detections(0, im.size, z, b):
                    if row["score"] > score:
                        x, y, w, h = row["bbox"]
                        items.append(
                            Prediction(
                                IDS.index(row["category_id"]),
                                row["score"],
                                (x, y, x + w, y + h),
                            )
                        )
                batches.append(items)
        return batches


def main():
    import argparse
    from pathlib import Path

    import torch

    from volokitin_vision import Model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", choices=("R3", "R4"), default="R3")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument(
        "--mode", choices=("whole", "tiled", "context"), default="context"
    )
    parser.add_argument("--score", type=float, default=0.25)
    parser.add_argument("--classes", nargs="+")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Fresh directory for JSON and overlay",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a fresh output directory")
    torch.set_num_threads(3)
    model = Model(RelayAdapter(args.model, args.device))
    result = model.predict(
        args.image, classes=args.classes, score=args.score, mode=args.mode, batch_size=6
    )
    args.output.mkdir(parents=True, exist_ok=False)
    result.save_json(args.output / "predictions.json")
    result.save_overlay(args.output / "overlay.jpg")
    print(f"{len(result.detections)} detections in {args.output}")


if __name__ == "__main__":
    main()
