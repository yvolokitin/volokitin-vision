"""Run the experimental native adapter on one local frame."""
import argparse
from pathlib import Path

import torch

from volokitin_vision.detectors.detail import DetailDetector


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fraction", type=float, default=0.25)
    parser.add_argument("--score", type=float, default=0.5)
    args = parser.parse_args()
    torch.set_num_threads(2)
    detector = DetailDetector(args.weights, device=args.device, fraction=args.fraction)
    detector.predict(args.image, score=args.score).save_json(args.output)
