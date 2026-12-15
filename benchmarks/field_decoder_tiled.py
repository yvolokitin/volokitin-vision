"""VV Field experimental 4K/8K inference with one overview and overlapping details.

The detector processes one compact 640 input per view. This is separate from
the single-view COCO benchmark. Input window coordinates are original pixels.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from tools.night09 import sha
from volokitin_vision import Model
from volokitin_vision.detectors import Prediction
from volokitin_vision.export import encode_json, write_json
from volokitin_vision.export.files import stage_outputs
from volokitin_vision.tiling import grid, nms

from . import field_decoder as decoder
from . import field_decoder_bundle as bundle
from . import field_decoder_data as data
from .field_resize import CORE

OVERLAP = 256
MARGIN = 4
MAX_SIDE = OVERLAP - 2 * MARGIN
SCORE = 0.25
IOU = 0.5
MAX_BATCH = 8
OVERLAPS = {CORE: OVERLAP, 448: 192}


def detail_box(det, bounds, max_side=MAX_SIDE):
    """Keep local observations with room to see both edges inside at least one tile."""
    x, y, right, bottom = det.xyxy
    if max(right - x, bottom - y) > max_side:
        return False
    return all(
        border == boundary or abs(edge - border) >= MARGIN
        for edge, border, boundary in zip(det.xyxy, det.window, bounds, strict=True)
    )


class Views:
    """One per prediction. The overview establishes the exterior frame boundaries."""

    def __init__(self, detail_size=CORE):
        if type(detail_size) is not int or detail_size not in OVERLAPS:
            raise ValueError("Expected detail size 448 or 640")
        self.detail_size = detail_size
        self.overlap = OVERLAPS[detail_size]
        self.max_side = self.overlap - 2 * MARGIN

    def __call__(self, image):
        self.bounds = (0, 0, *image.size)
        if max(image.size) <= CORE:
            return [self.bounds]
        return [self.bounds, *grid(*image.size, self.detail_size, self.overlap)]

    def merge(self, detections, threshold):
        self.overview = [d for d in detections if d.tile_id == 0]
        local = [d for d in detections if d.tile_id != 0]
        self.details = [d for d in local if detail_box(d, self.bounds, self.max_side)]
        if max(self.bounds) <= CORE:
            return self.overview
        return nms([*self.overview, *self.details], threshold)


class Adapter:
    """Run compact 640 views in order, preserving each view's source dimensions."""

    backend = "VV Field decoder"
    version = "overview-detail/1"
    default_input_size = CORE

    def __init__(self, model, digest):
        self.model = model
        self.device = model.parent.device
        self.categories = model.parent.categories
        self.weights_sha256 = digest

    def synchronize(self):
        self.model.synchronize()

    @torch.inference_mode()
    def predict_batch(self, images, score, *, input_size=None):
        if not 1 <= len(images) <= MAX_BATCH or input_size not in (CORE, None):
            raise ValueError("Expected 1 to 8 compact 640 views")
        if len(images) == 1:
            detections = [self.model.predict_frame(images[0], score)]
        else:
            sizes = [image.size for image in images]
            frames = [data.rgb_tensor(image) for image in images]
            info, visual = data.extract(self.model.parent, sizes, frames)
            rows = torch.from_numpy(info)
            outputs = self.model.head(rows, torch.from_numpy(visual).float())
            boxes = decoder.results(rows, outputs, sizes, self.model.mode)
            detections = [frame[frame[:, 5] > score] for frame in boxes]
        return [
            [Prediction(int(c), s, (x, y, r, b)) for x, y, r, b, c, s in frame.tolist()]
            for frame in detections
        ]


def predict(
    model,
    image,
    *,
    classes=None,
    score=SCORE,
    checkpoint_sha256=None,
    batch_size=1,
    detail_size=CORE,
):
    """Return a standard Result, retaining provenance for overview and local boxes."""
    if type(batch_size) is not int or not 1 <= batch_size <= MAX_BATCH:
        raise ValueError("batch_size must be an integer from 1 to 8")
    views = Views(detail_size)
    detector = Model(Adapter(model, checkpoint_sha256))
    result = detector.predict(
        image,
        classes=classes,
        mode="tiled",
        planner=views,
        merger=views.merge,
        batch_size=batch_size,
        score=score,
        iou=IOU,
    )
    result.stats.update(
        mode="overview-detail",
        batch_size=batch_size,
        decoder_kind=model.kind,
        decoder_mode=model.mode,
        parameters=model.params,
        overview_tile_id=0,
        tiles=len(result.stats["windows"]) - 1,
        detail_size=detail_size,
        overlap=views.overlap,
        margin=MARGIN,
        max_detail_side=views.max_side,
        overview_candidates=len(views.overview),
        local_candidates=len(result.candidates) - len(views.overview),
        eligible_local=len(views.details),
        selected_local=sum(d.tile_id != 0 for d in result.detections),
    )
    return result


def run(
    checkpoint,
    image,
    output,
    device,
    classes=None,
    score=SCORE,
    batch_size=1,
    detail_size=CORE,
):
    """Measure one photo including its first model pass, with no warm-up."""
    if output.exists() or output.is_symlink():
        raise FileExistsError("Use a new benchmark directory")
    digest = sha(checkpoint)
    start = time.perf_counter()
    model = bundle.load(checkpoint, device)
    model.synchronize()
    loaded = time.perf_counter()
    result = predict(
        model,
        image,
        classes=classes,
        score=score,
        checkpoint_sha256=digest,
        detail_size=detail_size,
        batch_size=batch_size,
    )
    output.mkdir(parents=True, exist_ok=False)
    with stage_outputs(
        json=output / "predictions.json", overlay=output / "overlay.jpg"
    ) as staged:
        encode_json(staged["json"], result.to_dict())
        result.render_overlay().save(staged["overlay"], quality=95)
    elapsed = time.perf_counter() - loaded
    if sha(checkpoint) != digest:
        raise ValueError("Checkpoint changed during prediction")
    report = {
        "image_sha256": sha(image),
        "weights_sha256": digest,
        "device": result.device,
        "threads": torch.get_num_threads(),
        "size": [result.width, result.height],
        "score_exclusive": score,
        "classes": classes,
        "tiles": result.stats["tiles"],
        "views": len(result.stats["windows"]),
        "batch_size": batch_size,
        "detail_size": detail_size,
        "calls": result.stats["calls"],
        "detections": len(result.detections),
        "people": sum(d.name == "person" for d in result.detections),
        "selected_local": result.stats["selected_local"],
        "model_load_ms": (loaded - start) * 1000,
        "rgb_to_boxes_ms": result.stats["timings_ms"]["total"],
        "read_to_saved_ms": elapsed * 1000,
    }
    write_json(output / "summary.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "image", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--classes", nargs="+")
    parser.add_argument("--score", type=float, default=SCORE)
    parser.add_argument(
        "--batch-size", type=int, default=1, choices=range(1, MAX_BATCH + 1)
    )
    parser.add_argument(
        "--detail-size", choices=tuple(OVERLAPS), type=int, default=CORE
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    print(json.dumps(run(**vars(args)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
