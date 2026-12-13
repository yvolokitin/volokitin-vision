"""One-frame sensitivity check. Crop placements are not independent samples."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.evaluation import match
from volokitin_vision.tiling import nms
from volokitin_vision.tiling.seams import SEAM_SCORE, seam_nms


def placements(image, truth):
    if image.size != (3840, 2160) or len(truth) != 5:
        raise ValueError("Expected UVG-VCM FloorballGame frame 1 and five person boxes")
    for x in range(0, 361, 60):
        for y in range(0, 251, 50):
            yield f"{x},{y}", image.crop((x, y, *image.size)), [
                (l-x, t-y, r-x, b-y) for l, t, r, b in truth
            ]
    composite = Image.new("RGB", (7680, 4320))
    boxes = []
    for dx in (0, 3840):
        for dy in (0, 2160):
            composite.paste(image, (dx, dy))
            boxes.extend((l+dx, t+dy, r+dx, b+dy) for l, t, r, b in truth)
    yield "composite", composite, boxes


def check(local, overview, truth):
    """Use one set of raw views to check the AP tail and the operating point."""
    methods = {"nms": nms(local, .5)}
    for mode, extra in (("tiled", []), ("context", overview)):
        methods[mode] = seam_nms(local, .5, overview=extra)
        for threshold in (.01, .25, .5):
            floor = min(SEAM_SCORE, threshold)
            direct = seam_nms([d for d in local if d.score > floor], .5, score=threshold,
                              overview=[d for d in extra if d.score > floor])
            if direct != [d for d in methods[mode] if d.score > threshold]:
                raise ValueError(f"{mode} AP sweep differs at {threshold}")
    return {name: {str(t): list(map(len, match(truth, [d for d in dets if d.score > .25], t)))
                   for t in (.5, .75)} for name, dets in methods.items()}


def run(model, image, truth, output):
    totals = {mode: {"tp": 0, "fp": 0, "fn": 0, "clean": 0} for mode in ("nms", "tiled", "context")}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "views.jsonl").open("x", encoding="utf-8") as stream:
        for index, frame, boxes in placements(image, truth):
            result = model.predict(frame, mode="context", classes=["person"], score=0.,
                                   tile_size=1024, overlap=192, input_size=512, batch_size=4)
            last = result.stats["overview_tile_id"]
            local = [d for d in result.candidates if d.tile_id != last]
            overview = [d for d in result.candidates if d.tile_id == last]
            if last is None or seam_nms(local, .5, overview=overview) != result.detections:
                raise ValueError("Cannot reproduce the context result from candidates")
            measured = check(local, overview, boxes)
            row = dict(placement=index, truth=boxes, measured=measured, stats=result.stats,
                       device=result.device, backend=result.backend, version=result.version,
                       candidates=[asdict(d) for d in result.candidates])
            print(json.dumps(row, allow_nan=False), file=stream)
            if index != "composite":
                for mode, metrics in measured.items():
                    tp, fp, fn = metrics["0.5"]
                    for key, value in zip(("tp", "fp", "fn", "clean"), (tp, fp, fn, fp == fn == 0)):
                        totals[mode][key] += value
    with (output / "views.jsonl").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    report = dict(placements=totals, composite=measured, views_sha256=digest)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.fixtures / "floorball.png") as original:
        image = original.convert("RGB")
    truth = json.loads((args.fixtures / "floorball.json").read_text(encoding="utf-8"))["boxes_xyxy"]
    model = load_model(device=args.device, weights=args.weights)
    print(json.dumps(run(model, image, truth, args.output), indent=2))
