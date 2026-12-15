"""Portable research checkpoint for one-pass COCO-sized Field image experiments."""

import argparse
import json
import time
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import torch
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors.field import decode, multi
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.detectors.rfdetr.classes import COCO
from volokitin_vision.export import write_json
from volokitin_vision.export.files import stage_outputs

from . import field51
from . import field_contour_lab as visual
from .field32_bootstrap import VAL_SHA, require
from .field32_coco import score
from .field32_speed import measure, summarize
from .field_contour import live_inputs
from .field_resize import propose

MODES = (
    "post100",
    "letterbox100",
    "compact100",
    "contour",
    "contour-scores",
    "contour-geometry",
)
FORMAT = "vv-field-candidate/1"


def _unique_fields(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "Duplicate field in checkpoint content")
    return fields


def export(parent, head, mode, output):
    require(
        mode in MODES and output.suffix == ".zip",
        "Expected registered mode and .zip path",
    )
    meta = {
        "format": FORMAT,
        "mode": mode,
        "parent": digest(parent),
        "head": digest(head),
    }
    with stage_outputs(candidate=output) as temp:
        with ZipFile(temp["candidate"], "w") as archive:
            archive.write(parent, "parent.pt")
            archive.write(head, "head.pt")
            archive.writestr("config.json", json.dumps(meta))
        load(temp["candidate"], "cpu")
    return digest(output)


def load(path, device):
    with TemporaryDirectory() as work, ZipFile(path) as archive:
        limits = {"config.json": 4096, "head.pt": 2**20, "parent.pt": 48 * 2**20}
        require(
            sorted(archive.namelist()) == sorted(limits),
            "Unexpected checkpoint contents",
        )
        for entry in archive.infolist():
            require(
                0 < entry.file_size <= limits[entry.filename], "Wrong checkpoint size"
            )
        meta = json.loads(archive.read("config.json"), object_pairs_hook=_unique_fields)
        require(
            isinstance(meta, dict)
            and set(meta) == {"format", "mode", "parent", "head"}
            and all(isinstance(value, str) for value in meta.values()),
            "Invalid checkpoint content",
        )
        require(
            meta.get("format") == FORMAT and meta.get("mode") in MODES,
            "Unsupported checkpoint",
        )
        for name in ("parent", "head"):
            file = Path(work) / f"{name}.pt"
            file.write_bytes(archive.read(file.name))
            require(digest(file) == meta[name], "Changed checkpoint content")
        adapter = load_model(
            "field", checkpoint=Path(work) / "parent.pt", device=device
        ).adapter
        require(
            tuple((c.category_id, c.name) for c in adapter.categories)
            == tuple((c.category_id, c.name) for c in COCO)
            and adapter.recipe["views"] == [[1.0, 0]]
            and adapter.recipe["quality"] == 1.0,
            "Expected a single COCO-80 view",
        )
        module = visual if meta["mode"].startswith("contour") else field51
        if module is visual:
            require(
                adapter.architecture == multi.WIDE_FORMAT,
                "Contour requires the four-level Wide architecture",
            )
        head = module.restore(Path(work) / "head.pt", meta["parent"], adapter.recipe)
    return Candidate(adapter, head, meta)


class Candidate:
    def __init__(self, adapter, head, meta):
        self.parent, self.head, self.meta = adapter, head, meta
        self.ids = [c.category_id for c in adapter.categories]
        self.params = sum(
            v.numel() for module in (adapter.net, head) for v in module.parameters()
        )

    def synchronize(self):
        self.parent.synchronize()

    @torch.inference_mode()
    def predict_frame(self, image, threshold=0.0):
        require(
            max(image.size) <= 640 and image.mode == "RGB",
            "Expected a COCO-sized RGB image up to 640 pixels",
        )
        a = self.parent
        mode = self.meta["mode"]
        if mode.startswith("contour"):
            d, x, p, l, _ = live_inputs(a, image)
            result = visual.refine(self.head, d, x, p, l, image.size)[
                mode.partition("-")[2] or "joint"
            ]
        else:
            rows = (
                propose(a, image, mode.removesuffix("100"))
                if mode in ("letterbox100", "compact100")
                else decode.proposals(a.net, image)
            )
            d, x = field51.prepare(rows, image.size, a.recipe)
            result = field51.rerank(self.head, d[:100], x[:100])
        return result[result[:, 5] > threshold]


def evaluate(model, args):
    from pycocotools.coco import COCO as Dataset

    labels = args.root / "annotations/instances_val2017.json"
    require(digest(labels) == VAL_SHA, "Expected original COCO validation annotations")
    gt = Dataset(str(labels))
    args.output.mkdir(parents=True, exist_ok=False)
    stream = args.output / "predictions.jsonl"
    count = 0

    def forward(module, inp, out):
        nonlocal count
        count += 1

    handle = model.parent.net.register_forward_hook(forward)
    try:
        with stream.open("x") as f:
            for index, key in enumerate(sorted(gt.imgs), 1):
                with Image.open(args.root / "val2017" / f"{key:012d}.jpg") as im:
                    rgb = im.convert("RGB")
                require(
                    rgb.size == (gt.imgs[key]["width"], gt.imgs[key]["height"]),
                    "Image dimensions changed",
                )
                boxes = model.predict_frame(rgb)
                require(count == index, "Expected one forward per image")
                print(
                    json.dumps(
                        {"id": key, "rows": field51.coco_rows(key, boxes, model.ids)},
                        allow_nan=False,
                    ),
                    file=f,
                )
                if index % 250 == 0:
                    print(index, flush=True)
    finally:
        handle.remove()
    require(count == 5000, "Incomplete COCO cohort")
    if args.expected:
        require(
            digest(stream) == digest(args.expected),
            "Live predictions differ from cache",
        )
    with stream.open() as f:
        rows = [r for line in f for r in json.loads(line)["rows"]]
    by_class = []
    metrics = score(gt, rows, None, breakdown=by_class)
    write_json(
        args.output / "report.json",
        {
            "category": "COCO-80",
            "maxDets": 100,
            "frames": count,
            "forward_calls": count,
            "device": args.device,
            "parameters": model.params,
            "labels_sha256": VAL_SHA,
            "predictions_sha256": digest(stream),
            "checkpoint_sha256": digest(args.checkpoint),
            "candidate": model.meta,
            "recipe": model.parent.recipe,
            "metrics": metrics,
            "by_category": by_class,
        },
    )
    print(metrics, flush=True)


@torch.inference_mode()
def compare(model, second, paths):
    """Measure three loaded predictors in counterbalanced order on the same RGB frames."""
    require(
        model.meta["parent"] == second.meta["parent"]
        and model.meta["mode"] != second.meta["mode"],
        "Expected two distinct candidates with the same parent",
    )
    a = model.parent

    def parent(rgb, score):
        boxes = decode.infer(a.net, rgb, a.recipe)[:100]
        return boxes[boxes[:, 5] > score]

    methods = {
        "parent": parent,
        model.meta["mode"]: model.predict_frame,
        second.meta["mode"]: second.predict_frame,
    }
    orders = list(permutations(methods))
    values = {k: [] for k in methods}
    observations = []
    for repeat in range(2):
        for i, path in enumerate(paths[:4] + paths):
            with Image.open(path) as image:
                rgb = image.convert("RGB")
            order = orders[i % len(orders)]
            for name in order if repeat == 0 else reversed(order):
                a.synchronize()
                start = time.perf_counter()
                result = methods[name](rgb, 0.25)
                a.synchronize()
                elapsed = time.perf_counter() - start
                if i >= 4:
                    values[name].append(elapsed)
                    observations.append(
                        {
                            "repeat": repeat,
                            "image": path.name,
                            "model": name,
                            "seconds": elapsed,
                            "count": len(result),
                        }
                    )
    return {
        "parent_sha256": model.meta["parent"],
        "candidates": [model.meta, second.meta],
        "torch": torch.__version__,
        "warmup_per_repeat": 4,
        "repeats": 2,
        "score": 0.25,
        "summary": {k: summarize(v) for k, v in values.items()},
        "rows": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    sub = subs.add_parser("export")
    for name in ("parent", "head", "output"):
        sub.add_argument("--" + name, type=Path, required=True)
    sub.add_argument("--mode", choices=MODES, required=True)
    for name in ("predict", "evaluate", "time"):
        sub = subs.add_parser(name)
        sub.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
        sub.add_argument("--checkpoint", type=Path, required=True)
        if name == "predict":
            sub.add_argument("--image", type=Path, required=True)
            sub.add_argument("--image-id", type=int, default=1)
        else:
            sub.add_argument("--root", type=Path, required=True)
            sub.add_argument("--output", type=Path, required=True)
            if name == "evaluate":
                sub.add_argument("--expected", type=Path)
            else:
                sub.add_argument("--compare", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "export":
        print(export(args.parent, args.head, args.mode, args.output))
        return
    model = load(args.checkpoint, args.device)
    if args.action == "evaluate":
        evaluate(model, args)
    elif args.action == "predict":
        with Image.open(args.image) as im:
            print(
                json.dumps(
                    field51.coco_rows(
                        args.image_id, model.predict_frame(im.convert("RGB")), model.ids
                    ),
                    allow_nan=False,
                )
            )
    else:
        paths = sorted((args.root / "val2017").glob("[0-9]*.jpg"))[:128]
        require(len(paths) == 128, "Expected at least 128 COCO images")
        if args.compare:
            report = compare(model, load(args.compare, args.device), paths)
            report["compare_sha256"] = digest(args.compare)
        else:
            report = measure(model, paths, 4, 2, 0.25)
        write_json(
            args.output,
            {**report, "device": args.device, "sha256": digest(args.checkpoint)},
        )
        print(report["summary"])


if __name__ == "__main__":
    main()
