"""Export and run a VV Field detector and its learned single-view decoder offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

import torch

from tools.night09 import encode, sha
from volokitin_vision.detectors import Detection
from volokitin_vision.export import Result, encode_json
from volokitin_vision.export.files import stage_outputs, validate_paths
from volokitin_vision.images import open_rgb

from . import field_decoder as decoder
from . import field_decoder_data as data
from .field32_bootstrap import require

FORMAT = "vv-field-decoder-bundle/1"
LIMITS = {"config.json": 4096, "head.pt": 2**21, "parent.pt": 48 * 2**20}


def _unique(pairs):
    fields = dict(pairs)
    require(len(fields) == len(pairs), "Duplicate decoder configuration key")
    return fields


def _unpack(path, folder):
    """Read three known files only. Verify both digests before deserializing either."""
    require(path.stat().st_size <= sum(LIMITS.values()) + 65536, "Oversized bundle")
    with ZipFile(path) as archive:
        require(sorted(archive.namelist()) == sorted(LIMITS), "Wrong bundle contents")
        for item in archive.infolist():
            require(
                item.orig_filename == item.filename
                and 0 < item.file_size <= LIMITS[item.filename]
                and not item.flag_bits & 1
                and item.compress_type in (ZIP_STORED, ZIP_DEFLATED)
                and stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG),
                "Invalid decoder bundle member",
            )
        meta = json.loads(archive.read("config.json"), object_pairs_hook=_unique)
        require(
            type(meta) is dict
            and set(meta) == {"format", "mode", "parent", "head"}
            and all(isinstance(v, str) for v in meta.values())
            and meta["format"] == FORMAT
            and meta["mode"] in decoder.MODES
            and all(re.fullmatch(r"[a-f0-9]{64}", meta[k]) for k in ("parent", "head")),
            "Invalid decoder configuration",
        )
        for key in ("parent", "head"):
            name = f"{key}.pt"
            payload = archive.read(name)
            require(
                hashlib.sha256(payload).hexdigest() == meta[key],
                f"Changed {key} checkpoint",
            )
            (folder / name).write_bytes(payload)
    return meta


def export(parent: Path, head: Path, mode: str, output: Path):
    """Publish a new deterministic ZIP after a complete CPU reload."""
    parent, head, output = (Path(p).expanduser() for p in (parent, head, output))
    require(mode in decoder.MODES and output.suffix == ".zip", "Expected mode and .zip")
    validate_paths([parent, head], [output])
    meta = {"format": FORMAT, "mode": mode}
    with stage_outputs(bundle=output) as staged:
        with ZipFile(staged["bundle"], "w") as archive:
            for key, path in (("parent", parent), ("head", head)):
                name = f"{key}.pt"
                require(0 < path.stat().st_size <= LIMITS[name], "Invalid weight size")
                meta[key] = sha(path)
                archive.writestr(ZipInfo(name), path.read_bytes())
            archive.writestr(ZipInfo("config.json"), encode(meta))
        load(staged["bundle"])
    return sha(output)


def load(path, device="cpu"):
    """Load both models locally. Only the image feature pass uses the selected device."""
    with TemporaryDirectory() as work:
        folder = Path(work)
        try:
            meta = _unpack(Path(path).expanduser(), folder)
        except BadZipFile as exc:
            raise ValueError("Invalid VV Field decoder archive") from exc
        from .field_decoder_fit import restore

        parent = data.adapter_for(folder / "parent.pt", device)
        head = restore(folder / "head.pt", meta["parent"], parent.recipe)
        require(
            parent.weights_sha256 == meta["parent"]
            and isinstance(head, decoder.Decoder)
            and head.kind in decoder.KINDS
            and (not hasattr(head, "edge") or meta["mode"] == "joint")
            and all(
                p.device.type == "cpu"
                and p.dtype == torch.float32
                and torch.isfinite(p).all()
                for p in head.parameters()
            ),
            "Invalid decoder weights",
        )
    return Candidate(parent, head.eval().requires_grad_(False), meta)


class Candidate:
    def __init__(self, parent, head, meta):
        self.parent, self.head, self.meta = parent, head, meta
        self.kind, self.mode = head.kind, meta["mode"]
        self.ids = [c.category_id for c in parent.categories]
        self.params = decoder.count(parent.net) + decoder.count(head)

    def synchronize(self):
        self.parent.synchronize()

    @torch.inference_mode()
    def predict_frame(self, image, threshold=0.0):
        """One compact 640 pass. Return xyxy, head index and score in RGB source space."""
        require(
            math.isfinite(threshold) and 0 <= threshold <= 1, "Invalid score cutoff"
        )
        frames = [data.rgb_tensor(image)]
        sizes = [image.size]
        info, visual = data.extract(self.parent, sizes, frames)
        rows = torch.from_numpy(info)
        predictions = self.head(rows, torch.from_numpy(visual).float())
        boxes = decoder.results(rows, predictions, sizes, self.mode)[0]
        return boxes[boxes[:, 5] > threshold]


def predict(args):
    """Read upright RGB and stage the optional COCO JSON and preview together."""
    validate_paths([args.image, args.checkpoint], [args.output, args.overlay])
    with stage_outputs(json=args.output, overlay=args.overlay) as staged:
        image = open_rgb(args.image)
        model = load(args.checkpoint, args.device)
        boxes = model.predict_frame(image, args.threshold)
        detections = []
        for x, y, r, b, cls, score in boxes.tolist():
            category = model.parent.categories[int(cls)]
            detections.append(
                Detection(
                    category.category_id,
                    category.name,
                    score,
                    (x, y, r, b),
                    0,
                    (0, 0, *image.size),
                )
            )
        result = Result(
            "VV Field",
            FORMAT,
            model.parent.device,
            *image.size,
            detections,
            {},
            [],
            image,
        )
        rows = result.coco_results(args.image_id)
        if args.output:
            encode_json(staged["json"], rows)
        if args.overlay:
            result.render_overlay().save(staged["overlay"], quality=95)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    pack = subs.add_parser("export")
    for key in ("parent", "head", "output"):
        pack.add_argument("--" + key, type=Path, required=True)
    pack.add_argument("--mode", choices=decoder.MODES, required=True)
    run = subs.add_parser("predict")
    run.add_argument("--checkpoint", type=Path, required=True)
    run.add_argument("--image", type=Path, required=True)
    run.add_argument("--image-id", type=int, default=1)
    run.add_argument("--threshold", "--score", type=float, default=0.0)
    run.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    run.add_argument("--overlay", type=Path)
    run.add_argument(
        "--output", type=Path, help="Also write COCO detections to a new JSON file"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    if args.action == "export":
        print(export(args.parent, args.head, args.mode, args.output))
    else:
        if not 0 <= args.threshold <= 1:
            parser.error("Expected --threshold in [0,1]")
        print(json.dumps(predict(args), allow_nan=False))


if __name__ == "__main__":
    main()
