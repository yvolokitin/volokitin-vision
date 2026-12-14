"""Portable prediction JSON, COCO results and EXIF-oriented previews."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ..detectors import Detection
from ..images import open_rgb
from .. import __version__
from .files import aliases, stage_outputs


def write_json(path, data):
    with stage_outputs(json=path) as staged:
        encode_json(staged["json"], data)


def encode_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


@dataclass
class Result:
    backend: str
    version: str
    device: str
    width: int
    height: int
    detections: list[Detection]
    stats: dict
    candidates: list[Detection] = field(repr=False)
    source: Path | Image.Image = field(repr=False)

    def to_dict(self):
        return {
            "backend": self.backend, "version": self.version, "device": self.device,
            "package_version": __version__, "weights_sha256": self.stats.get("weights_sha256"),
            "width": self.width, "height": self.height, "coordinates": "EXIF-oriented RGB, pixel xyxy",
            "stats": self.stats, "detections": [asdict(d) for d in self.detections],
        }

    def _check_path(self, path):
        if isinstance(self.source, Path) and aliases(self.source, path):
            raise ValueError("Choose an output path distinct from the source image")

    def save_json(self, path):
        self._check_path(path)
        write_json(path, self.to_dict())

    def coco_results(self, image_id: int):
        if type(image_id) is not int:
            raise ValueError("COCO image_id must be an integer")
        rows = []
        for det in self.detections:
            x, y, right, bottom = det.xyxy
            rows.append({"image_id": image_id, "category_id": det.category_id,
                         "score": det.score, "bbox": [x, y, right - x, bottom - y]})
        return rows

    def save_coco(self, path, image_id: int):
        self._check_path(path)
        write_json(path, self.coco_results(image_id))

    def save_overlay(self, path):
        self._check_path(path)
        with stage_outputs(overlay=path) as staged:
            self.render_overlay().save(staged["overlay"], quality=95)

    def render_overlay(self):
        if isinstance(self.source, Path):
            image = open_rgb(self.source)
        else:
            image = self.source.copy()
        if image.size != (self.width, self.height):
            raise ValueError("Source dimensions changed since prediction")
        draw = ImageDraw.Draw(image)
        scale = max(2, min(image.size) // 650)
        font = ImageFont.load_default(size=scale * 5)
        for det in reversed(self.detections):
            color = ("#58e4a0", "#ffba3c", "#54c7ff", "#ff798a")[det.category_id % 4]
            draw.rectangle(det.xyxy, outline=color, width=scale)
            x, y = det.xyxy[:2]
            label = f"{' '.join(det.name.splitlines())} {det.score:.2f}"
            w = draw.textlength(label, font=font)
            corner = (max(0, min(x, self.width - w - 4)), max(0, y - scale * 7))
            draw.rectangle(draw.textbbox(corner, label, font=font), fill=color)
            draw.text(corner, label, fill="#131726", font=font)
        return image
