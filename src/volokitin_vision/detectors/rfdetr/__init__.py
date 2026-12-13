"""RF-DETR Small 1.13.2. Only this adapter knows its head and checkpoint layout."""
import hashlib
from importlib.metadata import version
from pathlib import Path

from .. import Category, Prediction
from .classes import COCO


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_device(device):
    import torch

    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if device == "auto":
        return next(key for key, enabled in available.items() if enabled)
    if not available.get(device):
        raise ValueError(f"Device unavailable: {device}. Available: {[k for k, v in available.items() if v]}")
    return device


def validate_checkpoint(data):
    if (not isinstance(data, dict) or data.get("format") != "vv-hires/1" or data.get("backend") != RFSmall.backend
            or data.get("rfdetr") != "1.13.2"):
        raise ValueError("Incompatible VV-HiRes checkpoint format, backend or rfdetr version")
    if not isinstance(data.get("state_dict"), dict) or not isinstance(data.get("categories"), list):
        raise ValueError("VV checkpoint must contain a state_dict and categories")
    try:
        categories = tuple(Category(**row) for row in data["categories"])
    except TypeError as exc:
        raise ValueError("Invalid checkpoint class map") from exc
    count = len(categories)
    if (not count or any(type(c.head_index) is not int or c.head_index != i or type(c.category_id) is not int
                         or c.category_id < 0 or not isinstance(c.name, str) or not c.name.strip() or c.name != c.name.strip()
                         for i, c in enumerate(categories))
            or len({c.name for c in categories}) != count or len({c.category_id for c in categories}) != count):
        raise ValueError("Invalid checkpoint class map")
    return categories


class RFSmall:
    backend = "RF-DETR Small"
    dtype = "float32"
    runtime = "PyTorch eager"
    default_input_size = 512

    def __init__(self, *, device="auto", weights=None, checkpoint=None):
        from rfdetr import RFDETRSmall
        from rfdetr.assets.coco_classes import COCO_CLASSES

        self.version = version("rfdetr")
        if self.version != "1.13.2":
            raise RuntimeError(f"Expected rfdetr==1.13.2, got {self.version}")
        self.device = resolve_device(device)
        if checkpoint is None:
            options = {}
            if weights is not None:
                options["pretrain_weights"] = str(Path(weights).expanduser().resolve(strict=True))
            self.model = RFDETRSmall(device=self.device, **options)
            if (self.model.model_config.num_classes != 90 or len(COCO_CLASSES) != 80
                    or self.model.class_names != list(COCO_CLASSES.values())):
                raise ValueError("Expected RF-DETR Small COCO weights. For VV runs use from_checkpoint().")
            self.categories = COCO
            if {c.category_id: c.name for c in COCO} != COCO_CLASSES:
                raise ValueError("Installed COCO categories do not match the offline map")
            self.weights_sha256 = sha256(self.model.model_config.pretrain_weights)
        else:
            import torch

            path = Path(checkpoint).expanduser().resolve(strict=True)
            data = torch.load(path, map_location="cpu", weights_only=True)
            categories = validate_checkpoint(data)
            count = len(categories)
            # No starter weights or working-directory-relative files are needed.
            self.model = RFDETRSmall(device=self.device, pretrain_weights=None, num_classes=count)
            self.model.model.model.load_state_dict(data["state_dict"], strict=True)
            self.model.model.class_names = [c.name for c in categories]
            self.categories = categories
            self.weights_sha256 = sha256(path)
        self.max_detections = self.model.model.postprocess.num_select
        self.model.model.model.to(self.device).eval()

    def synchronize(self):
        import torch

        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def predict_batch(self, images, score, *, input_size=512):
        if type(input_size) is not int or input_size < 32 or input_size % 32:
            raise ValueError("RF-DETR Small input_size must be a positive multiple of 32")
        rows = self.model.predict(images, threshold=score, shape=(input_size, input_size),
                                  include_source_image=False)
        # 1.13.2 postprocess uses the supplied crop's target_sizes, including
        # non-square crops. Keep the sparse COCO ids until class lookup.
        return [
            [Prediction(int(i), float(s), tuple(map(float, xyxy)))
             for i, s, xyxy in zip(row.class_id, row.confidence, row.xyxy, strict=True)]
            for row in rows
        ]
