"""RF-DETR Small 1.13.2. Only this adapter knows its head and checkpoint layout."""
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import pickle
import struct
from zipfile import is_zipfile

from .. import Category, Prediction
from ..device import resolve_device
from .classes import COCO


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _input_size(value):
    if type(value) is not int or value < 32 or value % 32:
        raise ValueError("RF-DETR Small input_size must be a positive multiple of 32")
    return value


def _local_weights(path, invalid):
    """Detect truncated torch ZIPs before PyTorch reports a platform-specific seek error."""
    path = Path(path).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(invalid)
    with path.open("rb") as stream:
        if stream.read(4) == b"PK\x03\x04" and not is_zipfile(stream):
            raise ValueError(invalid)
    return path


def load_checkpoint(path, *, map_location="cpu"):
    """Keep weights_only enabled even when an input is corrupt or a raw RF file."""
    import torch

    invalid = "Invalid VV-HiRes checkpoint. For RF-DETR COCO weights use --weights."
    path = _local_weights(path, invalid)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, EOFError, struct.error, IndexError, KeyError, RuntimeError,
            ValueError, TypeError, OverflowError) as exc:
        raise ValueError(invalid) from exc


def checkpoint_categories(path):
    """Read the class map without constructing a detector or allocating its weights."""
    return validate_checkpoint(load_checkpoint(path, map_location="meta"))


def validate_checkpoint(data):
    if isinstance(data, dict) and str(data.get("format", "")).lower().startswith("vv-field"):
        raise ValueError('This is a VV Field checkpoint. Use --adapter field or load_model("field", ...)')
    if (not isinstance(data, dict) or data.get("format") not in ("vv-hires/1", "vv-hires/2")
            or data.get("backend") != RFSmall.backend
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
    settings = data.get("settings", {})
    if not isinstance(settings, dict):
        raise ValueError("Invalid checkpoint settings")
    if data["format"] == "vv-hires/2" and not {"input_size", "tile_size", "overlap"} <= settings.keys():
        raise ValueError("Missing input_size, tile_size or overlap in checkpoint settings")
    _input_size(settings.get("input_size", 512))
    size, overlap = settings.get("tile_size", 1024), settings.get("overlap", 192)
    if type(size) is not int or type(overlap) is not int or not 0 <= overlap < size:
        raise ValueError("Invalid checkpoint tile_size or overlap")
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
        self.settings = {}
        if weights is not None and checkpoint is not None:
            raise ValueError("Supply either RF-DETR weights or a VV checkpoint")
        if checkpoint is None:
            options = {}
            if weights is None and os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "yes", "on", "true"}:
                # RF-DETR uses an independent downloader for its COCO assets.
                from rfdetr.assets.model_weights import get_model_cache_dir

                weights = Path(get_model_cache_dir()) / "rf-detr-small.pth"
                if not weights.is_file():
                    raise FileNotFoundError(f"Offline mode: supply --weights or place RF-DETR Small at {weights}")
            invalid = "Invalid RF-DETR Small weights. For a VV model use --checkpoint."
            if weights is not None:
                options["pretrain_weights"] = str(_local_weights(weights, invalid))
            try:
                self.model = RFDETRSmall(device=self.device, **options)
            except (pickle.UnpicklingError, EOFError, struct.error, IndexError, KeyError, TypeError,
                    OverflowError, AttributeError) as exc:
                raise ValueError(invalid) from exc
            except (RuntimeError, ValueError) as exc:
                # RF-DETR wraps safe-loader errors in RuntimeError. Do not
                # suggest unsafe deserialization or mask unrelated device errors.
                if not any(term in str(exc).casefold() for term in
                           ("checkpoint", "state_dict", "pretrained weights", "pytorchstreamreader")):
                    raise
                raise ValueError(invalid) from exc
            if (self.model.model_config.num_classes != 90 or len(COCO_CLASSES) != 80
                    or self.model.class_names != list(COCO_CLASSES.values())):
                raise ValueError(invalid)
            self.categories = COCO
            if {c.category_id: c.name for c in COCO} != COCO_CLASSES:
                raise ValueError("Installed COCO categories do not match the offline map")
            self.weights_sha256 = sha256(self.model.model_config.pretrain_weights)
        else:
            import torch

            path = Path(checkpoint).expanduser().resolve(strict=True)
            data = load_checkpoint(path)
            categories = validate_checkpoint(data)
            self.settings = dict(data.get("settings", {}))
            for name, value in data["state_dict"].items():
                if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                        or value.layout != torch.strided or not torch.isfinite(value).all()):
                    raise ValueError(f"Invalid or non-finite checkpoint tensor: {name}")
            count = len(categories)
            # No starter weights or working-directory-relative files are needed.
            self.model = RFDETRSmall(device=self.device, pretrain_weights=None, num_classes=count)
            self.model.model.model.load_state_dict(data["state_dict"], strict=True)
            self.model.model.class_names = [c.name for c in categories]
            self.categories = categories
            self.weights_sha256 = sha256(path)
        self.max_detections = self.model.model.postprocess.num_select
        self.num_queries = self.model.model_config.num_queries
        self.model.model.model.to(self.device).eval()

    def set_candidate_limit(self, count):
        """Set the top-K query/class pair cap. The number of queries does not change."""
        if type(count) is not int or count < 1:
            raise ValueError("Candidate limit must be a positive integer")
        self.model.model.postprocess.num_select = count
        self.max_detections = count

    def fit(self, dataset, output_dir, settings):
        from .fit import fit

        return fit(self, dataset, output_dir, settings)

    def synchronize(self):
        import torch

        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    def predict_batch(self, images, score, *, input_size=None):
        if input_size is None:
            input_size = self.settings.get("input_size", self.default_input_size)
        _input_size(input_size)
        rows = self.model.predict(images, threshold=score, shape=(input_size, input_size),
                                  include_source_image=False)
        # 1.13.2 postprocess uses the supplied crop's target_sizes, including
        # non-square crops. Keep the sparse COCO ids until class lookup.
        return [
            [Prediction(int(i), float(s), tuple(map(float, xyxy)))
             for i, s, xyxy in zip(row.class_id, row.confidence, row.xyxy, strict=True)]
            for row in rows
        ]
