"""RF-DETR 1.13.2 training boundary. Use the detector's native matching and auxiliary losses."""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
import json
import math
import platform
import random

from PIL import Image
import torch
from torchvision.transforms import functional as tv
from rfdetr.config import TrainConfig
from rfdetr.models.lwdetr import build_criterion_from_config

from ...datasets import prepare
from . import _input_size, sha256


def _sample(directory, image, annotations, model, device, input_size=512):
    width, height = image["width"], image["height"]
    with Image.open(directory / image["file_name"]) as crop:
        rgb = tv.to_tensor(crop.convert("RGB"))
    # Match the RF-DETR inference transform, including the square warp.
    rgb = tv.resize(rgb, [input_size, input_size], antialias=False)
    rgb = tv.normalize(rgb, model.means, model.stds)
    boxes, labels = [], []
    for ann in annotations:
        x, y, w, h = ann["bbox"]
        boxes.append(((x + w / 2) / width, (y + h / 2) / height, w / width, h / height))
        labels.append(ann["category_id"])
    return rgb, {
        "labels": torch.tensor(labels, dtype=torch.int64, device=device),
        "boxes": torch.tensor(boxes, dtype=torch.float32, device=device).reshape(-1, 4),
    }


def _adapt(adapter, categories):
    adapter.categories = categories
    model = adapter.model
    count = len(categories)
    model.model_config.num_classes = count
    model.model.args.num_classes = count
    model.model.class_names = [c.name for c in categories]
    net = model.model.model
    net.reinitialize_detection_head(count + 1)
    # The upstream resize truncates or repeats COCO rows. A new dataset has
    # independent semantics, so initialize all classifiers, including proposals.
    for head in [net.class_embed, *net.transformer.enc_out_class_embed]:
        torch.nn.init.xavier_uniform_(head.weight)
        torch.nn.init.constant_(head.bias, math.log(0.01 / 0.99))
    net.to(adapter.device).train()
    net.backbone.requires_grad_(False).eval()
    return net


@contextmanager
def _seed(device, seed):
    """Keep the caller's RNG streams and deterministic-algorithm policy intact."""
    devices = [] if device == "cpu" else [torch.cuda.current_device() if device == "cuda" else 0]
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(devices=devices, device_type=device):
        torch.random.default_generator.manual_seed(seed)
        if device != "cpu":
            getattr(torch, device).manual_seed(seed)
        try:
            if not deterministic and device != "mps":
                torch.use_deterministic_algorithms(True, warn_only=True)
            yield
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def fit(source, dataset, output_dir, settings):
    size = settings["input_size"]
    if size is None:
        size = source.settings.get("input_size", source.default_input_size)
    cfg = dict(settings, input_size=_input_size(size), optimizer="AdamW", weight_decay=0.0001,
               backbone="frozen", classification="new", device=source.device)
    prepared = prepare(dataset, output_dir / "tiles", tile_size=cfg["tile_size"], overlap=cfg["overlap"],
                       min_side=cfg["min_side"], min_visibility=cfg["min_visibility"], include_valid=False,
                       input_size=cfg["input_size"])
    with _seed(source.device, cfg["seed"]):
        cfg.update(deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                   deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
                   bitwise_reproducibility_guaranteed=False)
        metadata = dict(format="vv-hires/2", backend=source.backend, rfdetr=source.version,
                        python=platform.python_version(), torch=version("torch"), torchvision=version("torchvision"),
                        base_sha256=source.weights_sha256, manifest_sha256=sha256(prepared / "manifest.json"),
                        categories=[asdict(c) for c in dataset.categories], settings=cfg)
        adapter, history = _optimize(source, prepared / "train", dataset.categories, metadata, output_dir / "model.pt")
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    history["tile_coverage"] = manifest["splits"]["train"]["coverage"]
    return adapter, metadata, history


def _optimize(source, directory, categories, metadata, checkpoint):
    cfg = metadata["settings"]
    rng = random.Random(cfg["seed"])
    adapter = deepcopy(source)
    adapter.settings = dict(cfg)
    model = adapter.model
    net = _adapt(adapter, categories)
    criterion, _ = build_criterion_from_config(model.model_config, TrainConfig(dataset_dir=None))
    criterion.to(adapter.device).train()
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    start = net.class_embed.weight.detach().clone()
    data = json.loads((directory / "_annotations.coco.json").read_text(encoding="utf-8"))
    annotations = defaultdict(list)
    for row in data["annotations"]:
        annotations[row["image_id"]].append(row)
    images = data["images"]
    losses = []
    batch = cfg["batch_size"]
    for _ in range(cfg["epochs"]):
        rng.shuffle(images)
        for offset in range(0, len(images), batch):
            samples = [_sample(directory, image, annotations[image["id"]], model, adapter.device, cfg["input_size"])
                       for image in images[offset:offset + batch]]
            tensors, targets = zip(*samples)
            optimizer.zero_grad(set_to_none=True)
            outputs = net(torch.stack(tensors).to(adapter.device))
            terms = criterion(outputs, list(targets))
            weights = criterion.weight_dict
            loss = torch.stack([value * weights[k] for k, value in terms.items() if k in weights]).sum()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at step {len(losses)}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
    delta = (net.class_embed.weight.detach() - start).abs().max().item()
    if not math.isfinite(delta) or delta == 0:
        raise RuntimeError("Training failed to update the classification head")
    net.eval()
    tmp = checkpoint.with_suffix(".tmp")
    torch.save({**metadata, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()}}, tmp)
    tmp.replace(checkpoint)
    adapter.weights_sha256 = sha256(checkpoint)
    return adapter, dict(steps=len(losses), losses=losses, classifier_max_abs_update=delta,
                         trainable_parameters=sum(p.numel() for p in params))
