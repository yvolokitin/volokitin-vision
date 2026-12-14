"""Class-independent, source-pixel box refinement on frozen proposals."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from . import baselines18, data17, detail09, full14, fusion21, vismetric17, votes22
from .transfer09 import sha
from .vision17 import write


def patches(rgb, rows):
    """Sample a 1.5× box into a 24×24 patch. Avoid a floating-point copy of the full image."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB")
    bounds = torch.as_tensor(rows[:, :4], dtype=torch.float32)
    dims = bounds[:, 2:]-bounds[:, :2]
    if (dims <= 0).any() or not bounds.isfinite().all():
        raise ValueError("Expected positive, finite proposals")
    image = torch.from_numpy(np.ascontiguousarray(rgb))
    # Edge coordinates become array indices after subtracting half a pixel.
    axis = (torch.arange(24, dtype=torch.float32)+.5)/16-.25
    points = bounds[:, None, :2]+axis[None, :, None]*dims[:, None]-.5

    def indices(a, length):
        z = a.clamp(0, length-1)
        low = z.long()
        return low, (low+1).clamp(max=length-1), (z-low).unsqueeze(-1)
    x, u, alpha = indices(points[:, None, :, 0], rgb.shape[1])
    y, v, beta = indices(points[:, :, None, 1], rgb.shape[0])
    top = torch.lerp(image[y, x].float(), image[y, u].float(), alpha)
    bottom = torch.lerp(image[v, x].float(), image[v, u].float(), alpha)
    crop = torch.lerp(top, bottom, beta).round().byte()
    prob = torch.tensor(rows[:, 4:5], dtype=torch.float32)
    attributes = torch.cat((torch.logit(prob, eps=1e-5), torch.log(dims.clamp(min=.1)/24)), dim=1)
    return crop, attributes


class PixelRefiner(nn.Module):
    """Predict per-edge corrections and a quality residual from the input image."""

    def __init__(self, mode):
        super().__init__()
        if mode not in ("low", "detail"):
            raise ValueError("Invalid feature mode")
        self.mode = mode
        self.low = nn.Conv2d(3, 12, 3, padding=1)
        self.high = nn.Conv2d(12, 12, 3, padding=1)
        self.body = nn.Sequential(nn.BatchNorm2d(24), nn.SiLU(),
                                  nn.Conv2d(24, 32, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.SiLU(),
                                  nn.Conv2d(32, 32, 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(32), nn.SiLU(), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32*9+3, 64), nn.SiLU(), nn.Linear(64, 5))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, crops, attrs):
        x = (crops.permute(0, 3, 1, 2).float()-127.5)/64
        low = F.avg_pool2d(x, 2)
        replica = F.interpolate(low, scale_factor=2., mode="nearest")
        signal = x-replica if self.mode == "detail" else replica
        local = torch.cat((self.low(low), self.high(F.pixel_unshuffle(signal, 2))), dim=1)
        z = self.head(torch.cat((attrs, self.body(local)), dim=1))
        return z[:, 0], .25*z[:, 1:].tanh()


def prepare(root, train, output):
    images = votes22.sample(root)
    sha_gt = hashlib.sha256(json.dumps([r.rows for r in images]).encode()).hexdigest()
    tensor = []
    output.mkdir(parents=True, exist_ok=False)
    for i, (frame, size, rows) in enumerate(fusion21.read(train, images)):
        with Image.open(frame.path) as source:
            rgb = np.array(source.convert("RGB"))
        anchors = fusion21.merge(rows, size, "nms")
        keep, target = fusion21.supervision(frame, size, anchors)
        x, attrs = patches(rgb, anchors[keep.numpy()])
        tensor.append((x, attrs, target[keep]))
        if i % 100 == 0:
            print(i, flush=True)
    names = ("pixels", "metadata", "targets")
    digests = {}
    for key, part in zip(names, zip(*tensor, strict=True), strict=True):
        file = output/f"{key}.npy"
        np.save(file, torch.cat(part).numpy(), allow_pickle=False)
        digests[file.name] = sha(file)
    write(output/"manifest.json", dict(tensors=digests, annotations=sha_gt, images=len(images),
                                       candidates=sum(len(v[0]) for v in tensor),
                                       proposals=sha(train/"manifest.json")))


def tensors(folder):
    spec = json.loads((folder/"manifest.json").read_bytes())
    values = []
    for key in ("pixels", "metadata", "targets"):
        path = folder/f"{key}.npy"
        if spec["tensors"][path.name] != sha(path):
            raise ValueError("Training data changed")
        values.append(torch.from_numpy(np.load(path, mmap_mode="c", allow_pickle=False)))
    if any(len(x) != spec["candidates"] for x in values):
        raise ValueError("Inconsistent lengths")
    return values


def fit(data, mode, seed, steps=3000):
    x, attrs, truth = data
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+7000)
    model = PixelRefiner(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history, digest = [], hashlib.sha256()
    start = time.perf_counter()
    for i in range(steps):
        if i == 4*steps//5:
            optimizer.param_groups[0]["lr"] = .0004
        idx = torch.randint(len(truth), (128,), generator=generator)
        digest.update(idx.numpy().tobytes())
        logits, residual = model(x[idx], attrs[idx])
        target = truth[idx]
        cls = F.binary_cross_entropy_with_logits(logits+attrs[idx, 0], target[:, 0])
        boxes = F.smooth_l1_loss(residual, target[:, 2:], beta=.04, reduction="none")
        loss = cls + 4*(boxes.mean(1)*target[:, 1]).sum()/target[:, 1].sum().clamp(min=1)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if i % 250 == 0 or i+1 == steps:
            history.append((i+1, loss.item(), time.perf_counter()-start))
    return model, dict(mode=mode, seed=seed, steps=steps, candidates=len(truth),
                       history=history, batches_sha256=digest.hexdigest(),
                       parameters=sum(p.numel() for p in model.parameters()))


def train(folder, output):
    data = tensors(folder)
    output.mkdir(parents=True, exist_ok=False)
    for seed in fusion21.SEEDS:
        for mode in ("low", "detail"):
            model, stats = fit(data, mode, seed)
            dest = output/f"{mode}-{seed}.pt"
            torch.save(model.state_dict(), dest)
            stats.update(checkpoint=sha(dest), training=sha(folder/"manifest.json"))
            write(dest.with_suffix(".json"), stats)
            print(dest, stats["history"][-1], flush=True)


def restore(fits, mode, seed, manifest):
    path = fits/f"{mode}-{seed}.pt"
    spec = json.loads(path.with_suffix(".json").read_bytes())
    if (spec["checkpoint"] != sha(path) or spec["mode"] != mode or spec["seed"] != seed
            or spec["training"] != manifest or spec["steps"] != 3000):
        raise ValueError("Wrong pixel refiner")
    model = PixelRefiner(mode)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if any(not p.isfinite().all() for p in model.state_dict().values()):
        raise ValueError("Nonfinite checkpoint")
    return model.eval(), spec


@torch.inference_mode()
def refine(rows, data, size, model):
    if model.training or len(rows) != len(data[0]):
        raise ValueError("Invalid evaluation mode or input")
    if len(rows) == 0:
        return rows.copy(), np.empty(0, dtype=np.int64)
    score, edges = model(*data)
    result = rows.copy()
    result[:, 4] = (data[1][:, 0]+score/3).sigmoid().numpy()
    result[:, :4] += edges.numpy()*np.tile(rows[:, 2:4]-rows[:, :2], (1, 2))
    result[:, :4] = result[:, :4].clip(0, np.tile(size, 2))
    if not np.isfinite(result).all() or (result[:, 2:4] <= result[:, :2]).any():
        raise ValueError("Invalid refinement")
    indices = np.argsort(-result[:, 4], kind="stable")
    return result[indices], indices
def _predict(cases, models, folder):
    """Reuse the same sampled pixels across heads. Charge their cost in each timing."""
    from contextlib import ExitStack
    folder.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        streams = {key: stack.enter_context((folder/f"{key}.jsonl").open("x")) for key in models}
        for i, (name, image, anchors, original) in enumerate(cases):
            size = image.shape[1], image.shape[0]
            if i == 0:
                warm = patches(image, anchors)
                for model in models.values():
                    refine(anchors, warm, size, model)
            before = time.perf_counter()
            data = patches(image, anchors)
            prep = (time.perf_counter()-before)*1e3
            for key, model in models.items():
                before = time.perf_counter()
                rows, order = refine(anchors, data, size, model)
                elapsed = (time.perf_counter()-before)*1e3
                if original is None:
                    det = fusion21.detections(rows)
                else:
                    det = [asdict(replace(original[j], xyxy=tuple(r[:4]), score=float(r[4])))
                           for j, r in zip(order, rows, strict=True)]
                print(json.dumps(dict(name=name, size=size, rows=det, sample_ms=prep, network_ms=elapsed),
                                 allow_nan=False, separators=(",", ":")), file=streams[key])


def _records(path, names):
    with path.open() as stream:
        items = list(map(json.loads, stream))
    if [r["name"] for r in items] != names:
        raise ValueError("Unexpected output coverage")
    ms = [r["sample_ms"]+r["network_ms"] for r in items]
    meta = dict(predictions=sha(path), frames=len(items), mean_ms=float(np.mean(ms)),
                median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)))
    return items, meta


def vis(root, folder, models, specs, output):
    frames = data17.read_split(root, "val")
    if len(frames) != 548:
        raise ValueError("Incomplete VisDrone data")
    reference, sizes = {}, {}

    def cases():
        for frame, size, rows in fusion21.read(folder, frames):
            with Image.open(frame.path) as source:
                image = np.array(source.convert("RGB"))
            anchors = fusion21.merge(rows, size, "nms")
            reference[frame.name] = fusion21.detections(anchors)
            sizes[frame.name] = size
            yield frame.name, image, anchors, None
    _predict(cases(), models, output)
    baseline = vismetric17.score({r.name: r.rows for r in frames}, reference, image_sizes=sizes)
    write(output/"baseline.json", dict(source=sha(folder/"manifest.json"), metrics=baseline))
    reference.clear()
    for key in models:
        items, meta = _records(output/f"{key}.jsonl", [f.name for f in frames])
        metrics = vismetric17.score({r.name: r.rows for r in frames}, {r["name"]: r["rows"] for r in items},
                                    image_sizes={r["name"]: r["size"] for r in items})
        write(output/f"{key}.json", dict(**meta, fit=specs[key], source=sha(folder/"manifest.json"),
                                         metrics=metrics))
        print(key, "vis", metrics["ap"], metrics["per_class"]["1"]["ap"], flush=True)


def native(root, folder, models, specs, output, domain):
    data = baselines18.dataset(root, domain)
    baseline = baselines18.audit(data, folder, "rf")
    frozen = {}
    with (folder/"frames.jsonl").open() as stream:
        for record in map(json.loads, stream):
            if record["method"] == "grid-1024":
                frozen[record["image_id"]] = baselines18.replay(record)

    def cases():
        for frame in data.valid:
            source = frozen[frame.image_id]
            anchors = np.array([[*d.xyxy, d.score, 0, 0] for d in source], dtype=np.float64).reshape(-1, 7)
            yield frame.image_id, detail09._pixels(frame), anchors, source
    _predict(cases(), models, output)
    write(output/"baseline.json", baseline["methods"]["grid-1024"])
    for key in models:
        items, meta = _records(output/f"{key}.jsonl", [f.image_id for f in data.valid])
        preds = {r["name"]: [baselines18._detection(t) for t in r["rows"]] for r in items}
        groups = full14.summarize(data.valid, preds, data.categories)
        write(output/f"{key}.json", dict(**meta, fit=specs[key], source=sha(folder/"manifest.json"),
                                         groups=groups))
        print(key, domain, groups["all"]["ap"]*100, groups["all"]["ap_small"]*100, flush=True)


def evaluate(root, train_folder, validation, inputs, fits, native_root, rf, output):
    meta = json.loads((inputs/"manifest.json").read_bytes())
    train_meta = json.loads((train_folder/"manifest.json").read_bytes())
    val_meta = json.loads((validation/"manifest.json").read_bytes())
    if (meta["proposals"] != sha(train_folder/"manifest.json") or len(train_meta["images"]) != 1024
            or any(train_meta[k] != val_meta[k] for k in ("model", "version", "weights"))
            or {r["image"] for r in train_meta["images"].values()} &
               {r["image"] for r in val_meta["images"].values()}):
        raise ValueError("Wrong detector or overlapping splits")
    models, specs = {}, {}
    for seed in fusion21.SEEDS:
        for mode in ("low", "detail"):
            name = f"{mode}-{seed}"
            models[name], specs[name] = restore(fits, mode, seed, sha(inputs/"manifest.json"))
        if specs[f"low-{seed}"]["batches_sha256"] != specs[f"detail-{seed}"]["batches_sha256"]:
            raise ValueError("Unpaired draws")
    output.mkdir(parents=True, exist_ok=False)
    for domain in baselines18.COHORTS:
        native(native_root, rf/domain, models, specs, output/domain, domain)
    vis(root, validation, models, specs, output/"vis")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action, keys in (("prepare", ("root", "train-folder", "output")),
                         ("train", ("folder", "output")),
                         ("evaluate", ("root", "train-folder", "validation", "inputs", "fits",
                                       "native-root", "rf", "output"))):
        sub = actions.add_parser(action)
        for key in keys:
            sub.add_argument("--"+key, type=Path, required=True)
    args = vars(parser.parse_args())
    torch.set_num_threads(1)
    fn = dict(prepare=prepare, train=train, evaluate=evaluate)[args.pop("action")]
    fn(**args)
