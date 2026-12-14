"""Paired VV Lab training on VisDrone DET and transfer to the Pilot 09 frames.

The launcher verifies the inputs and computes metrics on the returned boxes.
Importing the schedule alone does not require the training dependencies.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
from itertools import islice
import json
import math
import os
from pathlib import Path
import random
import tempfile

FORMAT = "vv-lab31/1"
TRAIN_SHA256 = "a3571995be87a94c768b758407623862a9a87e399bdcf18edc9a609bd25ba856"
STEPS = 12_942
SIDE = 240
SAVE_INTERVAL = 256
WEIGHT_BYTES = 261_560
# Independently enumerated from integer centers on the complete fixed schedule.
EXPECTED_COUNTS = {
    42: {
        4: dict(visible=445802, visible_tiny=108371, assigned=442952, assigned_tiny=106955),
        8: dict(visible=445802, visible_tiny=108371, assigned=430015, assigned_tiny=101175),
    },
    17: {
        4: dict(visible=445950, visible_tiny=109486, assigned=443130, assigned_tiny=108091),
        8: dict(visible=445950, visible_tiny=109486, assigned=430063, assigned_tiny=102208),
    },
    91: {
        4: dict(visible=448738, visible_tiny=109420, assigned=445861, assigned_tiny=107975),
        8: dict(visible=448738, visible_tiny=109420, assigned=432544, assigned_tiny=102007),
    },
}


def jobs():
    return {f"lab-{source}-{stride}-{seed}": dict(source=source, stride=stride, seed=seed)
            for seed in (42, 17, 91) for stride in (4, 8) for source in ("native", "low")}


def _check(spec):
    if spec not in jobs().values() or any(type(spec[k]) is not int for k in ("stride", "seed")):
        raise ValueError("Invalid Lab 31 variant")


def _model(spec):
    """Use exactly the same trainable tensors at both output strides."""
    import torch
    from torch import nn
    from volokitin_vision.detectors.spatial_net import SpatialNet

    _check(spec)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(spec["seed"])
        model = SpatialNet(1, "detail").float()
    for name in ("classifier", "regressor"):
        pooling = nn.AvgPool2d(2) if spec["stride"] == 8 else nn.Identity()
        setattr(model, name, nn.Sequential(pooling, getattr(model, name)))
    return model


def _forward(model, images, spec):
    from torch.nn import functional as F

    if spec["source"] == "low":
        images = F.interpolate(F.avg_pool2d(images.float(), 2), scale_factor=2.,
                               mode="bilinear", align_corners=False)
    return model(images)


def _encode(labels, ignored, observed, stride, counts):
    """Keep the nearest center for each occupied cell and count every collision."""
    from volokitin_vision.detectors.spatial_net import HALO, STRIDE, encode

    if stride not in (4, 8):
        raise ValueError("Invalid Lab 31 output stride")
    factor = stride // STRIDE
    winners = {}
    for box in labels:
        l, t, r, b = box
        x, y = (l+r)*.5, (t+b)*.5
        if not (HALO <= x < SIDE-HALO and HALO <= y < SIDE-HALO):
            continue
        i, j = int(x//stride), int(y//stride)
        distance = (x/stride-i-.5)**2 + (y/stride-j-.5)**2
        candidate = (distance, box)
        winners[i, j] = min(winners.get((i, j), candidate), candidate)
        counts["visible"] += 1
        counts["visible_tiny"] += (b-t < 12)

    def scale(box):
        return tuple(v/factor for v in box)

    targets = [(0, scale(box)) for _, box in winners.values()]
    counts["assigned"] += len(targets)
    counts["assigned_tiny"] += sum(b-t < 12 for _, (_, t, _, b) in winners.values())
    target = encode(targets, list(map(scale, ignored)), SIDE//factor, 1, HALO//factor,
                    observed=scale(observed))
    # Offsets are in grid units. Width/height priors remain in native pixels.
    if factor != 1:
        target[3:5, target[0] == 1] += math.log(factor)
    return target


def _views(frame, sha, seed, stride, counts):
    import numpy as np
    from PIL import Image
    from volokitin_vision.detectors.spatial_net import HALO

    raw = frame.path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Training image changed: {frame.name}")
    with Image.open(BytesIO(raw)) as image:
        pixels = np.asarray(image.convert("RGB"))
    h, w = pixels.shape[:2]
    people = [box for cid, box in frame.boxes if cid in (1, 2)]
    tiny = [box for box in people if box[3]-box[1] < 12]
    rng = random.Random(seed)
    for k in range(8):
        if k < 6 and people:
            l, t, r, b = rng.choice(tiny if k < 4 and tiny else people)
            x = (l+r)//2 - rng.randrange(HALO+4, SIDE-HALO-4)
            y = (t+b)//2 - rng.randrange(HALO+4, SIDE-HALO-4)
        else:
            x, y = rng.randrange(w) - SIDE//2, rng.randrange(h) - SIDE//2
        left, top = max(x, 0), max(y, 0)
        right, bottom = min(x+SIDE, w), min(y+SIDE, h)
        patch = np.full((SIDE, SIDE, 3), 128, np.uint8)
        patch[top-y:bottom-y, left-x:right-x] = pixels[top:bottom, left:right]
        flip = rng.random() < .5

        def local(box):
            a, z, c, d = box
            return (SIDE+x-c, z-y, SIDE+x-a, d-y) if flip else (a-x, z-y, c-x, d-y)

        target = _encode(map(local, people), map(local, frame.ignored),
                         local((left, top, right, bottom)), stride, counts)
        yield patch[:, ::-1] if flip else patch, target


def _schedule(frames, seed, steps):
    """Two source frames per update, shuffled without replacement between passes."""
    rng = random.Random(seed)
    order = []
    for _ in range(steps):
        pair = []
        for _ in range(2):
            if not order:
                order = list(frames)
                rng.shuffle(order)
            pair.append((order.pop(), rng.getrandbits(63)))
        yield pair


def _batches(frames, hashes, spec, start, steps):
    """Keep prefetch bounded and independent of the model, including on resume."""
    import numpy as np

    def prepare(pair):
        counts = Counter()
        views = [sample for f, key in pair
                 for sample in _views(f, hashes[f.name], key, spec["stride"], counts)]
        pixels, targets = map(np.stack, zip(*views))
        return (pixels, targets, counts, hashlib.sha256(pixels).digest(), hashlib.sha256(targets).digest())

    schedule = islice(_schedule(frames, spec["seed"], steps), start, steps)
    with ThreadPoolExecutor(max_workers=2) as pool:
        running = deque(pool.submit(prepare, pair) for pair in islice(schedule, 4))
        for pair in schedule:
            yield running.popleft().result()
            running.append(pool.submit(prepare, pair))
        while running:
            yield running.popleft().result()


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(frames):
    hashes = {f.name: _digest(f.path) for f in frames}
    rows = [(f.name, hashes[f.name], f.rows) for f in frames]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest(), hashes


def _tensor_hash(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def encode_weights(model):
    """Portable tensor-only payload. BatchNorm counts fit exactly in float32."""
    import torch
    from volokitin_vision.detectors.spatial import _validate_weights

    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    _validate_weights(model, tensors)
    chunks = []
    for key, tensor in tensors.items():
        if key.endswith("num_batches_tracked"):
            if tensor.dtype != torch.int64 or not 0 <= tensor.item() <= STEPS:
                raise ValueError("Invalid Lab 31 batch count")
        elif tensor.dtype != torch.float32:
            raise ValueError("Expected float32 Lab 31 weights")
        chunks.append(tensor.numpy().astype("<f4", copy=False).tobytes())
    raw = b"".join(chunks)
    if len(raw) != WEIGHT_BYTES:
        raise ValueError("Invalid Lab 31 weight length")
    return raw


def decode_weights(raw, spec, expected_sha256, device="cpu"):
    """Rebuild the specified architecture and verify the typed state hash."""
    import numpy as np
    import torch
    from volokitin_vision.detectors.spatial import _validate_weights

    if not isinstance(raw, bytes) or len(raw) != WEIGHT_BYTES:
        raise ValueError("Invalid Lab 31 weight length")
    model = _model(spec)
    array = np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite Lab 31 weights")
    tensors = {}
    offset = 0
    for key, ref in model.state_dict().items():
        part = array[offset:offset+ref.numel()]
        if key.endswith("num_batches_tracked"):
            count = float(part[0])
            if not count.is_integer() or not 0 <= count <= STEPS:
                raise ValueError("Invalid Lab 31 batch count")
        tensors[key] = torch.from_numpy(part).reshape(ref.shape).to(dtype=ref.dtype)
        offset += ref.numel()
    if offset != len(array):
        raise ValueError("Unexpected Lab 31 tensor layout")
    _validate_weights(model, tensors)
    model.load_state_dict(tensors, strict=True)
    if _tensor_hash(model) != expected_sha256:
        raise ValueError("Lab 31 model hash mismatch")
    return model.to(device).eval()


def _save(path, record):
    import torch

    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        # Keep serialization independent of the random temporary filename.
        with temp.open("wb") as stream:
            if isinstance(record, bytes):
                stream.write(record)
            else:
                torch.save(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _restore(path, expected=None):
    import torch
    from volokitin_vision.detectors.spatial import _validate_weights

    state = torch.load(path, weights_only=True, map_location="cpu")
    if (not isinstance(state, dict) or state.get("format") != FORMAT
            or (expected is not None and state.get("config") != expected)):
        raise ValueError("Lab 31 checkpoint or run identity mismatch")
    config = state.get("config")
    if (not isinstance(config, dict) or type(config.get("smoke")) is not bool
            or type(config.get("steps")) is not int or not 1 <= config["steps"] <= STEPS
            or type(state.get("step")) is not int or not 1 <= state["step"] <= config["steps"]
            or not config["smoke"] and (config["steps"] != STEPS or config.get("train_sha256") != TRAIN_SHA256)):
        raise ValueError("Invalid Lab 31 checkpoint metadata")
    spec = config.get("spec")
    model = _model(spec)
    if expected is not None and _tensor_hash(model) != state.get("init_sha256"):
        raise ValueError("Lab 31 seed or initialization mismatch")
    _validate_weights(model, state["weights"])
    model.load_state_dict(state["weights"], strict=True)
    if _tensor_hash(model) != state["model_sha256"]:
        raise ValueError("Corrupt Lab 31 model state")
    return model, state


def load(path, device="cpu"):
    """Read an exported Lab 31 checkpoint in a fresh process for inference."""
    model, state = _restore(path)
    if state["step"] != state["config"]["steps"]:
        raise ValueError("Lab 31 training incomplete")
    return model.to(device).eval(), state["config"]["spec"]


def _chain(previous, fingerprint):
    return hashlib.sha256(bytes.fromhex(previous) + fingerprint).hexdigest()


def _train(spec, frames, work, device, steps, smoke):
    import torch
    from volokitin_vision.detectors.spatial_net import objective

    identity, hashes = _identity(frames)
    if not smoke and (identity != TRAIN_SHA256 or steps != STEPS):
        raise ValueError("Unexpected Lab 31 train split or schedule")
    config = dict(spec=spec, steps=steps, train_sha256=identity, smoke=smoke)
    resume = work / "resume.pt"
    model = _model(spec)
    initial = _tensor_hash(model)
    progress = dict(step=0, crops_sha256="", targets_sha256="", history=[], counts=Counter())
    state = None
    if resume.exists():
        model, state = _restore(resume, config)
        progress = {k: state[k] for k in progress}
        milestones = sorted({1, steps, *range(SAVE_INTERVAL, steps+1, SAVE_INTERVAL)})
        if (progress["step"] not in milestones
                or [row["step"] for row in progress["history"]] != [s for s in milestones if s <= progress["step"]]):
            raise ValueError("Invalid Lab 31 training progress")
        progress["counts"] = Counter(progress["counts"])
        print("Resuming Lab 31 at", progress["step"], flush=True)

    model.train().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
    start = progress["step"]
    for step, batch in enumerate(_batches(frames, hashes, spec, start, steps), start+1):
        rgb, target, counts, crop_digest, target_digest = batch
        lr = .002*(.1+.9*.5*(1+math.cos(math.pi*(step-1)/steps)))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        images = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)
        loss = objective(_forward(model, images, spec), torch.from_numpy(target).to(device))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite Lab 31 loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        progress["step"] = step
        progress["counts"].update(counts)
        progress["crops_sha256"] = _chain(progress["crops_sha256"], crop_digest)
        progress["targets_sha256"] = _chain(progress["targets_sha256"], target_digest)
        if step in (1, steps) or step % SAVE_INTERVAL == 0:
            entry = dict(step=step, loss=loss.item(), lr=lr)
            progress["history"].append(entry)
            print("Lab 31", spec, entry, flush=True)
            record = dict(progress, counts=dict(progress["counts"]), config=config, format=FORMAT,
                          weights=model.state_dict(), model_sha256=_tensor_hash(model), init_sha256=initial,
                          optimizer=optimizer.state_dict())
            _save(resume, record)

    # Export an independently loadable final checkpoint, without Adam moments.
    _, final = _restore(resume, config)
    del final["optimizer"]
    path = work / "model.pt"
    _save(path, final)
    return dict(progress, counts=dict(progress["counts"]), spec=spec, init_sha256=initial,
                checkpoint_sha256=_digest(path), train_sha256=identity, train_frames=len(frames),
                model_sha256=final["model_sha256"], smoke=smoke,
                parameters=sum(p.numel() for p in model.parameters()))


def _decode(output, sizes, stride, limit=100):
    """Top centers per valid core. Do not remove adjacent centers before NMS."""
    import torch
    from volokitin_vision.detectors.spatial_net import CORE, HALO, PRIOR

    m = HALO//stride
    logits, geometry = (v[:, :, m:-m, m:-m] for v in output)
    n, classes, h, w = logits.shape
    if (classes != 1 or h*stride != CORE or w*stride != CORE or len(sizes) != n
            or not torch.isfinite(logits).all() or not torch.isfinite(geometry).all()):
        raise ValueError("Invalid Lab 31 output")
    axis = torch.arange(w, device=logits.device)*stride
    valid = logits.new_tensor(sizes)
    mask = ((axis[None, :, None] < valid[:, 1, None, None]) &
            (axis[None, None, :] < valid[:, 0, None, None]))
    values, idx = logits[:, 0].masked_fill(~mask, -torch.inf).flatten(1).topk(limit)
    reg = geometry.flatten(2).gather(2, idx[:, None].expand(-1, 4, -1))
    center = (torch.stack((idx % w, idx // w), dim=1) + .5 + reg[:, :2].clamp(-.5, .5))*stride
    extent = reg[:, 2:].clamp(-6, 6).exp()*reg.new_tensor(PRIOR)[None, :, None]
    return torch.cat((values.sigmoid()[:, None], center, extent), dim=1).transpose(1, 2)


def predict(model, spec, pixels, batch=8):
    """Source-coordinate person boxes for one uint8 HWC frame."""
    import numpy as np
    import torch
    from volokitin_vision.detectors import Detection
    from volokitin_vision.detectors.spatial import blocks
    from volokitin_vision.detectors.spatial_net import HALO
    from volokitin_vision.tiling import nms

    if model.training or batch < 1:
        raise ValueError("Expected a loaded Lab 31 model and positive batch")
    h, w = pixels.shape[:2]
    windows = enumerate(blocks(pixels))
    device = next(model.parameters()).device
    candidates = []
    with torch.inference_mode():
        while items := list(islice(windows, batch)):
            array = np.stack([rgb for _, (_, rgb) in items])
            rgb = torch.from_numpy(array).permute(0, 3, 1, 2).to(device)
            sizes = [block[2:] for _, (block, _) in items]
            decoded = _decode(_forward(model, rgb, spec), sizes, spec["stride"]).cpu().tolist()
            for (idx, ((x, y, bw, bh), _)), entries in zip(items, decoded, strict=True):
                region = (max(0, x-HALO), max(0, y-HALO), min(w, x+bw+HALO), min(h, y+bh+HALO))
                for score, a, b, dx, dy in entries:
                    if score <= 0 or a >= bw or b >= bh:
                        continue
                    cx, cy = x+a, y+b
                    box = max(0., cx-dx/2), max(0., cy-dy/2), min(w, cx+dx/2), min(h, cy+dy/2)
                    if box[0] < box[2] and box[1] < box[3]:
                        candidates.append(Detection(1, "person", score, box, idx, region))
    return nms(candidates, .5)[:500]


def run(spec, *, data, vis, work, device, steps=None, limit=None):
    """Execute a full job. Both small-run overrides are required together."""
    import numpy as np
    from volokitin_vision.datasets.coco import pixel_digest, read_frame
    from . import baselines18, data17

    _check(spec)
    smoke = steps is not None or limit is not None
    if smoke and not (type(steps) is int and 0 < steps <= STEPS and type(limit) is int and limit > 0):
        raise ValueError("Specify positive smoke steps and limit together")
    frames = data17.read_split(vis, "train")
    if not smoke and len(frames) != 6471:
        raise ValueError("Expected complete VisDrone2019-DET-train")
    if smoke:
        frames = frames[:2]
    work = Path(work)
    report = _train(spec, frames, work, device, steps or STEPS, smoke)
    model, loaded = load(work/"model.pt", device)
    if loaded != spec or _tensor_hash(model) != report["model_sha256"]:
        raise ValueError("Lab 31 final checkpoint mismatch")
    weights = work/"model.f32"
    _save(weights, encode_weights(model))
    payload = weights.read_bytes()
    report["f32_sha256"] = hashlib.sha256(payload).hexdigest()
    model = decode_weights(payload, spec, report["model_sha256"], device)
    results = {}
    for domain in baselines18.COHORTS:
        results[domain] = {}
        for frame in baselines18.dataset(Path(data), domain).valid[:limit]:
            with read_frame(frame.path) as rgb:
                if pixel_digest(rgb) != frame.pixel_sha256:
                    raise ValueError(f"Changed validation image: {frame.image_id}")
                results[domain][frame.image_id] = predict(model, spec, np.asarray(rgb))
        print("Lab 31 evaluated", domain, len(results[domain]), flush=True)
    return results, report
