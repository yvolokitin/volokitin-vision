"""Fit, reload and evaluate the spatial proposal branch from a checked feature cache."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from volokitin_vision import load_model
from volokitin_vision.detectors.field.net import digest
from volokitin_vision.export import write_json

from .field32_bootstrap import require
from .field51 import coco_rows, read_cache
from .field51_head import WIDTH
from .field51_targets import targets
from .field_contour import COUNT, FORMAT, TRAIN_COUNT, Contour, live_inputs
from .field_vote import SCALE, labels, objective
from .field_vote_lab import ARMS, score_arms


def features(args, split):
    m, _, data = read_cache(args.root, args.cache, split)
    folder = args.features / split
    manifest = json.loads((folder / "manifest.json").read_bytes())
    require(
        manifest["format"] == FORMAT
        and manifest["parent_sha256"] == m["checkpoint_sha256"]
        and manifest["proposals_manifest_sha256"]
        == digest(args.cache / split / "manifest.json"),
        "Different feature source",
    )
    counts = manifest["counts"]
    cap = TRAIN_COUNT if split == "train2017" else COUNT
    shape = (len(m["images"]), cap)
    require(
        len(counts) == shape[0]
        and all(type(n) is int and 0 <= n <= cap for n in counts),
        "Wrong region counts",
    )

    def checked(name, tail, dtype):
        path = folder / f"{name}.npy"
        require(digest(path) == manifest[f"{name}_sha256"], "Modified features")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        require(
            array.shape == (*shape, *tail) and array.dtype == dtype,
            "Wrong feature layout",
        )
        return array

    return (
        m,
        checked("rows", (WIDTH + 7,), np.float32),
        checked("patches", (5, 5, 96), np.float16),
        counts,
        data,
    )


def truth(m, rows, counts, data, *, skip_duplicates=False):
    ids = [c[0] for c in m["categories"]]
    ann = defaultdict(list)
    keys = {r[0] for r in m["images"]}
    for a in data["annotations"]:
        if a["image_id"] in keys:
            ann[a["image_id"]].append(a)
    out = np.zeros((*rows.shape[:2], 6), np.float32)
    out[:, :, 0] = -1
    for i, ((key, *_), n) in enumerate(zip(m["images"], counts, strict=True)):
        d = rows[i, :n, :6]
        y = labels(d, ann[key], ids)
        independent_match = y[:, 0] > 0
        y[:, 0] = targets(d, ann[key], ids)
        if skip_duplicates:
            # Preserve the regression signal for near misses below IoU 0.50.
            # Drop it only when the COCO match was lost to another detection.
            y[independent_match & (y[:, 0] == 0), 1] = 0
        out[i, :n] = y
    return out


def fit(args):
    m, rows, pix, counts, data = features(args, "train2017")
    args.output.mkdir(parents=True, exist_ok=False)
    y = truth(m, rows, counts, data, skip_duplicates=args.skip_duplicates)
    del data
    valid = np.flatnonzero(y[:, :, 0].reshape(-1) >= 0)
    require(len(valid) > 0 and (y[:, :, 0] > 0).any(), "No usable training samples")
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = Contour().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs, eta_min=0.00006
    )
    loss_history = []
    x = rows.reshape(-1, rows.shape[-1])
    p = pix.reshape(-1, 5, 5, 96)
    y = y.reshape(-1, 6)
    for epoch in range(args.epochs):
        rng.shuffle(valid)
        total = 0.0
        for start in range(0, len(valid), 1024):
            idx = valid[start : start + 1024]
            batch = torch.from_numpy(x[idx]).to(device)
            patch = torch.from_numpy(p[idx]).to(device, dtype=torch.float32)
            target = torch.from_numpy(y[idx]).to(device)
            opt.zero_grad(set_to_none=True)
            out = net(patch, batch[:, 7:], batch[:, 6].long(), batch[:, 4].long())
            cost = objective(out, batch[:, 5], target)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
            total += cost.item() * len(idx)
        loss_history.append(total / len(valid))
        schedule.step()
        print("Epoch", epoch + 1, loss_history[-1], flush=True)
    stats = {
        "format": FORMAT,
        "parent_sha256": m["checkpoint_sha256"],
        "recipe": m["recipe"],
        "train_features_sha256": digest(args.features / "train2017/manifest.json"),
        "seed": args.seed,
        "train_images": len(counts),
        "train_examples": len(valid),
        "positive": int((y[:, 0] > 0).sum()),
        "skip_duplicates": args.skip_duplicates,
        "regression_examples": int(((y[:, 0] >= 0) & (y[:, 1] > 0)).sum()),
        "loss": loss_history,
        "device": args.device,
        "parameters": m["parameters"] + sum(p.numel() for p in net.parameters()),
    }
    file = args.output / "head.pt"
    with file.open("xb") as f:
        torch.save({**stats, "state": net.cpu().state_dict()}, f)
    write_json(args.output / "fit.json", {**stats, "sha256": digest(file)})


def restore(file, parent, recipe):
    r = torch.load(file, map_location="cpu", weights_only=True)
    require(
        r["format"] == FORMAT
        and r["parent_sha256"] == parent
        and r["recipe"] == recipe,
        "Incompatible contour head",
    )
    net = Contour()
    net.load_state_dict(r["state"], strict=True)
    require(
        all(torch.isfinite(p).all().item() for p in net.parameters()), "Nonfinite head"
    )
    return net.eval()


@torch.inference_mode()
def refine(net, d, x, patches, levels, size):
    if not len(d):
        return {k: d.copy() for k in ARMS}

    def tensor(array):
        return torch.from_numpy(np.array(array, copy=True))

    delta = net(
        tensor(patches).float(),
        tensor(x),
        tensor(levels).long(),
        tensor(d[:, 4]).long(),
    )
    require(torch.isfinite(delta).all().item(), "Nonfinite contour correction")
    s = (torch.logit(tensor(d[:, 5]), eps=1e-7) + delta[:, 0]).sigmoid().numpy()
    wh = d[:, 2:4] - d[:, :2]
    moves = wh[:, [0, 1, 0, 1]] * (delta[:, 1:].numpy() / SCALE).clip(-0.3, 0.3)
    boxes = (d[:, :4] + moves).clip(0, np.array([*size, *size], np.float32))
    valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
    results = {}
    for arm in ARMS:
        out = d.copy()
        if arm != "scores":
            out[valid, :4] = boxes[valid]
        if arm != "geometry":
            out[:, 5] = s
        results[arm] = out[np.argsort(-out[:, 5], kind="stable")[:100]]
    return results


def evaluate(args):
    m, rows, pix, counts, data = features(args, "val2017")
    head = restore(args.head, m["checkpoint_sha256"], m["recipe"])

    def predictions():
        for i, ((key, w, h, _), n) in enumerate(zip(m["images"], counts, strict=True)):
            x = rows[i, :n]
            yield key, refine(head, x[:, :6], x[:, 7:], pix[i, :n], x[:, 6], (w, h))

    score_arms(args, head, m, data, predictions())


def predict(args):
    model = load_model("field", checkpoint=args.checkpoint, device=args.device)
    a = model.adapter
    head = restore(args.head, a.weights_sha256, a.recipe)
    with Image.open(args.image) as image:
        rgb = image.convert("RGB")
    d, x, p, levels, _ = live_inputs(a, rgb)
    out = refine(head, d, x, p, levels, rgb.size)[args.arm]
    print(
        json.dumps(
            coco_rows(args.image_id, out, [c.category_id for c in model.categories]),
            allow_nan=False,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True)
    for fn in (fit, evaluate, predict):
        cmd = subs.add_parser(fn.__name__)
        cmd.set_defaults(fn=fn)
        if fn != predict:
            for name in ("root", "cache", "output", "features"):
                cmd.add_argument("--" + name, type=Path, required=True)
        if fn != fit:
            cmd.add_argument("--head", type=Path, required=True)
        if fn != evaluate:
            cmd.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
        if fn == fit:
            cmd.add_argument("--epochs", type=int, default=8)
            cmd.add_argument("--seed", type=int, default=5101)
            cmd.add_argument("--skip-duplicates", action="store_true")
        if fn == predict:
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--image", type=Path, required=True)
            cmd.add_argument("--image-id", type=int, default=1)
            cmd.add_argument("--arm", choices=ARMS, default="joint")
    args = parser.parse_args()
    if getattr(args, "epochs", 1) < 1:
        parser.error("Expected positive epoch count")
    torch.set_num_threads(4 if args.fn == fit else 1)
    args.fn(args)


if __name__ == "__main__":
    main()
