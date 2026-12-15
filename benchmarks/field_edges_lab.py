"""Train sparse edge projections on frozen VV Field features, then screen exported weights."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from tools import fieldnext_split as split
from tools.night09 import save, sha
from volokitin_vision.detectors.field import decode, multi

from . import field_dev
from . import field_edges as edge
from . import field_edges_cache as cache

SEED = 5183
EPOCHS = 12
BATCH = 1024
LR = {"dfl": 0.005, "scalar": 0.0005}


def masses(t):
    """Preserve each object's total weight across levels, with IDs local to one JPEG."""
    _, ids = np.unique(t[:, [0, 2]].numpy(), axis=0, return_inverse=True)
    instance = torch.from_numpy(ids.reshape(-1)).long()
    iou, _ = edge.overlaps(edge.corners(t[:, 9:13]), edge.corners(t[:, 3:7]))
    return multi.redistribute(
        t[None, :, 7], instance[None], iou[None], t[None, :, 14].sigmoid(), 0.65
    )[0]


def tensors(folder, parent, keys):
    plan = json.loads((folder / "manifest.json").read_bytes())
    if (
        plan["format"] != cache.FORMAT
        or plan["parent"] != sha(parent)
        or plan["labels"] != split.TRAIN_SHA256
        or plan["excluded"] != split.SELECTION_SHA256
        or plan["images"] != keys
        or plan["side"] != cache.SIDE
    ):
        raise ValueError("Incompatible training cache")
    rows = []
    for stride, width, desc in zip(
        multi.Wide.steps, cache.WIDTHS, plan["levels"], strict=True
    ):
        path = folder / f"stride{stride}.npy"
        if desc["step"] != stride or sha(path) != desc["sha256"]:
            raise ValueError("Feature checksum mismatch")
        t = torch.from_numpy(np.load(path, allow_pickle=False))
        if (
            t.dtype != torch.float32
            or t.shape != (desc["count"], 15 + 2 * width)
            or not torch.isfinite(t).all()
            or not (t[:, 7] > 0).all()
            or not set(t[:, 0].tolist()) <= set(keys)
        ):
            raise ValueError("Invalid cached positives")
        rows.append(t)
    flat = torch.cat([r[:, :15] for r in rows])
    mass = masses(flat).split([len(r) for r in rows])
    return [
        (
            r[:, 15 : 15 + c].contiguous(),
            r[:, 9:13].contiguous(),
            edge.corners(r[:, 3:7]),
            w,
        )
        for r, c, w in zip(rows, cache.WIDTHS, mass, strict=True)
    ]


def train(samples, arm):
    """Train each independent scale on all its assigned cells, without BN updates."""
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = edge.Corrections(arm)
    history = []
    for level, (layer, data) in enumerate(zip(model.levels, samples, strict=True)):
        opt = torch.optim.AdamW(layer.parameters(), lr=LR[arm], weight_decay=0.01)
        size = len(data[0])
        curve = []
        for epoch in range(EPOCHS):
            opt.param_groups[0]["lr"] = LR[arm] * (
                0.05 + 0.95 * (1 + math.cos(math.pi * epoch / (EPOCHS - 1))) / 2
            )
            total = 0.0
            for ids in torch.randperm(size, generator=gen).split(BATCH):
                x, base, gt, mass = (v.index_select(0, ids) for v in data)
                opt.zero_grad(set_to_none=True)
                loss = edge.loss(layer(x), arm, base, gt, mass)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    layer.parameters(), 5.0, error_if_nonfinite=True
                )
                opt.step()
                total += float(loss.detach()) * len(ids)
            curve.append(total / size)
        history.append(curve)
        print(arm, level, size, curve[0], curve[-1], flush=True)
    return model.eval(), history


def fit(args):
    data, held = cache.training_data(args.root)
    keys = cache.selection(data, held)
    del data
    samples = tensors(args.cache, args.parent, keys)
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False)
    plan = {
        "parent": sha(args.parent),
        "cache": sha(args.cache / "manifest.json"),
        "bins": edge.BINS,
        "batch": BATCH,
        "seed": SEED,
        "epochs": EPOCHS,
        "lr": LR,
        "arms": edge.ARMS,
        "screen": field_dev.SPLITS["dev"],
        "criterion": "delta_AP >= 0.20 and delta_AP75 > 0.0",
    }
    save(dest / "plan.json", plan)
    for arm in edge.ARMS:
        model, history = train(samples, arm)
        out = dest / f"{arm}.pt"
        with out.open("xb") as f:
            torch.save(
                {
                    "format": edge.FORMAT,
                    "arm": arm,
                    "parent": plan["parent"],
                    "bins": edge.BINS,
                    "state": model.state_dict(),
                    "plan": sha(dest / "plan.json"),
                },
                f,
            )
        save(
            dest / f"{arm}.json",
            {
                "sha256": sha(out),
                "loss": history,
                "parameters": sum(p.numel() for p in model.parameters()),
            },
        )


def load_branch(folder, arm, parent, device):
    if arm not in edge.ARMS:
        raise ValueError("Unexpected branch")
    path = folder / f"{arm}.pt"
    if sha(path) != json.loads((folder / f"{arm}.json").read_bytes())["sha256"]:
        raise ValueError("Unexpected edge checkpoint digest")
    record = torch.load(path, map_location="cpu", weights_only=True)
    if (
        record["format"] != edge.FORMAT
        or record["arm"] != arm
        or record["parent"] != parent
        or record["bins"] != edge.BINS
        or record["plan"] != sha(folder / "plan.json")
    ):
        raise ValueError("Incompatible checkpoint or parent")
    result = edge.Corrections(arm)
    result.load_state_dict(record["state"], strict=True)
    if any(not p.isfinite().all() for p in result.parameters()):
        raise ValueError("Nonfinite correction")
    return result.eval().to(device)


def gate(parent, metrics):
    ap = metrics["AP"] - parent["AP"]
    ap75 = metrics["AP75"] - parent["AP75"]
    return {"delta_AP": ap, "delta_AP75": ap75, "go": ap >= 0.20 and ap75 > 0.0}


@torch.inference_mode()
def identity(parent, frame):
    inputs = torch.from_numpy(next(decode.blocks(frame, cache.CORE, cache.HALO))[1])
    images = inputs.permute(2, 0, 1)[None].to(next(parent.parameters()).device)
    expected = parent(images)
    for arm in edge.ARMS:
        cold = edge.Refined(parent, edge.Corrections(arm).to(images.device)).eval()
        actual = cold(images)
        if any(
            not torch.equal(p, q)
            for a, b in zip(actual, expected, strict=True)
            for p, q in zip(a, b, strict=True)
        ):
            raise ValueError(f"Zero-start identity failed at {arm}")


@torch.inference_mode()
def evaluate(args):
    dataset = field_dev.prepare(args.root, "dev")
    obj = cache.detector(args.parent, args.device, dataset.gt.dataset["categories"])
    parent = obj.net

    def photo(key):
        item = dataset.gt.imgs[key]
        return cache.jpeg(args.train, key, (item["width"], item["height"]))

    identity(parent, photo(dataset.ids[0]))
    print("Exact zero-start identity", dataset.ids[0], flush=True)
    branches = {
        arm: load_branch(args.fit, arm, obj.weights_sha256, args.device)
        for arm in edge.ARMS
    }
    summary = {}
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("parent", *edge.ARMS):
        obj.net = (
            parent if name == "parent" else edge.Refined(parent, branches[name]).eval()
        )
        folder = args.output / name
        folder.mkdir()
        info = field_dev.describe(dataset)
        stream = folder / "predictions.jsonl"
        predictions = []
        with stream.open("x") as f:
            for index, key in enumerate(dataset.ids, 1):
                rgb = photo(key)
                boxes = decode.infer(obj.net, rgb, obj.recipe)
                rows = field_dev._rows(key, rgb, boxes)
                print(json.dumps({"id": key, "rows": rows}, allow_nan=False), file=f)
                predictions.extend(rows)
                if index % 128 == 0:
                    print(name, index, flush=True)
        stats, categories = field_dev._score(dataset.gt, predictions)
        info.update(
            parent_sha256=obj.weights_sha256,
            arm=name,
            device=args.device,
            branch_sha256=sha(args.fit / f"{name}.pt") if name != "parent" else None,
            maxDets=100,
            parameters=sum(p.numel() for p in obj.net.parameters()),
            recipe=obj.recipe,
            metrics=stats,
            by_category=categories,
            predictions_sha256=sha(stream),
            identity_image=dataset.ids[0],
        )
        save(folder / "report.json", info)
        summary[name] = {"metrics": stats, "parameters": info["parameters"]}
        if name != "parent":
            summary[name].update(gate(summary["parent"]["metrics"], stats))
        print(name, summary[name], flush=True)
        save(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit_cmd = sub.add_parser("fit")
    fit_cmd.add_argument("--cache", type=Path, required=True)
    evaluate_cmd = sub.add_parser("evaluate")
    evaluate_cmd.add_argument("--fit", type=Path, required=True)
    evaluate_cmd.add_argument("--train", type=Path, required=True)
    evaluate_cmd.add_argument("--device", default="mps", choices=field_dev.DEVICES)
    for cmd in (fit_cmd, evaluate_cmd):
        for name in ("root", "output", "parent"):
            cmd.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.action == "fit":
        fit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
