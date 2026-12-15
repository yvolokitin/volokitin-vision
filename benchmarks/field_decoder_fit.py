"""Fit three VV Field query decoders from one verified, train-only feature cache."""

from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path

import numpy as np
import torch

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import field_decoder as architecture
from . import field_decoder_data as data
from .field32_bootstrap import require
from .field_decoder_targets import targets

FORMAT = "vv-field-decoder/1"
EDGE_FORMAT = "vv-field-edge-decoder/1"
BATCH = 64
EPOCHS = 8
SEED = 6151
PLAN = "8503891a1b09331cf2466ddfce663812b589f87e12137d91455dd023907fbaee"


def supervision(queries, info, anns):
    require(len(queries) == len(info) and len(info) > 0, "Invalid number of images")
    y = np.zeros((*queries.shape[:2], 6), np.float32)
    y[..., 0] = -1
    classes = [cid for cid, _ in data.VOCAB]
    for i, ((k, w, h), rows) in enumerate(zip(info, queries.numpy(), strict=True)):
        n = int((rows[:, 5] > 0).sum())
        require(
            np.isfinite(rows).all()
            and (rows[:n, 5] > 0).all()
            and (rows[n:] == 0).all()
            and (rows[:n, :2] >= 0).all()
            and (rows[:n, 2:4] <= (w, h)).all(),
            "Invalid training proposals",
        )
        y[i, :n] = targets(rows[:n, :6], anns[k], classes)
    require((y[..., 0] > 0).any(), "No positive training queries")
    return torch.from_numpy(y)


def restore(file, parent_sha256, recipe):
    record = torch.load(file, weights_only=True, map_location="cpu")
    require(
        isinstance(record, dict)
        and record.get("format") in (FORMAT, EDGE_FORMAT)
        and record.get("parent_sha256") == parent_sha256
        and record.get("recipe") == recipe,
        "Incompatible VV Field decoder or parent",
    )
    if record["format"] == EDGE_FORMAT:
        from .field_edge import EdgeDecoder
        from .field_edge_study import PLAN as EDGE_PLAN

        require(
            record.get("kind") == "context"
            and record.get("plan_sha256") == EDGE_PLAN
            and all(
                type(record.get(key)) is str
                and re.fullmatch("[a-f0-9]{64}", record[key])
                for key in ("context_sha256", "edge_sha256")
            ),
            "Expected a context decoder and edge provenance",
        )
        decoder = EdgeDecoder(record.get("edge_mode"))
    else:
        decoder = architecture.Decoder(record.get("kind"))
    return restore_state(decoder, record.get("state"))


def restore_state(decoder, state):
    """Reject dtype conversion and invalid normalization statistics before strict load."""
    reference = decoder.state_dict()
    require(
        isinstance(state, dict) and state.keys() == reference.keys(),
        "Wrong decoder keys",
    )
    for key, p in state.items():
        require(
            type(p) is torch.Tensor
            and p.layout == torch.strided
            and p.device.type == "cpu"
            and p.dtype == reference[key].dtype
            and p.shape == reference[key].shape
            and torch.isfinite(p).all()
            and (
                not key.endswith(("running_var", "num_batches_tracked"))
                or (p >= 0).all()
            ),
            "Invalid decoder tensor",
        )
    decoder.load_state_dict(state, strict=True)
    return decoder.eval()


def train(kind, queries, visual, labels, device, *, epochs=EPOCHS):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    decoder = architecture.Decoder(kind).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=0.002, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.00012
    )
    start = time.monotonic()
    history = []
    for epoch in range(epochs):
        track = []
        for idx in torch.randperm(len(queries), generator=gen).split(BATCH):
            idx = idx.to(device)
            q = queries.index_select(0, idx)
            v = None if kind == "metadata" else visual.index_select(0, idx)
            truth = labels.index_select(0, idx)
            optimizer.zero_grad(set_to_none=True)
            result = decoder(q, v)
            cost = architecture.objective(result, truth)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(
                decoder.parameters(), 3.0, error_if_nonfinite=True
            )
            optimizer.step()
            track.append(cost.detach() * len(idx))
        schedule.step()
        loss = torch.stack(track).sum().item() / len(queries)
        require(math.isfinite(loss), "Unstable loss")
        history.append(loss)
        print(kind, epoch + 1, loss, round(time.monotonic() - start, 1), flush=True)
    return decoder.eval().cpu(), history


def fit(args):
    require(sha(args.plan) == PLAN, "Changed experiment plan")
    info, anns = data.records(args.root, "train", annotations=True)
    meta, q, v = data.cached(args.cache, "train", info)
    require(meta["parent"] == sha(args.parent), "Changed parent")
    print("verified", len(q), flush=True)
    y = supervision(q, info, anns)
    del anns
    valid = int((y[..., 0] >= 0).sum())
    positive = int((y[..., 0] > 0).sum())
    print("valid", valid, "positive", positive, flush=True)
    common = {
        "format": FORMAT,
        "recipe": meta["recipe"],
        "parent_sha256": meta["parent"],
        "train_manifest_sha256": sha(args.cache / "train/manifest.json"),
        "plan_sha256": PLAN,
        "device": args.device,
        "torch": str(torch.__version__),
        "seed": SEED,
        "images": len(q),
        "epochs": EPOCHS,
        "batch": BATCH,
        "positive": positive,
        "valid": valid,
    }
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "settings.json", common)
    q, y = q.to(args.device), y.to(args.device)
    for kind in architecture.KINDS:
        if kind == "local":
            v = v.to(args.device)
        net, loss = train(kind, q, v, y, args.device)
        record = {
            **common,
            "kind": kind,
            "loss": loss,
            "trainable": architecture.count(net),
        }
        file = folder / (kind + ".pt")
        with file.open("xb") as f:
            torch.save({**record, "state": net.state_dict()}, f)
        restored = restore(file, meta["parent"], meta["recipe"])
        require(
            all(
                torch.equal(t, restored.state_dict()[k])
                for k, t in net.state_dict().items()
            ),
            "Unstable reload",
        )
        write_json(folder / (kind + ".json"), {**record, "sha256": sha(file)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "cache", "plan", "output", "parent"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    torch.set_num_threads(3)
    fit(parser.parse_args())
