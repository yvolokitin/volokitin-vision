"""Fit an independent geometry residual, compare against frozen context scores."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import field_decoder as model
from . import field_decoder_data as data
from . import field_decoder_score as score
from . import field_decoder_study as study
from . import field_edge as edge
from .field32_bootstrap import require
from .field_decoder_fit import restore_state, supervision

PLAN = "9e98533c7845f38c7efa43204c9102ea11f2b3a580a57f863440d5dea43c5e5f"
SEED = 6152
EPOCHS = 12
BATCH = 512


def train(q, v, y):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    head = edge.EdgeHead()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003, weight_decay=0.025)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00012)
    start = time.monotonic()
    history = []
    for epoch in range(EPOCHS):
        total = 0.0
        order = torch.randperm(len(q), generator=gen)
        # Distribute the remainder instead of a singleton batch for BatchNorm.
        for idx in order.tensor_split((len(order) + BATCH - 1) // BATCH):
            opt.zero_grad(set_to_none=True)
            estimate = head(q.index_select(0, idx), v.index_select(0, idx))
            loss = edge.criterion(estimate, y.index_select(0, idx))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), 3.0, error_if_nonfinite=True
            )
            opt.step()
            total += len(idx) * loss.detach().item()
        schedule.step()
        history.append(total / len(q))
        print(epoch + 1, history[-1], time.monotonic() - start, flush=True)
    return head.eval(), history


def fit(root, work):
    folder = work / "edges"
    require(sha(folder / "plan.txt") == PLAN, "Changed edge plan")
    info, anns = data.records(root, "train", annotations=True)
    meta, q, v = data.cached(work / "cache", "train", info)
    require(meta["parent"] == study.PARENT, "Wrong parent")
    y = supervision(q, info, anns)
    active = y[..., 1] > 0
    print("positive", int(active.sum()), flush=True)
    head, loss = train(q[active], v[active], y[active])
    basic = {
        "format": "vv-field-edge/1",
        "seed": SEED,
        "batch": BATCH,
        "epochs": EPOCHS,
        "history": loss,
        "positive": int(active.sum()),
        "parameters": model.count(head),
        "plan_sha256": PLAN,
        "training": study.identity(work),
        "parent": study.PARENT,
        "context": sha(work / "fit/context.pt"),
        "torch": str(torch.__version__),
    }
    with (folder / "edge.pt").open("xb") as file:
        torch.save({**basic, "state": head.state_dict()}, file)
    write_json(folder / "settings.json", {**basic, "sha256": sha(folder / "edge.pt")})


def load(work):
    folder = work / "edges"
    file = folder / "edge.pt"
    meta = study.read(folder / "settings.json")
    record = torch.load(file, map_location="cpu", weights_only=True)
    state = record.pop("state")
    require(
        meta == {**record, "sha256": sha(file)}
        and record["plan_sha256"] == sha(folder / "plan.txt") == PLAN
        and record["training"] == study.identity(work)
        and record["parent"] == study.PARENT
        and record["context"] == sha(work / "fit/context.pt"),
        "Changed edge study",
    )
    return restore_state(edge.EdgeHead(), state), meta


def adjusted(head, mode, context, rows, visual, sizes):
    z, _ = context(rows, visual)
    logits = head(rows.flatten(0, 1), visual.flatten(0, 1))
    correction = edge.offsets(logits, mode).reshape(*rows.shape[:2], 4)
    return model.results(rows, (z, correction), sizes, "joint")


def outputs(head, mode, context, frames, q, v):
    for i in range(0, len(q), 16):
        keys = frames[i : i + 16]
        with torch.inference_mode():
            boxes = adjusted(
                head,
                mode,
                context,
                q[i : i + 16],
                v[i : i + 16],
                [(w, h) for _, w, h in keys],
            )
        for (k, _, _), d in zip(keys, boxes, strict=True):
            yield k, d


def better(new, control):
    return all(new[k] > control[k] for k in ("AP", "AP75"))


def compare(work, root, part, modes):
    keys = data.records(root, part)
    desc, q, v = data.cached(work / "cache", part, keys)
    context, digest = study.load_head(work, "context", desc)
    head, meta = load(work)
    folder = work / "edges"
    before = work / part / "context-scores"
    ref = study.read(before / "report.json")
    require(
        ref["checkpoint_sha256"] == digest == meta["context"]
        and ref["predictions_sha256"] == sha(before / "predictions.jsonl")
        and ref["cache_sha256"] == sha(work / "cache" / part / "manifest.json")
        and ref["arm"] == "context-scores"
        and ref["split"] == part,
        "Expected frozen context scores",
    )
    print(part, "context-scores", ref["metrics"], flush=True)
    runs = {}
    for mode in modes:
        report = score.evaluate(
            root,
            part,
            outputs(head, mode, context, keys, q, v),
            folder / part / mode,
            {
                "checkpoint_sha256": meta["sha256"],
                "parent_sha256": desc["parent"],
                "mode": mode,
                "context_sha256": digest,
                "plan_sha256": PLAN,
                "parameters": 9838084 + model.count(context) + model.count(head),
            },
        )
        runs[mode] = report["metrics"]
        print(part, mode, runs[mode], flush=True)
    name = min(modes, key=lambda k: (-runs[k]["AP"], k))
    record = {
        "winner": name,
        "eligible": better(runs[name], ref["metrics"]),
        "arm_metrics": runs,
        "reference": ref["metrics"],
        "plan": PLAN,
        "edge": meta["sha256"],
        "context": digest,
    }
    if part == "reserve":
        record["dev_lock"] = sha(folder / "dev.json")
    write_json(folder / (part + ".json"), record)
    return record


def screen(work, root):
    dev = compare(work, root, "dev", edge.MODES)
    result = (
        compare(work, root, "reserve", (dev["winner"],)) if dev["eligible"] else dev
    )
    print(result["winner"], result["eligible"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "screen"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.action == "fit":
        fit(args.root, args.work)
    else:
        screen(args.work, args.root)
