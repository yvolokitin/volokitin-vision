"""Screen on development, freeze one candidate and confirm it on held-out training images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tools.night09 import sha
from volokitin_vision.export import write_json

from . import field51, field_dev
from . import field_decoder as model
from . import field_decoder_data as data
from . import field_decoder_score as score
from .field32_bootstrap import predictions, require
from .field_decoder_fit import PLAN, restore

PARENT = "777991c5ec4273ffa0a0a4fb9cfc7be3d33ec94added161d08820c273b3fcf2a"
QUALITY = "a7b61d6d5abd2ea48518e3eafb812f559ffa9d97d090d9ee627121269bd149d7"
ARMS = {f"{kind}-{mode}": (kind, mode) for kind in model.KINDS for mode in model.MODES}
CONTROLS = ("compact", "compact100")


def read(path):
    return json.loads(path.read_bytes())


def identity(work):
    require(sha(work / "plan.txt") == PLAN, "Wrong registered study")
    return sha(work / "cache/train/manifest.json")


def load_head(work, kind, meta):
    folder = work / "fit"
    file = folder / (kind + ".pt")
    digest = sha(file)
    record = read(folder / (kind + ".json"))
    require(
        record["sha256"] == digest
        and record["plan_sha256"] == PLAN
        and record["train_manifest_sha256"] == identity(work)
        and record["parent_sha256"] == PARENT
        and record["kind"] == kind,
        "Wrong training run",
    )
    net = restore(file, meta["parent"], meta["recipe"])
    require(net.kind == kind, "Different model kind")
    return net, digest


def controls(frames, queries, quality):
    for (key, _, _), q in zip(frames, queries.numpy(), strict=True):
        q = q[q[:, 5] > 0][:100]
        d = q[:, :6].copy()
        if quality is not None:
            d = field51.rerank(quality, d, q[:, 6:])
        yield key, d


def predicted(frames, queries, visual, head, mode):
    for i in range(0, len(frames), 16):
        keys = frames[i : i + 16]
        rows = queries[i : i + 16]
        sizes = [(w, h) for _, w, h in keys]
        with torch.inference_mode():
            boxes = model.results(rows, head(rows, visual[i : i + 16]), sizes, mode)
        for row, d in zip(keys, boxes, strict=True):
            yield row[0], d


def measure(args, part, arms):
    work = args.work
    frames = data.records(args.root, part)
    meta, q, v = data.cached(work / "cache", part, frames)
    require(
        meta["parent"] == PARENT and sha(args.quality) == QUALITY,
        "Expected matching Compact100 input",
    )
    for arm in arms:
        quality = None
        if arm in CONTROLS:
            digest = PARENT
            extra = 0
            if arm == "compact100":
                quality = field51.restore(args.quality, PARENT, meta["recipe"])
                digest = QUALITY
                extra = model.count(quality)
            stream = controls(frames, q, quality)
        else:
            kind, mode = ARMS[arm]
            head, digest = load_head(work, kind, meta)
            extra = model.count(head)
            stream = predicted(frames, q, v, head, mode)
        report = score.evaluate(
            args.root,
            part,
            stream,
            work / part / arm,
            {
                "arm": arm,
                "checkpoint_sha256": digest,
                "parameters": 9838084 + extra,
                "parent_sha256": PARENT,
                "device": meta["device"],
                "recipe": meta["recipe"],
                "plan_sha256": PLAN,
                "cache_sha256": sha(work / "cache" / part / "manifest.json"),
            },
        )
        print(part, arm, report["metrics"], flush=True)


def verified_metrics(folder, ds, report):
    rows = predictions(
        folder / "predictions.jsonl", ds.gt, report["predictions_sha256"]
    )
    metrics, per_class = field_dev._score(ds.gt, rows)
    require(
        report["metrics"] == metrics
        and report["by_category"] == per_class
        and 0 <= metrics["AP"] <= 100,
        "Reported development results disagree with COCOeval",
    )
    return metrics


def decision(work, root):
    records = {}
    ds = field_dev.prepare(root)
    protocol = field_dev.describe(ds)
    for arm in (*CONTROLS, *ARMS):
        folder = work / "dev" / arm
        report = read(folder / "report.json")
        digest = QUALITY if arm == "compact100" else PARENT
        if arm in ARMS:
            digest = sha(work / "fit" / (ARMS[arm][0] + ".pt"))
        require(
            all(report.get(k) == v for k, v in protocol.items())
            and report["plan_sha256"] == PLAN
            and report["checkpoint_sha256"] == digest
            and report["arm"] == arm
            and report["split"] == "dev"
            and report["parent_sha256"] == PARENT
            and report["predictions_sha256"] == sha(folder / "predictions.jsonl")
            and report["cache_sha256"] == sha(work / "cache/dev/manifest.json"),
            "Changed dev outputs",
        )
        measured = verified_metrics(folder, ds, report)
        records[arm] = {
            "AP": measured["AP"],
            "report": sha(folder / "report.json"),
            "checkpoint": digest,
        }
    winner = min(ARMS, key=lambda k: (-records[k]["AP"], k))
    return {
        "plan": PLAN,
        "training": identity(work),
        "records": records,
        "winner": winner,
        "eligible": records[winner]["AP"] > records["compact100"]["AP"],
    }


def run(args):
    work = args.work
    lock = work / "selection.json"
    if args.action == "controls":
        measure(args, "dev", CONTROLS)
    elif args.action in model.KINDS:
        measure(
            args, "dev", [arm for arm, (kind, _) in ARMS.items() if kind == args.action]
        )
    elif args.action == "select":
        require(
            not lock.exists() and not (work / "cache/reserve").exists(),
            "Selection already made or reserve opened",
        )
        result = decision(work, args.root)
        write_json(lock, result)
        print(result["winner"], result["eligible"])
    else:
        selected = read(lock)
        require(
            selected == decision(work, args.root) and selected["eligible"],
            "No eligible locked winner",
        )
        winner = selected["winner"]
        measure(args, "reserve", (*CONTROLS, winner))
        report = score.bootstrap(
            args.root, "reserve", work / "reserve/compact100", work / "reserve" / winner
        )
        require(
            report["candidate_source"]["checkpoint_sha256"]
            == selected["records"][winner]["checkpoint"],
            "Wrong confirmation checkpoint",
        )
        report.update(winner=winner, selection=sha(lock), eligible=report["delta"] > 0)
        write_json(work / "confirmation.json", report)
        print(winner, report["delta"], report["interval95"], report["eligible"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("controls", *model.KINDS, "select", "confirm")
    )
    for name in ("work", "root", "quality"):
        parser.add_argument("--" + name, type=Path, required=True)
    torch.set_num_threads(3)
    run(parser.parse_args())
