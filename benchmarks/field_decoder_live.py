"""Full, single-view validation of an exported VV Field decoder in a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from PIL import Image

from tools.fieldnext_split import SELECTION_SHA256, TRAIN_SHA256
from tools.night09 import sha

from . import field_decoder_bundle as bundle
from . import field_decoder_score as score
from .field32_bootstrap import require, sample_counts
from .field_decoder_study import ARMS, CONTROLS, PARENT, PLAN, QUALITY
from .field_dev import SPLITS


def _read(path):
    def unique(items):
        record = dict(items)
        require(len(items) == len(record), f"Duplicate field in {path}")
        return record

    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or invalid study record: {path}")
    record = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(isinstance(record, dict), f"Expected an object in {path}")
    return record


def _ap(value):
    return type(value) in (float, int) and 0 <= value <= 100


def _protocol(info, part):
    frames, classes = (512, 79) if part == "dev" else (1654, 80)
    return (
        info.get("split") == part
        and info.get("frames") == frames
        and info.get("evaluated_classes") == classes
        and info.get("category") == "COCO-80"
        and info.get("labels_sha256") == TRAIN_SHA256
        and info.get("holdout_sha256") == SELECTION_SHA256
        and info.get("selection_sha256") == SPLITS[part]
    )


def _report(work, part, arm, checkpoint):
    folder = work / part / arm
    path = folder / "report.json"
    info = _read(path)
    predictions = sha(folder / "predictions.jsonl")
    require(isinstance(info.get("metrics"), dict), f"Missing metrics in {path}")
    ap = info["metrics"].get("AP")
    require(
        _protocol(info, part)
        and info.get("maxDets") == 100
        and info.get("arm") == arm
        and info.get("parent_sha256") == PARENT
        and info.get("plan_sha256") == PLAN
        and info.get("checkpoint_sha256") == checkpoint
        and info.get("predictions_sha256") == predictions
        and info.get("cache_sha256") == sha(work / "cache" / part / "manifest.json")
        and _ap(ap),
        f"Changed {part} report or predictions for {arm}",
    )
    return ap, sha(path), predictions


def _confirmed(work):
    """Verify the frozen choice and its paired confirmation without reading val."""
    lock = work / "selection.json"
    selected = _read(lock)
    records = selected.get("records")
    require(
        sha(work / "plan.txt") == selected.get("plan") == PLAN
        and selected.get("training") == sha(work / "cache/train/manifest.json")
        and selected.get("eligible") is True
        and isinstance(records, dict)
        and set(records) == {*CONTROLS, *ARMS},
        "Expected a complete locked selection",
    )
    checkpoints = {"compact": PARENT, "compact100": QUALITY}
    for arm, (kind, _) in ARMS.items():
        checkpoints[arm] = sha(work / "fit" / (kind + ".pt"))
    for arm, digest in checkpoints.items():
        ap, report, _ = _report(work, "dev", arm, digest)
        require(
            records[arm] == {"AP": ap, "report": report, "checkpoint": digest},
            f"Changed selection record for {arm}",
        )
    name = min(ARMS, key=lambda a: (-records[a]["AP"], a))
    require(
        name == selected.get("winner")
        and records[name]["AP"] > records["compact100"]["AP"],
        "Expected the best eligible development candidate",
    )

    confirmation = _read(work / "confirmation.json")
    weights = sample_counts(1654, 1000, 20261215)
    require(
        _protocol(confirmation, "reserve")
        and confirmation.get("selection") == sha(lock)
        and confirmation.get("winner") == name
        and confirmation.get("eligible") is True
        and confirmation.get("metric") == "AP"
        and confirmation.get("draws") == 1000
        and confirmation.get("seed") == 20261215
        and confirmation.get("generator") == "PCG64"
        and confirmation.get("weights_sha256")
        == hashlib.sha256(weights.astype("<i4", copy=False).tobytes()).hexdigest(),
        "Expected the registered reserve confirmation",
    )
    scores = {}
    for key, arm in (("base", "compact100"), ("candidate", name)):
        digest = checkpoints[arm]
        ap, _, predictions = _report(work, "reserve", arm, digest)
        scores[key] = ap
        require(
            confirmation.get(f"{key}_source")
            == {"checkpoint_sha256": digest, "predictions_sha256": predictions}
            and _ap(confirmation.get(key))
            and math.isclose(confirmation[key], ap, abs_tol=1e-9, rel_tol=0),
            f"Reserve confirmation disagrees with {arm}",
        )
    delta = confirmation.get("delta")
    require(
        _ap(delta)
        and delta > 0
        and scores["candidate"] > scores["base"]
        and delta == confirmation["candidate"] - confirmation["base"],
        "Expected the locked positive confirmation",
    )
    kind, mode = ARMS[name]
    return kind, mode, checkpoints[name]


def export_selected(work, parent, output):
    """Refuse to promote an alternate head or a failed confirmation."""
    require(sha(parent) == PARENT, "Expected the registered parent")
    kind, mode, _ = _confirmed(work)
    return bundle.export(parent, work / "fit" / (kind + ".pt"), mode, output)


def live(model, root):
    gt, _ = score._dataset(root, "val2017")
    start = time.monotonic()
    count = 0

    def track(module, ins, out):
        nonlocal count
        count += len(ins[0])

    hook = model.parent.net.stem.register_forward_hook(track)
    try:
        for index, k in enumerate(gt.ids, 1):
            with Image.open(root / "val2017" / f"{k:012d}.jpg") as frame:
                rgb = frame.convert("RGB")
            info = gt.gt.imgs[k]
            require(
                rgb.size == (info["width"], info["height"]), "Unexpected frame size"
            )
            rows = model.predict_frame(rgb, 0.0)
            require(count == index, "Expected exactly one image pass")
            if index % 250 == 0:
                print(index, round(time.monotonic() - start, 1), flush=True)
            yield k, rows
        require(count == 5000, "Missing validation images")
    finally:
        hook.remove()


def evaluate(implementation, root, checkpoint, device, output):
    digest = sha(checkpoint)
    model = implementation.load(checkpoint, device)
    require(
        model.parent.weights_sha256 == PARENT and digest == sha(checkpoint),
        "Parent mismatch",
    )
    # A standalone ZIP can travel without study files. Inside the experiment,
    # require the same head AND output mode that passed the reserve gate.
    work = Path(checkpoint).parent
    records = [work / f for f in ("selection.json", "confirmation.json")]
    if implementation is bundle and any(p.exists() or p.is_symlink() for p in records):
        kind, mode, head = _confirmed(work)
        require(
            model.kind == kind and model.mode == mode and model.meta["head"] == head,
            "The decoder differs from the confirmed model or scoring mode",
        )
    report = score.evaluate(
        root,
        "val2017",
        live(model, root),
        output,
        {
            "checkpoint_sha256": digest,
            "parent_sha256": PARENT,
            "device": device,
            "torch": str(torch.__version__),
            "parameters": model.params,
            "recipe": {
                "input": model.parent.recipe,
                "format": implementation.FORMAT,
                "config": model.meta,
            },
            "forward_images": 5000,
            "batch": 1,
        },
    )
    print(report["metrics"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    opts = parser.add_subparsers(dest="action", required=True)
    pack = opts.add_parser("export")
    for name in ("work", "parent", "output"):
        pack.add_argument("--" + name, type=Path, required=True)
    measure = opts.add_parser("evaluate")
    for name in ("checkpoint", "root", "output"):
        measure.add_argument("--" + name, type=Path, required=True)
    measure.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.action == "export":
        print(export_selected(args.work, args.parent, args.output))
    else:
        evaluate(bundle, args.root, args.checkpoint, args.device, args.output)


if __name__ == "__main__":
    main()
