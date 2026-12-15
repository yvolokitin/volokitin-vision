"""Reproduce the two VV Query screens using only cached train and dev artifacts.

Run with --root COCO --run QUERY to verify an existing locked.json. For a new
experiment, export the winning series' model.pt and use --write before opening
the reserve. The command never evaluates the reserve or validation split.
"""

import argparse
import json
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tools.night09 import sha

from . import query_bundle as bundle
from . import query_fit as fit
from . import query_source as source
from .field32_bootstrap import require
from .field_dev import prepare
from .query_head import KINDS

PLAN = "945fb947ebf31d3583122b8e25071bc80e5739601e112c180fd9febf6ecb81ec"
# source.sample(original_train2017, "train", 12288), seed 5201, in draw order.
TRAIN_IDS = "1d53bfece9066b226f257e67eb9a01ef2c17942babd789bcde20b350522c54f0"
SIDES = (640, 704, 768, 832)
SERIES = {"first": ("cache", 100), "complete": ("full", 300)}


def _read(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f"Duplicate field in {path}")
        return obj

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def _best(scores, options):
    require(
        set(scores) == set(options)
        and all(type(v) in (float, int) and 0 <= v <= 100 for v in scores.values()),
        "Expected all development AP values in [0,100]",
    )
    return min(options, key=lambda k: (-scores[k], k))


def _replay(ds, features, kind, head=None, saved=None):
    # Regenerate outputs from actual model tensors. No metrics from choice.json
    # or the cached summaries enter the ranking.
    with TemporaryDirectory() as work, redirect_stdout(sys.stderr):
        out = Path(work) / "replay"
        fit.score(ds, head, features, kind, out)
        report = _read(out / "report.json")
    if saved is not None:
        require(
            _read(saved / "report.json") == report
            and sha(saved / "predictions.jsonl") == report["predictions_sha256"],
            f"Different development predictions or scores in {saved}",
        )
    return report


def _controls(run, ds):
    scores = {}
    for side in SIDES:
        manifest, x = fit.cache(run / "cache", "dev", side, ds.ids)
        replay = _replay(ds, x, "control")
        require(
            all(replay[k] == manifest[k] for k in ("metrics", "by_category")),
            f"Donor control changed at {side}",
        )
        scores[side] = replay["metrics"]["AP"]
    side = _best(scores, SIDES)
    expected = {"side": side, "dev_AP": {str(k): v for k, v in scores.items()}}
    require(_read(run / "side.json") == expected, "Different side selection")
    return side, scores[side]


def _head(folder, kind, train):
    file = folder / f"{kind}.pt"
    digest = sha(file)
    head, saved = fit.restore(file)
    saved.pop("state")
    require(
        _read(folder / f"{kind}.json") == {**saved, "sha256": digest}
        and saved["kind"] == kind
        and saved["side"] == train["side"]
        and saved["seed"] == source.SEED
        and saved["image_sha"] == TRAIN_IDS
        and saved["training_images"] == 12288
        and saved["cache_sha"] == train["sha256"]
        and saved["head_parameters"] == sum(p.numel() for p in head.parameters())
        and saved["trainable"]
        == sum(p.numel() for p in head.parameters() if p.requires_grad)
        # The original 100-query run predates this metadata field.
        and saved.get("queries_per_image", 100) == train["queries"]
        and len(saved["loss"]) == 6
        and all(math.isfinite(v) for v in saved["loss"]),
        f"Unexpected training record for {file}",
    )
    return head, digest


def _series(run, ds, name, side, control):
    cache, count = SERIES[name]
    folder = run / name
    train, _ = fit.cache(run / cache, "train", side)
    require(
        train["queries"] == count and train["id_digest"] == TRAIN_IDS,
        f"Wrong training selection or query count for {name}",
    )
    dev, features = fit.cache(run / cache, "dev", side, ds.ids)
    require(
        dev == _read(run / "cache" / f"dev-{side}" / "manifest.json"),
        "Different development cache across series",
    )
    scores, hashes = {}, {}
    semantic = fit.semantic(run / "origin")
    for kind in KINDS:
        head, hashes[kind] = _head(folder, kind, train)
        require(
            all(
                torch.equal(v, semantic[k])
                for k, v in head.semantic.state_dict().items()
            ),
            f"Changed frozen projection in {name}/{kind}",
        )
        replay = _replay(ds, features, kind, head, folder / "dev" / kind)
        scores[kind] = replay["metrics"]["AP"]
    primary = _best(scores, KINDS)
    result = {
        "side": side,
        "scores": scores,
        "primary": primary,
        "sha256": hashes[primary],
        "dev_control": control,
        "origin": source.WEIGHTS,
    }
    require(_read(folder / "choice.json") == result, f"Changed choice in {name}")
    return result


def winner(choices):
    """Compare unrounded AP, then prefer the full-query series at exact ties."""
    require(set(choices) == set(SERIES), "Need both series")
    control = choices["first"]["dev_control"]
    require(
        type(control) in (float, int)
        and 0 <= control <= 100
        and control == choices["complete"]["dev_control"],
        "Different donor controls",
    )
    scores = {}
    for name, info in choices.items():
        kind = _best(info["scores"], KINDS)
        require(kind == info["primary"], "Incorrect primary")
        scores[name] = info["scores"][kind]
    selected = max(scores, key=lambda k: (scores[k], k == "complete"))
    require(scores[selected] > control, "No dev gain")
    return selected


def _checkpoint(run, name, choice):
    folder = run / name
    file = folder / "model.pt"
    digest = sha(file)
    saved = bundle.load(file, "cpu")
    selected = folder / (choice["primary"] + ".pt")
    require(sha(selected) == choice["sha256"], "Selected head changed")
    head, _ = fit.restore(selected)
    expected = bundle.QueryDetector(
        source.load_source(run / "origin", "cpu"), head, choice["side"]
    )
    state = saved.state_dict()
    require(
        saved.side == choice["side"]
        and saved.kind == choice["primary"]
        and all(
            torch.equal(value, state[key])
            for key, value in expected.state_dict().items()
        )
        and sha(file) == digest,
        "Standalone checkpoint differs from selected head or original donor",
    )
    return digest


def select(run, root):
    require(sha(run / "plan.txt") == PLAN, "Changed experiment plan")
    ds = prepare(root, "dev")
    side, control = _controls(run, ds)
    choices = {k: _series(run, ds, k, side, control) for k in SERIES}
    selected = winner(choices)
    return {
        "choices": choices,
        "selected": selected,
        "checkpoint_sha256": _checkpoint(run, selected, choices[selected]),
        "plan_sha256": PLAN,
    }


def lock(run, root, *, write=False):
    path = run / "locked.json"
    if write:
        require(not path.exists(), "Use a fresh run or verify the existing lock")
        require(not any(run.glob("*/reserve*")), "Reserve already opened")
    result = select(run, root)
    if write:
        require(not any(run.glob("*/reserve*")), "Reserve opened during replay")
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2, allow_nan=False)
    else:
        require(_read(path) == result, "Selection differs from locked.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    json.dump(
        lock(args.run, args.root, write=args.write),
        sys.stdout,
        indent=2,
        allow_nan=False,
    )
