"""One-view VV Field latency on the original 128-image COCO timing cohort.

The first time-candidates run cycled through the six permutations of parent,
letterbox100 and compact100. Replace letterbox100 with context-scores or edge-mean and
keep the parent and compact100 slots, four warmups, reverse pass and cutoff.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch

from volokitin_vision.export import write_json
from volokitin_vision.export.files import validate_paths

from . import field_candidate, field_decoder_bundle
from .field32_bootstrap import require, sha
from .field_edge import EdgeDecoder

NAMES_SHA = "0902b484a0575fae5614c39df5ae7d2191d9d94d4e7f33762ee1a09aabbee68b"
PARENT = "777991c5ec4273ffa0a0a4fb9cfc7be3d33ec94added161d08820c273b3fcf2a"
COMPACT = "a7b61d6d5abd2ea48518e3eafb812f559ffa9d97d090d9ee627121269bd149d7"
CONTEXT = "ccfc61a09ed6f808d47da556c2f7813fb35b5bb01e3cdcce673e1a8ea1afa73c"
EDGE = "796e0c49acda18150e2a26356bc8477f980f613a8ab6287020850860cf4a2c42"
COMPACT_ZIP = "7b49f87f73ae7e8d541a90e0b99b9a67c6ab3c5cca85b7143e8cb7e753bbfab5"
ZIP_HEADS = {
    "8c625ee5ca38c5c43243703cf7d60dc66e42bfa664aac42c69d2b7b6242b7916": CONTEXT,
    "b5b9b2d8ed6232fbd095e5b0c3546e9868080a7dab174d63c89c3e7fa82a3bb4": EDGE,
}


def _selection(paths):
    return hashlib.sha256("\n".join(p.name for p in paths).encode()).hexdigest()


def cohort(root):
    paths = sorted((Path(root) / "val2017").glob("[0-9]*.jpg"))[:128]
    require(
        len(paths) == 128 and _selection(paths) == NAMES_SHA,
        "Expected the original 128 COCO timing images",
    )
    return paths


def compare(context, compact, paths, device):
    """Apply the same timer as field_candidate, with one shared JPEG decode."""
    paths = list(paths)
    require(
        len(paths) >= 4 and len({p.name for p in paths}) == len(paths),
        "Expected at least four distinct filenames",
    )
    is_edge = isinstance(context.head, EdgeDecoder)
    if is_edge:
        require(
            context.head.rule == "mean" and context.params == 9_987_081,
            "Expected the selected mean edge decoder",
        )
    mode, head, key = (
        ("joint", EDGE, "edge-mean")
        if is_edge
        else ("scores", CONTEXT, "context-scores")
    )
    require(
        context.kind == "context"
        and context.mode == context.meta["mode"] == mode
        and context.meta["head"] == head
        and compact.meta["mode"] == "compact100"
        and compact.meta["head"] == COMPACT,
        f"Expected the selected {key} and compact100 heads",
    )
    for model in (context, compact):
        require(
            model.parent.weights_sha256 == model.meta["parent"] == PARENT
            and model.parent.device == device
            and not model.parent.net.training
            and not model.head.training,
            "Expected inference on the requested device with Wide-Rank",
        )
    # Both predictors synchronize on the same device. Keep raw bundle modes
    # untouched and use the fully qualified decoder name for the timing rows.
    report = field_candidate.compare(context, compact, paths)
    report["summary"][key] = report["summary"].pop(context.mode)
    for row in report["rows"]:
        if row["model"] == context.mode:
            row["model"] = key
    require(
        len(report["rows"]) == len(paths) * 6
        and set(report["summary"]) == {"parent", "compact100", key}
        and all(r["frames"] == len(paths) * 2 for r in report["summary"].values())
        and report["repeats"] == 2
        and report["warmup_per_repeat"] == 4
        and report["score"] == 0.25,
        "Unexpected timing protocol",
    )
    report.update(
        device=device,
        platform=platform.platform(),
        torch_threads=torch.get_num_threads(),
        selection_sha256=_selection(paths),
        parameters={
            "parent": sum(p.numel() for p in context.parent.net.parameters()),
            "compact100": compact.params,
            key: context.params,
        },
        protocol="time-candidates/1",
        included="One RGB image to filtered boxes, including device synchronization",
        excluded="Checkpoint loading, JPEG decoding, warmups and file output",
    )
    return report


def measure(checkpoint, compact, paths, device, *, smoke=False):
    """CPU smoke uses local development JPEGs and cannot claim cohort timing."""
    paths = list(paths)
    require(
        (smoke and device == "cpu")
        or (not smoke and len(paths) == 128 and _selection(paths) == NAMES_SHA),
        "Expected the fixed timing cohort or a CPU smoke run",
    )
    digests = sha(checkpoint), sha(compact)
    require(
        digests[0] in ZIP_HEADS and digests[1] == COMPACT_ZIP,
        "Unexpected timing archive SHA-256",
    )
    images = {p.name: sha(p) for p in paths}
    model = field_decoder_bundle.load(checkpoint, device)
    require(
        model.meta["head"] == ZIP_HEADS[digests[0]],
        "Decoder head does not match timing archive",
    )
    baseline = field_candidate.load(compact, device)
    report = compare(model, baseline, paths, device)
    require(
        (sha(checkpoint), sha(compact)) == digests
        and images == {p.name: sha(p) for p in paths},
        "Timing inputs changed",
    )
    report.update(
        smoke=smoke,
        sha256=digests[0],
        compare_sha256=digests[1],
        images_sha256=images,
    )
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "compact", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    validate_paths([args.compact, args.checkpoint], [args.output])
    torch.set_num_threads(1)
    report = measure(args.checkpoint, args.compact, cohort(args.root), args.device)
    write_json(args.output, report)
    print(json.dumps(report["summary"], allow_nan=False))


if __name__ == "__main__":
    main()
