"""Pack the selected VV Field edge decoder with its frozen parent for offline use."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tools.night09 import sha
from volokitin_vision.export.files import validate_paths

from . import field_decoder_bundle as bundle
from . import field_decoder_study as study
from . import field_edge as edge
from . import field_edge_study as experiment
from .field32_bootstrap import require
from .field_decoder_fit import EDGE_FORMAT
from .field_decoder_live import _ap, _confirmed, _protocol, _read


def approved(work, meta):
    folder = work / "edges"
    dev = _read(folder / "dev.json")
    reserve = _read(folder / "reserve.json")
    require(
        set(dev["arm_metrics"]) == set(edge.MODES)
        and reserve["dev_lock"] == sha(folder / "dev.json"),
        "Expected the original edge selection",
    )
    name = min(edge.MODES, key=lambda k: (-dev["arm_metrics"][k]["AP"], k))
    for part, lock, modes in (("dev", dev, edge.MODES), ("reserve", reserve, (name,))):
        base = _read(work / part / "context-scores" / "report.json")
        require(
            _protocol(base, part)
            and base.get("maxDets") == 100
            and base.get("parent_sha256") == study.PARENT
            and all(_ap(base.get("metrics", {}).get(k)) for k in ("AP", "AP75"))
            and base["metrics"] == lock["reference"]
            and base["checkpoint_sha256"] == meta["context"]
            and lock["winner"] == name
            and lock["eligible"] is True
            and experiment.better(lock["arm_metrics"][name], base["metrics"])
            and lock["edge"] == meta["sha256"]
            and lock["context"] == meta["context"]
            and lock["plan"] == experiment.PLAN
            and set(lock["arm_metrics"]) == set(modes),
            "Failed confirmation",
        )
        for mode in modes:
            path = folder / part / mode
            r = _read(path / "report.json")
            require(
                _protocol(r, part)
                and r.get("maxDets") == 100
                and r.get("parent_sha256") == study.PARENT
                and all(_ap(r.get("metrics", {}).get(k)) for k in ("AP", "AP75"))
                and r["mode"] == mode
                and r["split"] == part
                and r["plan_sha256"] == experiment.PLAN
                and r["checkpoint_sha256"] == meta["sha256"]
                and r["context_sha256"] == meta["context"]
                and r["predictions_sha256"] == sha(path / "predictions.jsonl")
                and r["metrics"] == lock["arm_metrics"][mode],
                "Changed edge score or stream",
            )
    return name


def export(work, parent, output):
    edge_head, meta = experiment.load(work)
    validate_paths([parent, work / "fit/context.pt", work / "edges/edge.pt"], [output])
    require(
        sha(parent) == study.PARENT
        and _confirmed(work) == ("context", "scores", meta["context"]),
        "Wrong parent or context head",
    )
    mode = approved(work, meta)
    info = _read(work / "fit/context.json")
    score_head, _ = study.load_head(
        work, "context", {"parent": study.PARENT, "recipe": info["recipe"]}
    )
    state = score_head.state_dict()
    state.update({"edge." + k: v for k, v in edge_head.state_dict().items()})
    record = {
        "format": EDGE_FORMAT,
        "kind": "context",
        "edge_mode": mode,
        "parent_sha256": study.PARENT,
        "context_sha256": meta["context"],
        "edge_sha256": meta["sha256"],
        "recipe": info["recipe"],
        "plan_sha256": experiment.PLAN,
        "state": state,
    }
    with TemporaryDirectory() as temp:
        file = Path(temp) / "head.pt"
        with file.open("xb") as f:
            torch.save(record, f)
        return bundle.export(parent, file, "joint", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "parent", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    print(export(args.work, args.parent, args.output))
