"""Recompute Field Next COCO AP on the Mac. Never import or execute a returned model."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

from tools import fieldnext_kit as kit
from tools import fieldnext_split as split
from tools import fieldnext_verify as verify
from tools import pack_cocolab
from tools import verify_cocolab as audit
from tools.field_runtime import encode, read, sha
from tools.verify_cocolab import parse, require

RELEASE = "960e8804e4d59ada3e230c12e92d902cf72db38adac13ed3220b62dde95f3f28"
SCREEN_MANIFEST = "8d09dab71cd7f7270c606f7fadb8f3e702621c0853fe37344b85141587903b27"
STAGES = {
    "screen": ([115753, 831531], SCREEN_MANIFEST),
    "final": ([118253, 849779], pack_cocolab.MANIFEST),
}


def train_panel(root, labels):
    source = root / "annotations/instances_train2017.json"
    require(
        sha(source) == split.TRAIN_SHA256, "Expected original COCO training annotations"
    )
    data = read(source)
    chosen = set(split.holdout_ids(data))
    return SimpleNamespace(
        imgs={item["id"]: item for item in data["images"] if item["id"] in chosen},
        cats=labels.cats,
    )


def validate_options(raw, row, root, panel):
    stage, variant = kit.job_key(row["job"])
    item = parse(raw)
    expected = split.schedule(stage, variant)
    del expected["workers"]
    counts, manifest = STAGES[stage]
    ids = sorted(panel.cats)
    expected.update(
        root=root,
        coco=str(PurePosixPath(root) / "train2017"),
        subset=None,
        cache=None,
        smoke=False,
        coco_crops="paired",
        device="cuda",
        trial_id=row["trial_id"],
        sha256=item["sha256"],
        training={"coco80": counts},
        heldout=sorted(panel.imgs) if stage == "screen" else [],
        category_ids=ids,
        names=[panel.cats[i]["name"] for i in ids],
        manifest=manifest,
    )
    require(
        encode(item) == encode(expected)
        and all(
            re.fullmatch(r"[a-f0-9]{64}", v)
            for v in (row["source_sha256"], item["sha256"])
        ),
        "Changed fit or model-selection split",
    )
    return expected


def validate_training(raw, settings, duration):
    n, save, lr = (settings[k] for k in ("steps", "save", "lr"))
    required = {1, n} | set(range(25, n + 1, 25)) | set(range(save, n + 1, save))
    last, elapsed = 0, 0.0
    require(raw.endswith(b"\n"), "Truncated training log")
    for line in raw.splitlines():
        item = parse(line)
        s = item["step"]
        require(
            type(s) is int and last < s <= n and (s in required or (s - 1) % save == 0),
            "Unexpected training log step",
        )
        expected = (
            lr
            * min(1.0, 0.1 + s / min(200, n * 0.1))
            * (0.56 + 0.44 * math.cos(math.pi * (s - 1) / n))
        )
        require(
            all(audit.number(item[key]) for key in ("lr", "seconds", "loss"))
            and math.isclose(item["lr"], expected, rel_tol=1e-12)
            and item["loss"] >= 0
            and elapsed < item["seconds"] <= duration,
            f"Wrong learning rate, loss or timing at {s}",
        )
        required.discard(s)
        last, elapsed = s, item["seconds"]
    require(not required, "Missing optimizer steps")
    return elapsed


def validate_history(files, rows, identity, labels, panel):
    history = audit.runs_history(parse(files["runs.json"]), identity)
    checks = {}
    for name, data, duration in audit.check_workers(rows, history):
        row = rows[name]
        screen = kit.job_key(name)[0] == "screen"
        cohort = panel if screen else labels
        audit.check_classes(row["evaluation"], cohort)
        options = validate_options(files[f"{name}/fit/options.json"], row, data, cohort)
        checks[name] = {
            "parameters": row["parameters"],
            "uuid": row["uuid"],
            "parent_sha256": options["sha256"],
            "training_seconds": validate_training(
                files[f"{name}/fit/loss.jsonl"], options, duration
            ),
            "speed": audit.timing(files[f"{name}/speed.json"], row, cohort),
            "split": row["evaluation"]["split"],
            "reported": row["evaluation"]["metrics"],
        }
    first_final = min(
        audit.timestamp(row["attempt_start"])
        for k, row in rows.items()
        if k.startswith("final-")
    )
    last_screen = max(
        audit.timestamp(row["finish"])
        for k, row in rows.items()
        if k.startswith("screen-")
    )
    require(last_screen <= first_final, "Screen still running during a final trial")
    return checks


def check_model(blob, row, app):
    with ZipFile(app) as z:
        code = {
            k: z.read(k)
            for k in z.namelist()
            if k.startswith("volokitin_vision/") or k == "LICENSE"
        }
        code["field_transport.py"] = z.read("tools/pack_field32.py")
        code["__main__.py"] = (
            b"from field_transport import launch\nraise SystemExit(launch())\n"
        )
        wheel = z.read("source-wheel.sha256").decode("ascii")
    contents = audit.unpack(blob, code.keys() | {"weights.bin", "manifest.json"})
    require(
        all(contents[k] == v for k, v in code.items()),
        "Returned code differs from the original kit",
    )
    require(
        parse(contents["manifest.json"])
        == {
            "format": "vv-field-transport/1",
            "source_sha256": row["source_sha256"],
            "payload_sha256": pack_cocolab.digest(contents["weights.bin"]),
            "architecture": "vv-field-wide/1",
            "wheel_sha256": wheel,
            "recipe_sha256": pack_cocolab.digest(encode(kit.RECIPES)),
            "step": row["checkpoint_step"],
        },
        "Unexpected exported model metadata",
    )


def replay(results, model, root, output, app, identity=RELEASE, artifacts=()):
    require(
        not output.exists() and not output.is_symlink(),
        "Expected a new output directory",
    )
    require(
        sha(app) == identity and kit.check(app) == identity,
        "Wrong original kit SHA-256",
    )
    raw = audit.file_data(results)
    files, selection, rows = verify.read_results(raw, identity)
    labels = audit.load_labels(root)
    checks = validate_history(files, rows, identity, labels, train_panel(root, labels))
    leader = selection["primary"]
    streams = {leader: files[verify.PROOF]}
    models = []
    names = {
        f"VV-COCO-{kit.job_key(n)[1]}.{suffix}": n
        for n in selection["finalists"]
        for suffix in ("zip", "bin")
    }
    for path in (model, *artifacts):
        if path == model:
            job = leader
            filename = f"VV-COCO-{kit.job_key(leader)[1]}.zip"
        else:
            filename = path.name
            require(filename in names, f"Unknown final artifact {filename}")
            job = names[filename]
        blob = audit.file_data(path)
        require(
            pack_cocolab.digest(blob) == rows[job]["files"][filename],
            f"Wrong {filename} digest",
        )
        if filename.endswith(".zip"):
            require(job not in models, "Duplicate model")
            check_model(blob, rows[job], app)
            models.append(job)
        else:
            require(job not in streams, "Duplicate predictions")
            streams[job] = blob
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "evidence"
        stage.mkdir()
        for name, stream in streams.items():
            checks[name]["recomputed"] = audit.replay(
                stage / name, stream, rows[name], labels
            )
        report = {
            "kit_sha256": identity,
            "results_sha256": pack_cocolab.digest(raw),
            "selection": selection,
            "replayed": sorted(streams),
            "reported_only": sorted(rows.keys() - streams.keys()),
            "models_checked": sorted(models),
            "jobs": checks,
            "scope": "Replayed COCO val2017 on supplied prediction streams. Selection uses reported development AP. Device identity, timing and training are station reports.",
        }
        (stage / "report.json").write_bytes(encode(report))
        output.mkdir()
        stage.replace(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("results", "model", "root", "output", "kit"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--kit-sha256", default=RELEASE)
    parser.add_argument("--artifact", action="append", type=Path, default=[])
    args = parser.parse_args()
    try:
        with contextlib.redirect_stdout(sys.stderr):
            report = replay(
                args.results,
                args.model,
                args.root,
                args.output,
                args.kit,
                args.kit_sha256,
                args.artifact,
            )
    except (OSError, ValueError, TypeError, KeyError, OverflowError, BadZipFile) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
