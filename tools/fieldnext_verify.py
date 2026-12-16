"""Validation shared between the Field Next scheduler and the local replay tool."""

from __future__ import annotations

import io
import re
import stat
from zipfile import ZIP_DEFLATED, ZipFile

from tools import fieldnext_kit as kit
from tools import fieldnext_split as split
from tools import pack_cocolab
from tools.field_runtime import encode
from tools.verify_cocolab import FIELDS, parse, require

PROOF = "primary.bin"
METRICS = {
    "AP",
    "AP50",
    "AP75",
    "AP_S",
    "AP_M",
    "AP_L",
    "AR1",
    "AR10",
    "AR100",
    "AR_S",
    "AR_M",
    "AR_L",
}


def validate_row(row, name, identity):
    stage, variant = kit.job_key(name)
    screen = stage == "screen"
    m = row["evaluation"]
    files = row["files"]
    binary = f"VV-COCO-{variant}.bin"
    expected = {"portable.pt", "predictions.jsonl", f"VV-COCO-{variant}.zip"}
    if not screen:
        expected.add(binary)
    require(
        set(files) == expected
        and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in files.values())
        and row["kit_sha256"] == identity
        and row["job"] == name
        and row["trial_id"] == kit.trial_id(identity, (stage, variant))
        and row["checkpoint_step"] == 226000 + kit.STEPS[stage]
        and row["parameters"] == 9838084
        and row["speed"]["frames"] == 256
        and row["versions"]["pycocotools"] == "2.0.11"
        and m["split"] == ("train2017-holdout" if screen else "val2017")
        and m["frames"] == (kit.HOLDOUT if screen else 5000)
        and m["labels_sha256"]
        == (split.TRAIN_SHA256 if screen else pack_cocolab.LABELS)
        and m.get("selection_sha256") == (split.SELECTION_SHA256 if screen else None)
        and m["category"] == "COCO-80"
        and m["recipe"] == kit.RECIPES["fast"]
        and m["maxDets"] == 100
        and m["device"] == "cuda"
        and m["checkpoint_sha256"] == files["portable.pt"]
        and m["predictions_sha256"] == files["predictions.jsonl"]
        and set(m["metrics"]) == METRICS
        and all(
            type(v) in (float, int) and 0 <= v <= 100 for v in m["metrics"].values()
        ),
        f"Unexpected configuration or score for {name}",
    )
    b = row["transport"]
    if screen:
        require(b is None, "Screen returned a final prediction stream")
    else:
        require(
            b["predictions_sha256"] == files["predictions.jsonl"]
            and b["packed_sha256"] == files[binary]
            and b["frames"] == 5000
            and 0 < b["detections"] <= 500000
            and b["packed_bytes"] == 25038 + 21 * b["detections"],
            "Unexpected final stream",
        )


def read_results(blob, identity):
    """Read bounded, named entries as bytes, without extracting the station ZIP."""
    require(len(blob) <= pack_cocolab.LIMIT, "Oversized result")
    with ZipFile(io.BytesIO(blob)) as z:
        entries = z.infolist()
        require(
            len(entries) == 5 + kit.TOTAL * len(FIELDS) == len(set(z.namelist())),
            "Unexpected number of members",
        )
        for e in entries:
            require(
                0 < e.file_size <= (10525038 if e.filename == PROOF else 2**21)
                and e.orig_filename == e.filename
                and not e.flag_bits & 1
                and stat.S_IFMT(e.external_attr >> 16) in (0, stat.S_IFREG)
                and e.compress_type == ZIP_DEFLATED,
                "Invalid return member",
            )
        require(
            sum(e.file_size for e in entries) <= 2 * pack_cocolab.LIMIT,
            "Oversized contents",
        )
        files = {e.filename: z.read(e) for e in entries}
    receipt = parse(files.pop("receipt.json"))
    require(
        receipt
        == {
            "kit_sha256": identity,
            "files": {k: pack_cocolab.digest(v) for k, v in files.items()},
        },
        "Different return identity or SHA-256",
    )
    require(files["plan.json"] == encode(kit.plan()), "Different protocol")
    selection = kit.select(
        {name: parse(files[f"{name}/complete.json"]) for name in kit.SCREEN}
    )
    require(files["selection.json"] == encode(selection), "Different selection")
    names = (*kit.SCREEN, *selection["finalists"])
    require(
        set(files)
        == {"plan.json", "selection.json", "runs.json", PROOF}
        | {f"{n}/{k}" for n in names for k in FIELDS},
        "Unexpected result members",
    )
    rows = {}
    for name in names:
        row = rows[name] = parse(files[f"{name}/complete.json"])
        validate_row(row, name, identity)
        for key, field in [
            ("fit/options.json", "options_sha256"),
            ("fit/loss.jsonl", "log_sha256"),
            ("speed.json", "speed_sha256"),
        ]:
            require(
                pack_cocolab.digest(files[f"{name}/{key}"]) == row[field],
                "Changed evidence",
            )
    primary = rows[selection["primary"]]
    require(
        pack_cocolab.digest(files[PROOF]) == primary["transport"]["packed_sha256"],
        "Different primary evidence",
    )
    return files, selection, rows
