"""The identical continuation-only development split for all eight screens.

The parent weights have already seen train2017. This split separates the
new optimization runs from model selection, not from parent pretraining.
"""

import hashlib

from tools.field_runtime import encode

HOLDOUT = 2500
SELECTION_SHA256 = "90b2343466568bff54c7ad532fcc7147de08e7db812a01ef34c1afbc89eae3c3"
TRAIN_SHA256 = "610fce4944abdeb15354cc765333805529359d12d88f2f711393ca586901d01d"

# Match field32_person.DEMO_IDS without importing PyTorch on the verifier.
DEMO_IDS = frozenset(
    (
        149,
        328,
        641,
        165,
        192,
        322,
        326,
        360,
        370,
        382,
        415,
        428,
        431,
        436,
        459,
        471,
        474,
        510,
        529,
        569,
        572,
        589,
        623,
        625,
        9,
        74,
        260,
        86,
        36,
        531,
        419,
        61,
        136,
        151,
    )
)


def holdout_ids(data):
    ids = {im["id"] for im in data["images"]}
    if len(ids) != 118287 or len(data["images"]) != len(ids) or not DEMO_IDS <= ids:
        raise ValueError("Expected complete train2017 for selection")
    valid = ids - DEMO_IDS
    chosen = sorted(
        sorted(
            valid, key=lambda i: hashlib.sha256(f"field-next/1/{i}".encode()).digest()
        )[:HOLDOUT]
    )
    if hashlib.sha256(encode(chosen)).hexdigest() != SELECTION_SHA256:
        raise ValueError("Unexpected Field Next development image IDs")
    return chosen


def schedule(stage, variant, smoke=False):
    from tools.fieldnext_kit import STEPS, VARIANTS

    if stage not in STEPS or variant not in VARIANTS:
        raise ValueError("Invalid Field Next configuration")
    return {
        "stage": stage,
        "variant": variant,
        "steps": 2 if smoke else STEPS[stage],
        "side": 160 if smoke else 640,
        "save": 1 if smoke else 1500,
        "lr": 0.00016 if stage == "screen" else 0.00024,
        "finish": 1 if smoke else STEPS[stage] // 10,
        "seed": 5107,
        "workers": 1 if smoke else 2,
        "compact": True,
        "bf16": not smoke,
    }
