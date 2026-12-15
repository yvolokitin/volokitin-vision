"""Trace non-crowd object coverage through one VV Field Edge CPU pass on dev.

Coverage counts GT with any overlapping proposal, without unique assignment
or a score cut. It is not COCO AR. The parent already trained on train2017.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tools.night09 import sha
from volokitin_vision.export.files import stage_outputs

from . import field_dev
from .field32_bootstrap import require

STAGES = ("raw800", "nms", "nms500", "vote500", "queries150", "scores100", "edge100")
GROUPS = ("all", "small", "medium", "large")
THRESHOLDS = (0.50, 0.75)


def _intermediates(raw, size, scaled, recipe, queries):
    """Repeat the production clip/scale, exposing suppression and voting separately."""
    from volokitin_vision.detectors.field import decode

    rows = raw[raw[:, 7] > 0, :7].copy()
    rows[:, :4] = np.clip(rows[:, :4], 0, scaled * 2)
    rows[:, :4] = np.clip(
        rows[:, :4] * np.tile(np.asarray(size) / scaled, 2), 0, size * 2
    )
    rows = rows[(rows[:, 2:4] > rows[:, :2]).all(1)]
    nms = decode.suppress(rows, quality=recipe["quality"], iou=recipe["iou"], top=800)
    top, ref = decode.prepare(rows, recipe["quality"], recipe["iou"])
    require(np.array_equal(top, nms[:500]), "Different suppression order")
    voted = decode.refine(top, ref, recipe["quality"], recipe["vote"], recipe["power"])
    voted[:, :4] = np.clip(voted[:, :4], 0, size * 2)
    voted = voted[(voted[:, 2:4] > voted[:, :2]).all(1) & (voted[:, 5] > 0)]
    require(np.array_equal(voted[:150], queries), "Different cached query geometry")
    return rows, nms, top, voted, queries


def stages(model, image):
    """Run the encoder once, sharing queries, scores and feature maps between stages."""
    import torch

    from . import field_decoder as decoder
    from . import field_decoder_data as data

    with torch.inference_mode():
        net = model.parent.net
        size = image.size
        scaled, rgb = data.rgb_tensor(image)
        maps = net.features(torch.from_numpy(rgb[None]).permute(0, 3, 1, 2))
        outputs = [h(x) for h, x in zip(net.heads, maps, strict=True)]
        raw = data.candidates(outputs, [scaled], net.steps)[0].numpy()
        require(raw.shape == (800, 8) and np.isfinite(raw).all(), "Invalid proposals")
        d, x = data.seed_rows(raw, size, scaled, model.parent.recipe)
        before = _intermediates(raw, size, scaled, model.parent.recipe, d)
        rows = torch.zeros(1, data.KEPT, 6 + data.WIDTH)
        rows[0, : len(d)] = torch.from_numpy(np.column_stack((d, x)))
        coords = np.zeros((1, data.KEPT, 4), dtype=np.float32)
        coords[0, : len(d)] = d[:, :4] * np.tile(np.asarray(scaled) / size, 2)
        visual = data.sample_maps(maps, torch.from_numpy(coords)).half().float()
        pred = model.head(rows, visual)
        scores = decoder.results(rows, pred, [size], "scores")[0]
        final = decoder.results(rows, pred, [size], "joint")[0]
        require(np.array_equal(scores[:, 4:], final[:, 4:]), "Different ranking")
        return dict(zip(STAGES, (*before, scores, final), strict=True))


def observations(key, annotations, boxes):
    """Record maximum IoU for each GT, once with and once without class agreement."""
    from pycocotools.mask import iou

    gt = [a for a in annotations if not a["iscrowd"]]
    if not gt:
        return []
    classes = np.array([cid for cid, _ in field_dev.VOCAB])
    target = np.array([a["category_id"] for a in gt])
    reference = [a["bbox"] for a in gt]
    labels = []
    for ann in gt:
        area = ann["area"]
        group = "small" if area < 32**2 else "medium" if area < 96**2 else "large"
        labels.append(
            {
                "image_id": key,
                "annotation_id": ann["id"],
                "category_id": ann["category_id"],
                "group": group,
            }
        )
    for stage in STAGES:
        d = boxes[stage]
        cid = d[:, 4].astype(int)
        require(
            np.isfinite(d).all()
            and (cid == d[:, 4]).all()
            and ((cid >= 0) & (cid < len(classes))).all()
            and (d[:, 2:4] > d[:, :2]).all(),
            "Invalid proposal",
        )
        xywh = d[:, :4].astype(np.float64)
        xywh[:, 2:] -= xywh[:, :2]
        score = (
            iou(reference, xywh.tolist(), [0] * len(d))
            if len(d)
            else np.empty((len(gt), 0))
        )
        same = target[:, None] == classes[cid][None]
        any_iou = score.max(axis=1, initial=0)
        correct = np.where(same, score, 0).max(axis=1, initial=0)
        for i, row in enumerate(labels):
            row[stage] = float(correct[i])
            row[stage + "_any"] = float(any_iou[i])
    return labels


def collect(root, train, checkpoint):
    import torch

    from . import field_decoder_bundle

    digest = sha(checkpoint)
    model = field_decoder_bundle.load(checkpoint, "cpu")
    require(
        hasattr(model.head, "edge") and model.mode == "joint", "Expected an Edge bundle"
    )
    ds = field_dev.prepare(root, "dev")
    report = field_dev.describe(ds)
    counts = dict.fromkeys(STAGES, 0)
    records = []
    for i, key in enumerate(ds.ids, 1):
        info = ds.gt.imgs[key]
        with Image.open(train / f"{key:012d}.jpg") as frame:
            require(
                frame.size == (info["width"], info["height"]),
                "Unexpected image dimensions",
            )
            image = frame.convert("RGB")
        boxes = stages(model, image)
        if i <= 3:
            require(
                np.array_equal(boxes["edge100"], model.predict_frame(image)),
                "Trace differs from deployed Edge",
            )
        for stage, d in boxes.items():
            counts[stage] += len(d)
        records.extend(observations(key, ds.gt.imgToAnns[key], boxes))
        if i == 1 or i % 64 == 0:
            print(i, "of", len(ds.ids), flush=True)
    require(
        sha(checkpoint) == digest and len(records) == report["noncrowd"],
        "Changed model or missing GT",
    )
    report.update(
        device="cpu",
        torch=str(torch.__version__),
        checkpoint_sha256=digest,
        model=model.meta,
        counts=counts,
    )
    return report, records


def summarize(rows):
    """Track paired losses and recoveries, including geometry changes after voting."""
    groups = np.array([r["group"] for r in rows])
    require(
        len(rows) > 0 and np.isin(groups, GROUPS[1:]).all(), "Missing or invalid GT"
    )
    values = np.asarray(
        [[[r[s], r[s + "_any"]] for s in STAGES] for r in rows], dtype=float
    )
    require(
        ((values >= 0) & (values <= 1)).all()
        and (values[..., 0] <= values[..., 1]).all(),
        "Invalid overlap",
    )
    result = []
    for group in GROUPS:
        subset = values if group == "all" else values[groups == group]
        for threshold in THRESHOLDS:
            mask = subset >= threshold
            for j, stage in enumerate(STAGES):
                current = mask[:, j]
                prior = mask[:, max(0, j - 1)]
                missed = (~current).sum(0)
                lost = (prior & ~current).sum(0)
                recovered = (~prior & current).sum(0)
                if stage in ("nms", "nms500", "queries150", "scores100"):
                    require(
                        not recovered.any(), "Pure filtering cannot recover a missed GT"
                    )
                result.append(
                    {
                        "group": group,
                        "iou": threshold,
                        "stage": stage,
                        "gt": len(subset),
                        "missed": int(missed[0]),
                        "missed_any": int(missed[1]),
                        "class_only": int(missed[0] - missed[1]),
                        "lost": int(lost[0]),
                        "recovered": int(recovered[0]),
                        "lost_any": int(lost[1]),
                        "recovered_any": int(recovered[1]),
                    }
                )
    return result


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "train", "checkpoint", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with stage_outputs(
        rows=args.output / "observations.csv", report=args.output / "report.json"
    ) as staged:
        report, rows = collect(args.root, args.train, args.checkpoint)
        with staged["rows"].open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        report["observations_sha256"] = sha(staged["rows"])
        report["coverage"] = summarize(rows)
        staged["report"].write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
