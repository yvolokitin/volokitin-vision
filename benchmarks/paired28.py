"""Descriptive error accounting for Pilot 28. No new parameter selection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import baselines18, full14, geometry10, limits28, pilot05


def compare(frames, baseline, candidate, cuts):
    """Thresholds are fixed globally within a domain, including for subgroup counts."""
    gains = losses = 0
    totals = dict(labels=0, hits=0, kept=0, missed_both=0,
                  small_labels=0, small_gained=0, small_lost=0,
                  edge_labels=0, edge_missed_before=0, edge_missed_after=0,
                  fp_before=0, fp_after=0)
    for frame in frames:
        a, b = baseline[frame.image_id], candidate[frame.image_id]
        hits = [{i for i, score in row["hits"] if score > limit}
                for row, limit in zip((a, b), cuts, strict=True)]
        for row, limit, key in zip((a, b), cuts, ("fp_before", "fp_after"), strict=True):
            totals[key] += sum(s > limit for s in row["fp"])
        old, new = hits
        small = {i for i, area, _ in a["gt"] if area < 1024}
        edge = {i for i, (_, (x, y, r, d)) in zip(frame.annotation_ids, frame.boxes, strict=True)
                if min(x, y, frame.width-r, frame.height-d) <= 16}
        gains += len(new-old)
        losses += len(old-new)
        totals["labels"] += len(a["gt"])
        totals["hits"] += len(new)
        totals["kept"] += len(old & new)
        totals["missed_both"] += len(a["gt"])-len(old | new)
        totals["small_labels"] += len(small)
        totals["small_gained"] += len((new-old) & small)
        totals["small_lost"] += len((old-new) & small)
        totals["edge_labels"] += len(edge)
        totals["edge_missed_before"] += len(edge-old)
        totals["edge_missed_after"] += len(edge-new)
    return dict(gained=gains, lost=losses, **totals)


def evaluate(root, folder, replay, output):
    output.mkdir(parents=True, exist_ok=False)
    pairs, groups = [], []
    for domain in baselines18.COHORTS:
        data = baselines18.dataset(root, domain)
        file = folder/f"{domain}.jsonl"
        report = json.loads(file.with_suffix(".json").read_bytes())
        verified = limits28.audit(data, file, replay/file.name if replay else None)
        normalized = json.loads(json.dumps(verified, allow_nan=False))
        if (not {"file_sha256", "methods", "elapsed_ms", "development_gate"} <= report.keys()
                or any(normalized.get(key) != value for key, value in report.items())):
            raise ValueError("Replayed numbers differ")
        preds = {k: {} for k in limits28.METHODS}
        with file.open() as stream:
            for row in map(json.loads, stream):
                if row["rep"] == 0:
                    preds[row["method"]][row["image_id"]] = [baselines18._detection(t) for t in row["detections"]]
        events = {}
        for key, forecast in preds.items():
            events[key] = {f.image_id: pilot05.events(f, forecast[f.image_id]) for f in data.valid}
            for group, metrics in full14.summarize(data.valid, forecast, data.categories).items():
                groups.append(dict(domain=domain, group=group, method=key,
                                   ap=None if metrics["ap"] is None else 100*metrics["ap"],
                                   ap_small=None if metrics["ap_small"] is None else 100*metrics["ap_small"],
                                   small_tp=metrics["matched"]["small_tp"],
                                   **{f"ap_height_{k}": None if v is None else 100*v
                                      for k, v in metrics["ap_by_height"].items()}))
        for base in ("grid1024", "whole2048"):
            old, new = events[base], events["priority-4"]
            thresholds = [pilot05.cutoff(list(t.values()), .5, floor=0.) for t in (old, new)]
            for mode, cuts in (("fixed", [.25, .25]), ("matched", thresholds)):
                for group in ["all", *sorted({v["group"] for v in old.values()})]:
                    frames = [f for f in data.valid if group == "all" or old[f.image_id]["group"] == group]
                    pairs.append(dict(domain=domain, base=base, mode=mode, group=group, frames=len(frames),
                                      before=cuts[0], after=cuts[1], **compare(frames, old, new, cuts)))
    geometry10.save(output/"pairs.csv", pairs)
    geometry10.save(output/"groups.csv", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "folder", "replay", "output"):
        parser.add_argument("--"+key, type=Path, required=key!="replay")
    evaluate(**vars(parser.parse_args()))
