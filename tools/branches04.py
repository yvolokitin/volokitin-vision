"""Cross-tabulate all weak-branch GT and validate the separate timing profile."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import fmean
import sys


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, data):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(path)


def profile(run):
    records = rows(run / "profile.csv")
    cfg = read(run / "config.json")
    stages = ("selector plan crop predict_pre forward predict_post restore sort nms seams_support").split()
    expected = {(k, b, i) for k, b in cfg["evaluation"] for i in cfg["validation_profile"]}
    assert len(records) == len(expected)
    assert {(r["method"], int(r["batch"]), int(r["id"])) for r in records} == expected
    out = []
    for k, b in cfg["evaluation"]:
        group = [r for r in records if r["method"] == k and int(r["batch"]) == b]
        assert all(math.isfinite(float(r[s])) and float(r[s]) >= 0 for s in stages for r in group)
        means = {s+"_ms": fmean(float(r[s]) for r in group) for s in stages}
        out.append(dict(method=k, batch=b, n=len(group), **means,
                        instrumented_ms=sum(means.values()),
                        **{s+"_max_sample_MiB": max(int(r[s+"_bytes"]) for r in group)/2**20
                           for s in ("mps_live", "mps_driver", "process_rss_high_water")}))
    write(run / "profile_mean.csv", out)


def hits(r):
    return {d[-1] for d in r["detections"] if d[-1] >= 0}


def branches(run):
    frozen = read(run / "inputs/frozen25.json")["frames"]
    weak = [f for f in frozen if f["results"]["pilot02"]["tile"] == 1536]
    groups = sorted({f["group"] for f in frozen})
    assert len(weak) == 65 and len(groups) == 4
    records, out = [], []
    recovery = {(r["group"], int(r["batch"])): r for r in rows(run / "recovery.csv")
                if r["method"] == "pilot04"}
    for b in (1, 8):
        for f in weak:
            i = f["id"]
            original = [hits(f["results"][m]) for m in ("grid", "pilot02")]
            current = [hits(read(run / "records/evaluation" / f"{i:05}-{m}-b{b}-r1.json"))
                       for m in ("pilot02", "pilot04")]
            for j in range(len(f["boxes"])):
                source = {(True, False): "grid_only", (False, True): "pilot02_only",
                          (True, True): "both", (False, False): "neither"}[tuple(j in h for h in original)]
                records.append(dict(batch=b, group=f["group"], id=i, gt_index=j, frozen=source,
                                    pilot02=int(j in current[0]), pilot04=int(j in current[1])))
        for g in ["all", *groups]:
            sample = [r for r in records if r["batch"] == b and g in ("all", r["group"])]
            c = Counter(r["frozen"] for r in sample)
            found = Counter(r["frozen"] for r in sample if r["pilot04"])
            if g == "all":
                assert c["grid_only"] == 89 and c["pilot02_only"] == 32
            assert found["grid_only"] == int(recovery[g,b]["recovered89"])
            assert c["pilot02_only"]+c["both"]-found["pilot02_only"]-found["both"] == int(
                recovery[g,b]["lost_vs_frozen02"])
            for name in ("grid_only", "pilot02_only", "both", "neither"):
                subset = [r for r in sample if r["frozen"] == name]
                out.append(dict(batch=b, group=g, frozen=name, gt=c[name], found04=found[name],
                                missed04=c[name]-found[name],
                                gained_vs_same_b=sum(r["pilot04"]>r["pilot02"] for r in subset),
                                lost_vs_same_b=sum(r["pilot04"]<r["pilot02"] for r in subset)))
    write(run / "weak_gt.csv", records)
    write(run / "weak_history.csv", out)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    profile(root)
    branches(root)
