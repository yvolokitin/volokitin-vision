"""Локальный парный отчёт Pilot 04 по результатам измерений, без запуска моделей."""
import argparse
import base64
import csv
from importlib.resources import files
from io import BytesIO
import json
import math
import os
from pathlib import Path
from statistics import fmean

from PIL import Image, features


MAIN = ("grid", "fixed", "six", "pilot02", "pilot04")
CONTROLS = ("grid_support", "six_support", "pilot02_strict", "pilot04_strict")
MODES = {
    "evaluation": [(m, b) for b in (1, 8) for m in MAIN] + [(m, 1) for m in CONTROLS],
    "pilot01": [(m, b) for b in (1, 2, 4, 8, 15) for m in ("grid", "pilot02")],
}


def _photo(path, size):
    with Image.open(path) as im:
        if im.size != size:
            raise ValueError(f"Image dimensions differ for {path.name}")
        im.thumbnail((1600, 1600), Image.Resampling.LANCZOS, reducing_gap=1.5)
        image = im.convert("RGB")
    buf = BytesIO()
    if features.check("webp"):
        kind = "webp"
        image.save(buf, format=kind, quality=73, method=2)
    else:
        kind = "jpeg"
        image.save(buf, format=kind, quality=79)
    return f"data:image/{kind};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _summary(run, sources):
    """Only summary.csv modes with all frames and repeats are eligible for display."""
    result = {cohort: {} for cohort in MODES}
    for row in _read_csv(run / "summary.csv"):
        cohort, method, batch = row["cohort"], row["method"], int(row["batch"])
        key = f"{method}:{batch}"
        if (method, batch) not in MODES[cohort] or key in result[cohort]:
            raise ValueError(f"Unknown or duplicate mode {cohort}/{key}")
        s = dict(method=method, batch=batch, changed=int(row.get("repeat_output_changed") or 0))
        for field in ("tp", "fp", "fn", "frames", "gt"):
            s[field] = int(row[field])
        for field in ("mean_ms", "median_ms", "p95_ms", "fps", "windows", "calls", "precision",
                      "recall", "speedup", "delta_precision_pp", "delta_recall_pp"):
            s[field] = float(row[field]) if row[field] else None
        s["goal"] = {"true": True, "false": False, "": None}[row["meets_goal"].lower()]
        frames = sources[cohort]
        if (s["frames"] != len(frames) or not frames or s["gt"] != sum(len(f["boxes"]) for f in frames)
                or s["tp"] + s["fn"] != s["gt"] or not s["mean_ms"] > 0):
            raise ValueError(f"Inconsistent summary for {cohort}/{key}")
        result[cohort][key] = s
    return result


def _matches(detections, n):
    ids = set()
    for x, y, x2, y2, score, i in detections:
        if (type(i) is not int or not -1 <= i < n or i in ids
                or not (x < x2 and y < y2 and 0 <= score <= 1)):
            raise ValueError(f"Invalid detection or repeated GT index {i}")
        if i >= 0:
            ids.add(i)
    return ids


def _frames(inputs, sources):
    reference = json.loads((inputs / "frozen25.json").read_bytes())["frames"]
    historical = {f["id"]: f for f in reference}
    reasons = {(int(r["id"]), int(r["gt_index"])): (r["reason"], r["detail"])
               for r in _read_csv(inputs / "frozen25-misses.csv") if r["method"] == "pilot02"}
    frames = {}
    if len(historical) != len(reference) or len(reference) != len(sources):
        raise ValueError("Reference frame count differs")
    for src in sources:
        i = src["id"]
        old = historical.get(i)
        if (type(i) is not int or i in frames or src["file_name"] != f"{i:05}.jpg" or not old
                or any(old[k] != src[k] for k in ("boxes", "file_name", "width", "height", "group"))):
            raise ValueError(f"Misaligned reference frame {i}")
        grid, pilot = (old["results"][m] for m in ("grid", "pilot02"))
        n = len(src["boxes"])
        grid_ids, pilot_ids = (_matches(r["detections"], n) for r in (grid, pilot))
        weak = pilot["tile"] == 1536
        marks = {}
        # The historical set stays fixed when changing the displayed method, batch or repeat.
        if weak:
            for j in sorted(grid_ids - pilot_ids):
                reason, detail = reasons[i, j]
                if pilot["misses"][str(j)] != reason:
                    raise ValueError(f"Inconsistent reference reason for {i}/{j}")
                marks[j] = detail if reason == "filter" else reason
        frames[i] = dict(id=i, name=src["file_name"], w=src["width"], h=src["height"],
                         boxes=src["boxes"], group=src["group"], weak=weak, marks=marks, results={})
    return frames


def _records(run, frames, methods):
    """Use matched IDs from full precision measurements. Round only SVG coordinates."""
    measured = {}
    for path in (run / "records/evaluation").glob("*.json"):
        row = json.loads(path.read_bytes())
        key = f"{row['method']}:{row['batch']}"
        if key not in methods:
            continue
        i, rep = row["id"], row["repeat"]
        frame = frames[i]
        times = measured.setdefault((i, key), {})
        if (row["cohort"] != "evaluation" or row["group"] != frame["group"]
                or row["branch"] != ("weak" if frame["weak"] else "strong")
                or rep not in (1, 2, 3) or rep in times or not row["ms"] > 0):
            raise ValueError(f"Invalid timing or pairing {path.name}")
        times[rep] = row["ms"]
        if rep != 1:
            continue
        n = len(frame["boxes"])
        det = row["detections"]
        hit = _matches(det, n)
        tile, origins, batches = row["tile"], row["origins"], row["batches"]
        if ((row["tp"], row["fp"], row["fn"]) != (len(hit), len(det)-len(hit), n-len(hit))
                or len(origins) != row["windows"] or len(batches) != row["calls"]
                or sum(batches) != len(origins) or not batches or not 1 <= min(batches) <= max(batches) <= row["batch"]
                or tile <= 0 or any(not (0 <= x <= frame["w"]-tile and 0 <= y <= frame["h"]-tile)
                                    for x, y in origins)):
            raise ValueError(f"Inconsistent frame counts or geometry {path.name}")
        frame["results"][key] = dict(tile=tile, origins=origins, batches=batches, tp=len(hit),
                                     fp=len(det)-len(hit), det=det)
    for key, summary in methods.items():
        rows = []
        for i, frame in frames.items():
            times = measured.get((i, key), {})
            if len(times) != 3:
                raise ValueError(f"Incomplete timing for {i}/{key}")
            r = frame["results"][key]
            r["ms"] = fmean(times.values())
            rows.append(r)
        if (any(summary[k] != sum(r[k] for r in rows) for k in ("tp", "fp"))
                or not math.isclose(fmean(r["ms"] for r in rows), summary["mean_ms"], abs_tol=.00051)):
            raise ValueError(f"Summary and measurements differ for {key}")
    for f in frames.values():
        for method in MAIN:
            a, b = (f["results"].get(f"{method}:{batch}") for batch in (1, 8))
            if a and b:
                # Any difference in raw FP coordinates or score, ignoring permutation.
                left, right = (sorted(d for d in r["det"] if d[-1] == -1) for r in (a, b))
                b["fpChanged"] = left != right
        for r in f["results"].values():
            r["det"] = [[round(x, 2), round(y, 2), round(x2, 2), round(y2, 2), round(s, 5), j]
                        for x, y, x2, y2, s, j in r["det"]]


def _audit(path, frames):
    """Optional independent replay. Never infer a cause from the measured boxes alone."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            if r["cohort"] != "evaluation" or int(r["repeat"]) != 1:
                continue
            frame = frames[int(r["id"])]
            result = frame["results"].get(f"{r['method']}:{r['batch']}")
            if result is None:
                continue
            i = int(r["gt_index"])
            diag = result.setdefault("diag", {})
            if (not 0 <= i < len(frame["boxes"]) or i in diag
                    or any(d[-1] == i for d in result["det"])):
                raise ValueError(f"Inconsistent audit for frame {frame['id']}, GT {i}")
            diag[i] = r["detail"] if r["reason"] == "filter" else r["reason"]


def _payload(run, images):
    inputs = run / "inputs"
    src = json.loads((inputs / "frames.json").read_bytes())
    summary = _summary(run, src)
    frames = _frames(inputs, src["evaluation"])
    if summary["evaluation"]:
        _records(run, frames, summary["evaluation"])
        _audit(run / "misses.csv", frames)
        for f in frames.values():
            f["photo"] = _photo(images / f["name"], (f["w"], f["h"]))
    missing = {c: [f"{m}:{b}" for m, b in modes if f"{m}:{b}" not in summary[c]]
               for c, modes in MODES.items()}
    return dict(frames=list(frames.values()), summary=summary, missing=missing,
                pilotCount=len(src["pilot01"]), main=MAIN, controls=CONTROLS)


def build(run: Path, images: Path | None = None):
    out = run / "index.html"
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Отчёт уже существует — {out}")
    if images is None:
        data = Path(os.environ.get("VV_DATA") or run.parent.parent)
        images = data / "songdo-v2/train/images"
    payload = _payload(run, images)
    template = files(__package__).joinpath("report04.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with out.open("x", encoding="utf-8") as file:
        file.write(template.replace("/*DATA*/", data.replace("<", r"\u003c")))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Каталог Pilot 04 с summary.csv")
    parser.add_argument("--images", type=Path, help="Каталог JPEG Songdo Vision v2 train")
    args = parser.parse_args()
    print(build(args.run.resolve(), args.images))
