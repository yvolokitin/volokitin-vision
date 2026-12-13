"""Generate an offline Songdo comparison from the original pilot or a paired run."""
import argparse
import base64
import csv
from importlib.resources import files
from io import BytesIO
import json

import numpy as np
from PIL import Image

from .compare import assignments, summary
from .paths import DATA
from .prepare import windows
from .train import _name


def thumbnail(path):
    with Image.open(path) as im:
        im.thumbnail((1600, 900) if im.width >= im.height else (900, 1600))
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=83)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _valid_origins(origins, width, height, side):
    return isinstance(origins, (list, tuple)) and all(
        isinstance(pair, (list, tuple)) and len(pair) == 2 and
        all(type(n) is int for n in pair) and
        0 <= pair[0] <= width - side and 0 <= pair[1] <= height - side
        for pair in origins
    )


def _frame(data, source, *, adaptive=False):
    size = (source["width"], source["height"])
    valid_sizes = [(3840, 2160), (2160, 3840)] if adaptive else [(3840, 2160)]
    if (size not in valid_sizes
            or source["file_name"] != f"{source['id']:05}.jpg"):
        raise ValueError("Unexpected frame metadata")
    if any(len(box) != 4 or any(type(n) not in (int, float) for n in box)
           for box in source["boxes"]):
        raise ValueError("Invalid ground truth coordinates")
    image = thumbnail(data / "songdo-v2/train/images" / source["file_name"])
    return dict(gt=source["boxes"], image=image)


def _detections(frame, sub, boxes):
    preds = np.array(sub["xyxy_score"], dtype=float).reshape(-1, 5)
    hit = assignments(preds, boxes)
    if (int((hit >= 0).sum()) != sub["tp"] or frame["gt"] != len(boxes)
            or not np.isfinite(preds).all() or np.any(np.diff(preds[:, 4]) > 0)):
        raise ValueError("Invalid prediction order, labels or score")
    return [[*p, int(ix)] for p, ix in zip(preds.tolist(), hit)]


def _render(payload):
    html = files(__package__).joinpath("report.html").read_text(encoding="utf-8")
    raw = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return html.replace("/*DATA*/", raw)


def build(data, prefix):
    root = data / "comparisons"
    pre = f"{prefix}-" if prefix else ""
    manifest = json.loads((data / "prepared/pilot1024/manifest.json").read_bytes())
    sources = {f["id"]: f for f in manifest["sources"]}
    training = json.loads((data / "runs" / (f"{prefix}-selector" if prefix else "select-v1")
                           / "selector.json").read_bytes())
    trained = set(training["ids"])
    valid = [s["id"] for s in manifest["sources"] if s["split"] == "valid"]
    buffer = [s["id"] for s in manifest["sources"] if s["split"] == "train" and s["id"] not in trained]
    if len(valid) != 8 or len(buffer) != 18 or len(trained) != 14 or set(valid) & trained:
        raise ValueError("This report expects the pilot split with --gap 250")
    payload = dict(frames={}, valid=valid, buffer=buffer, modes={"valid": [], "buffer": []})
    for i in valid + buffer:
        payload["frames"][i] = _frame(data, sources[i])
    csv_rows = []
    for name in ["baseline-512", "baseline-768", "baseline-1024", "baseline-1280",
                 "adaptive-1024", "buffer-1024", "control-1280", "buffer-1280"]:
        report = json.loads((root / (pre + name) / "report.json").read_bytes())
        part = "buffer" if name.startswith("buffer") else "valid"
        side = report["tile"]
        device = payload.setdefault("device", report["device"])
        cleaned = not name.startswith("baseline")
        if (report["threshold"] != .25 or report["model"] != "RFDETRSmall-COCO"
                or report["device"] != device or report.get("seams", False) != cleaned
                or [f["id"] for f in report["frames"]] != payload[part]
                or report["match_iou"] != .5 or report["nms_iou_grid"] != .5
                or side != int(name.split("-")[-1]) or report["stride"] != side*13//16):
            raise ValueError(f"Run settings or frames do not match for {name}")
        for mode, totals in report["summary"].items():
            if mode == "whole" and (not cleaned or side != 1024):
                continue
            key = mode
            if mode == "grid":
                key = ("clean" if side == 1024 else "fixed") if cleaned else f"grid{side}"
            tile = 0 if mode == "whole" else side
            count = report["frames"][0][mode]["calls"]
            tp = fp = n_gt = 0
            for frame in report["frames"]:
                row = payload["frames"][frame["id"]]
                sub = frame[mode]
                detections = _detections(frame, sub, row["gt"])
                origins = (sub.get("origins") or windows(3840, 2160, side, report["stride"])) if tile else []
                if not _valid_origins(origins, 3840, 2160, side):
                    raise ValueError("Invalid window origins")
                if max(1, len(origins)) != count or sub["calls"] != count:
                    raise ValueError("Inconsistent window count")
                row[key] = dict(origins=origins, detections=detections)
                tp += sub["tp"]
                fp += len(detections) - sub["tp"]
                n_gt += frame["gt"]
            if (tp, fp, n_gt - tp) != (totals["tp"], totals["fp"], totals["fn"]):
                raise ValueError(f"Inconsistent summary in {name}")
            payload["modes"][part].append(dict(key=key, tile=tile, calls=count, seconds=totals["mean_seconds"]))
            csv_rows.append([part, key, tile, count, n_gt, tp, fp, n_gt-tp, totals["precision"],
                             totals["recall"], 2*tp / (n_gt+tp+fp), totals["mean_seconds"]])
    for modes in payload["modes"].values():
        modes.sort(key=lambda m: 0 if m["key"] == "whole" else 2 if m["key"].startswith("select_") else 1)
    payload["all"] = sorted(valid + buffer)
    payload["modes"]["all"] = []
    for mode in payload["modes"]["buffer"]:
        key = mode["key"]
        rows = [r for r in csv_rows if r[1] == key]
        if len(rows) != 2:
            raise ValueError(f"Missing comparison for {key}")
        n_gt, tp, fp, fn = [sum(r[i] for r in rows) for i in range(4, 8)]
        mean = sum(len(payload[r[0]]) * r[-1] for r in rows) / len(payload["all"])
        payload["modes"]["all"].append(dict(mode, seconds=mean))
        csv_rows.append(["all", key, mode["tile"], mode["calls"], n_gt, tp, fp, fn,
                         tp/(tp+fp) if tp+fp else None, tp/n_gt, 2*tp/(n_gt+tp+fp), mean])
    return _render(payload), csv_rows


def build_adaptive(data, run):
    report = json.loads((data / "comparisons" / _name(run) / "report.json").read_bytes())
    dataset = _name(report["dataset"])
    manifest = json.loads((data / "prepared" / dataset / "manifest.json").read_bytes())
    sources = {f["id"]: f for f in manifest["sources"]}
    frames, keys = report["frames"], ("grid", "dynamic")
    threshold = report["threshold"]
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("Expected a confidence threshold in [0, 1]")
    if (not frames or len(sources) != len(manifest["sources"])
            or report["source_sha256"] != manifest["source_sha256"]
            or report["model"] != "RFDETRSmall-COCO" or set(report["summary"]) != set(keys)
            or report["subset"] not in ("pilot", "holdout", "replication")
            or (report["tile"], report["stride"]) != (1024, 832)):
        raise ValueError("Incompatible adaptive report or dataset")
    payload = dict(frames={}, all=[], modes={"all": []}, subset=report["subset"],
                   device=report["device"], threshold=threshold, revisit=report.get("revisit", False))
    support = report.get("support")
    support_grid = report.get("support_grid", False)
    if type(support_grid) is not bool or support_grid and support is None:
        raise ValueError("Grid support requires selector settings")
    if support is not None:
        payload["support_grid"] = support_grid
        if (not isinstance(support, dict)
                or type(support.get("floor")) not in (float, int) or not 0 <= support["floor"] < threshold
                or type(support.get("min_heat")) not in (float, int) or not 0 < support["min_heat"] <= 1):
            raise ValueError("Expected support with 0 <= floor < threshold and 0 < min_heat <= 1")
        payload["support"] = support
    for frame in frames:
        i = frame["id"]
        if i not in sources or i in payload["frames"] or sources[i]["file_name"] != frame["file_name"]:
            raise ValueError(f"Unknown, duplicate or mismatched frame {i}")
        row = _frame(data, sources[i], adaptive=True)
        width, height = sources[i]["width"], sources[i]["height"]
        row.update(width=width, height=height)
        grid = sorted(windows(width, height, report["tile"], report["stride"]))
        payload["all"].append(i)
        payload["frames"][i] = row
        for key in keys:
            sub = frame[key]
            tile, origins, calls = sub["tile"], sub["origins"], sub["calls"]
            extra = sub.get("extra_xy_side", [])
            if extra and (not payload["revisit"] or key == "grid" or len(extra) != 4
                          or any(type(x) is not int or type(y) is not int or size not in (640, 1536)
                                 or not 0 <= x <= width-size or not 0 <= y <= height-size
                                 for x, y, size in extra)):
                raise ValueError(f"Invalid extra windows in frame {i}")
            if (type(tile) is not int or tile <= 0 or type(calls) is not int
                    or not _valid_origins(origins, width, height, tile)
                    or not 1 <= calls - len(extra) <= len(origins)
                    or not sub["seconds"] > 0):
                raise ValueError(f"Invalid windows, calls or timing for {key} in frame {i}")
            if key == "grid" and (tile != report["tile"] or sorted(map(tuple, origins)) != grid):
                raise ValueError(f"Expected full 1024 grid in frame {i}")
            detections = _detections(frame, sub, row["gt"])
            cutoff = support["floor"] if support and (key == "dynamic" or support_grid) else threshold
            if any(p[4] <= cutoff for p in detections):
                raise ValueError(f"Predictions for {key} must exceed {cutoff}")
            row[key] = dict(origins=origins, calls=calls, tile=tile, extra=extra, detections=detections)
    for key, totals in summary(frames, keys).items():
        saved = report["summary"][key]
        if (any(totals[k] != saved[k] for k in ("tp", "fp", "fn"))
                or not np.isclose(totals["mean_seconds"], saved["mean_seconds"])):
            raise ValueError(f"Inconsistent summary for {key}")
        calls = sum(f[key]["calls"] for f in frames) / len(frames)
        payload["modes"]["all"].append(dict(key=key, calls=calls, seconds=totals["mean_seconds"]))
    return _render(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prefix", type=_name)
    mode.add_argument("--adaptive", type=_name, help="Сравнить сетку 1024 и динамические окна одного запуска")
    args = parser.parse_args()
    if args.adaptive:
        path = DATA / "comparisons" / args.adaptive / "index.html"
        if path.exists() or path.is_symlink():
            parser.error(f"Report already exists: {path}")
        try:
            html = build_adaptive(DATA, args.adaptive)
            with path.open("x", encoding="utf-8") as file:
                file.write(html)
        except (OSError, ValueError, KeyError, TypeError, argparse.ArgumentTypeError) as error:
            parser.error(str(error))
        print(path)
        return
    base = DATA / "comparisons" / (args.prefix or "songdo-pilot")
    if any(base.with_suffix(ext).exists() for ext in (".html", ".csv")):
        parser.error("Choose a new prefix. Results already exist.")
    html, rows = build(DATA, args.prefix)
    with base.with_suffix(".html").open("x", encoding="utf-8") as file:
        file.write(html)
    with base.with_suffix(".csv").open("x", encoding="utf-8", newline="") as file:
        w = csv.writer(file)
        w.writerow(["subset", "mode", "tile", "calls", "gt", "tp", "fp", "fn",
                    "precision", "recall", "f1", "mean_seconds"])
        w.writerows(rows)
    print(base.with_suffix(".html"))


if __name__ == "__main__":
    main()
