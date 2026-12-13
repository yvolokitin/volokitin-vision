"""Собрать автономный HTML с результатами Pilot 03 без запуска моделей."""
import argparse
import base64
from collections import Counter
import json
from importlib.resources import files
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, features


REASONS = ("outside", "cut", "detector", "filter", "threshold")
# One fixed scale for all frames and both maps. Keep near-zero background transparent.
HEAT_MAX = .20
PALETTE = [
    (28, 27, 119, 0), (89, 49, 175, 140), (162, 46, 147, 195),
    (247, 66, 45, 217), (255, 143, 28, 235), (255, 238, 67, 250),
]


def _uri(image, kind, **settings):
    buf = BytesIO()
    image.save(buf, format=kind, **settings)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _photo(path, width, height):
    with Image.open(path) as image:
        if image.size != (width, height):
            raise ValueError(f"Image dimensions differ from report: {path.name}")
        image.thumbnail((1088, 1088), resample=Image.Resampling.BILINEAR, reducing_gap=1.5)
        image = image.convert("RGB")
        if features.check("webp"):
            return _uri(image, "WEBP", quality=60, method=2)
        return _uri(image, "JPEG", quality=66)


def _heat(heat, portrait):
    if (heat.ndim != 2 or not heat.size or (heat.shape[0] > heat.shape[1]) != portrait
            or not np.isfinite(heat).all() or heat.min() < 0 or heat.max() > 1):
        raise ValueError("Invalid selector heatmap or orientation")
    levels = 64
    pixels = np.rint(np.minimum(heat / HEAT_MAX, 1) * (levels - 1)).astype(np.uint8)
    image = Image.frombytes("P", (pixels.shape[1], pixels.shape[0]), pixels.tobytes())
    stops = np.linspace(0, levels - 1, len(PALETTE))
    palette = np.stack([np.interp(np.arange(levels), stops, channel) for channel in zip(*PALETTE)], axis=1)
    rgba = palette.round().astype(np.uint8)
    image.putpalette(rgba[:, :3].tobytes())
    return _uri(image, "PNG", transparency=rgba[:, 3].tobytes())


def _result(row, frame):
    n = len(frame["boxes"])
    misses = row["misses"]
    detected = set()
    detections = []
    for x1, y1, x2, y2, score, match in row["detections"]:
        if (type(match) is not int or not -1 <= match < n or match in detected
                or not (x1 < x2 and y1 < y2 and 0 <= score <= 1)):
            raise ValueError(f"Invalid detection in frame {frame['id']}")
        if match >= 0:
            detected.add(match)
        # Match IDs and all metrics come from full precision data. Round only the SVG overlay.
        detections.append([round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1), round(score, 4), match])
    if set(misses) != {str(i) for i in range(n) if i not in detected} or not set(misses.values()) <= set(REASONS):
        raise ValueError(f"Inconsistent miss classification for frame {frame['id']}")
    windows = [[x, y, row["tile"]] for x, y in row["origins"]] + row.get("extra_xy_side", [])
    if (not row["seconds"] > 0
            or any(not (0 < side and 0 <= x <= frame["width"] - side and 0 <= y <= frame["height"] - side)
                   for x, y, side in windows)):
        raise ValueError(f"Invalid windows or timing in frame {frame['id']}")
    return dict(windows=windows, detections=detections, misses=misses, ms=round(row["seconds"] * 1000, 2),
                calls=row.get("calls", len(windows)))


def _payload(run, images, *, overlays_only=False):
    report = json.loads((run / "report.json").read_bytes())
    methods = report["methods"]
    if "grid" not in methods or not report["frames"] or not 0 <= report["target"] <= 1:
        raise ValueError("Expected paired methods with a grid reference and a target precision")
    frames, seen = [], set()
    counts = {key: Counter() for key in methods}
    for frame in report["frames"]:
        i, name = frame["id"], frame["file_name"]
        if (type(i) is not int or i in seen or name != f"{i:05}.jpg"
                or set(frame["results"]) != set(methods)):
            raise ValueError(f"Unexpected frame or missing method in frame {i}")
        seen.add(i)
        w, h = frame["width"], frame["height"]
        photo = heat = None
        if not overlays_only:
            photo = _photo(images / name, w, h)
            with np.load(run / "heat" / f"{i:05}.npz", allow_pickle=False) as arrays:
                heat = {key: _heat(arrays[key], h > w) for key in ("v1", "v2")}
        results = {}
        for key, sub in frame["results"].items():
            result = _result(sub, frame)
            results[key] = result
            fn = len(result["misses"])
            tp = len(frame["boxes"]) - fn
            counts[key].update(tp=tp, fp=len(result["detections"]) - tp, fn=fn)
            counts[key].update(result["misses"].values())
        frames.append(dict(id=i, name=name, w=w, h=h, group=frame["group"], boxes=frame["boxes"],
                           results=results, photo=photo, heat=heat))
    for key, method in methods.items():
        scores = method["evaluation"]
        if any(counts[key][k] != scores[k] for k in ("tp", "fp", "fn")):
            raise ValueError(f"Evaluation counts differ from per-frame results for {key}")
        method["reasons"] = {cause: counts[key][cause] for cause in REASONS}
        curves = {}
        for split in ("validation", "evaluation"):
            curve = np.asarray(method["pr"][split], dtype=float)
            if curve.size and (curve.ndim != 2 or curve.shape[1] != 2 or not np.isfinite(curve).all()
                               or curve.min() < 0 or curve.max() > 1):
                raise ValueError(f"Invalid precision-recall curve for {key}")
            curves[split] = curve.round(5).tolist()
        method["pr"] = curves
    data = dict(device=report["device"], target=report["target"], methods=methods, frames=frames,
                protocol=report.get("protocol"),
                heat_max=HEAT_MAX, gt=sum(len(frame["boxes"]) for frame in frames))
    oracle = run / "oracle/summary.json"
    if oracle.is_file():
        data["oracle"] = json.loads(oracle.read_bytes())["splits"].get("evaluation")
    return data


def build(run: Path, images: Path, *, controls=()):
    """Write the primary report, or a dashboard with further paired timing controls."""
    out = run / ("dashboard.html" if controls else "index.html")
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Отчёт уже существует — {out}")
    template = files(__package__).joinpath("report03.html").read_text(encoding="utf-8")
    data = _payload(run, images)
    for name in controls:
        extra = _payload(run / name, images, overlays_only=True)
        for src, dst in zip(extra["frames"], data["frames"], strict=True):
            if src["id"] != dst["id"] or src["boxes"] != dst["boxes"]:
                raise ValueError(f"{name} control frames differ")
        data.setdefault("controls", {})[name] = dict(target=extra["target"], methods=extra["methods"],
                                                      results=[f["results"] for f in extra["frames"]])
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    with out.open("x", encoding="utf-8") as file:
        file.write(template.replace("/*DATA*/", payload.replace("<", r"\u003c")))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Каталог с report.json и heat/")
    parser.add_argument("--images", type=Path, required=True, help="Каталог JPEG")
    parser.add_argument("--controls", action="store_true", help="Include the two timed controls")
    args = parser.parse_args()
    try:
        controls = ("frozen25", "validation80") if args.controls else ()
        print(build(args.run, args.images, controls=controls))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
