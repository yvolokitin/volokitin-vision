"""COCO Songdo v2 → train/valid. Отбор по разметке разрешён только в train."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from .paths import DATA


def windows(width, height, side=512, stride=416):
    def axis(length):
        last = max(0, length - side)
        return list(range(0, last, stride)) + [last]
    return [(x, y) for y in axis(height) for x in axis(width)]


def clip(box, origin, side):
    x, y = origin
    a, b, w, h = box
    left, top = max(x, a), max(y, b)
    right, bottom = min(x + side, a + w), min(y + side, b + h)
    if right > left and bottom > top:
        return [left - x, top - y, right - left, bottom - top]
    return None


def choose(grid, boxes, side, budget, rng):
    """Cover new, fully visible cars greedily and reserve up to 25% for background."""
    if budget >= len(grid):
        return grid
    complete, positives, empty = {}, [], []
    for pos in grid:
        x, y = pos
        complete[pos] = {i for i, (a, b, w, h) in enumerate(boxes)
                         if x <= a and a + w <= x + side and y <= b and b + h <= y + side}
        (positives if any(clip(b, pos, side) for b in boxes) else empty).append(pos)
    rng.shuffle(positives)
    rng.shuffle(empty)
    wanted = min(len(positives), budget - min(len(empty), budget // 4))
    selected, covered = [], set()
    for _ in range(wanted):
        best = max(positives, key=lambda p: len(complete[p] - covered))
        selected.append(best)
        positives.remove(best)
        covered.update(complete[best])
    return selected + empty[:budget - len(selected)]


def assign_splits(frames, csv_path, seed):
    if csv_path:
        with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
            groups = {}
            for row in csv.DictReader(stream):
                key, value = int(row["image_id"]), row["scene"].strip()
                if not value or key in groups:
                    raise ValueError(f"Пустая сцена или повтор строки для {key}")
                groups[key] = value
        if any(f["id"] not in groups for f in frames):
            raise ValueError("CSV должен включать каждый выбранный image_id")
    else:
        groups = {f["id"]: str(f["id"]) for f in frames}
        print("Пробная разбивка по кадрам. Похожие сцены могут попасть в обе части.")
    unique = sorted({groups[f["id"]] for f in frames})
    if len(unique) < 2:
        raise ValueError("Нужно хотя бы две разные группы")
    random.Random(seed).shuffle(unique)
    valid = set(unique[:max(1, round(0.2 * len(unique)))])
    for f in frames:
        f["scene"] = groups[f["id"]]
        f["split"] = "valid" if f["scene"] in valid else "train"


def load_songdo(root, limit, *, payload=None):
    """Allow a COCO subset to reference JPEGs in the original train directory."""
    if payload is None:
        payload = (root / "coco_annotations.json").read_bytes()
    coco = json.loads(payload)
    if not any(c["name"].lower() == "car" and c["id"] == 1 for c in coco["categories"]):
        raise ValueError("Ожидался класс Songdo car с id 1")
    rows = sorted(coco["images"], key=lambda r: r["file_name"])[:limit]
    frames = []
    for row in rows:
        name = row["file_name"]
        if not re.fullmatch(r"[0-9]{5}\.jpg", name):
            raise ValueError(f"Неожиданное имя {name}")
        if not (root / "images" / name).is_file():
            raise ValueError(f"Нет {name}. Проверьте --limit у vv.download и vv.prepare")
        frames.append(dict(id=row["id"], file_name=name, width=row["width"],
                           height=row["height"], boxes=[]))
    by_id = {i["id"]: i for i in frames}
    if len(by_id) != len(frames):
        raise ValueError("Повтор image_id")
    for a in coco["annotations"]:
        f = by_id.get(a["image_id"])
        if f is None or a["category_id"] != 1:
            continue
        x, y, w, h = map(float, a["bbox"])
        if not all(map(math.isfinite, (x, y, w, h))) or a.get("iscrowd") or a.get("ignore"):
            raise ValueError(f"Проверьте аннотацию {a['id']}")
        w, h = min(f["width"], x + w) - max(x, 0), min(f["height"], y + h) - max(y, 0)
        if min(w, h) <= 0:
            raise ValueError(f"Пустой bbox {a['id']}")
        f["boxes"].append([max(x, 0), max(y, 0), w, h])
    return frames, hashlib.sha256(payload).hexdigest()


def write_split(root, dest, frames, split, side, stride, budget, seed):
    folder = dest / split
    folder.mkdir()
    out = {"info": {"description": "Songdo Vision v2, car crops", "url": "https://doi.org/10.5281/zenodo.21728430"},
           "licenses": [{"id": 1, "name": "CC BY 4.0", "url": "https://creativecommons.org/licenses/by/4.0/"}],
           "categories": [{"id": 0, "name": "car", "supercategory": "vehicle"}], "images": [], "annotations": []}
    preview = Image.new("RGB", (1024, 1024))
    all_count = num = originals = covered = 0
    for f in frames:
        if f["split"] != split:
            continue
        num += 1
        boxes, iid = f["boxes"], f["id"]
        grid = windows(f["width"], f["height"], side, stride)
        all_count += len(grid)
        selected = (choose(grid, boxes, side, budget, random.Random(seed + iid))
                    if split == "train" and budget else grid)
        f["origins"] = selected
        originals += len(boxes)
        covered += sum(any(x <= a and a+w <= x+side and y <= b and b+h <= y+side
                           for x, y in selected) for a, b, w, h in boxes)
        with Image.open(root / "images" / f["file_name"]) as src:
            if src.size != (f["width"], f["height"]):
                raise ValueError(f"Размер COCO не совпал для {f['file_name']}")
            src.load()
            for x, y in selected:
                index = len(out["images"]) + 1
                name = f"{iid}_{x}_{y}.jpg"
                crop = src.crop((x, y, x + side, y + side)).convert("RGB")
                crop.save(folder / name, quality=96, subsampling=0)
                out["images"].append(dict(id=index, file_name=name, width=side, height=side, license=1))
                for box in boxes:
                    rect = clip(box, (x, y), side)
                    if rect is None:
                        continue
                    a, b, w, h = rect
                    out["annotations"].append(dict(id=len(out["annotations"])+1, image_id=index,
                                                   category_id=0, bbox=rect, area=w*h, iscrowd=0))
                    if index <= 4:
                        ImageDraw.Draw(crop).rectangle((a, b, a+w, b+h), outline="lime", width=2)
                if index <= 4:
                    preview.paste(crop.resize((512, 512)), (((index-1)%2)*512, ((index-1)//2)*512))
    if not out["annotations"]:
        raise ValueError(f"Для {split} нет ни одной машины. Увеличьте число исходников или смените группы.")
    preview.save(dest / f"preview-{split}.jpg", quality=94)
    (folder / "_annotations.coco.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{split} | {num} кадров | {len(out['images'])}/{all_count} окон | "
          f"{covered}/{originals} машин полностью внутри хотя бы одного окна")
    return dict(frames=num, crops=len(out["images"]), full_grid=all_count,
                boxes=originals, fully_covered=covered)


def prepare(data=DATA, dataset="pilot", limit=None, budget=12, groups=None, seed=42, side=512, stride=416):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", dataset):
        raise ValueError("Нужно имя набора без пути")
    if budget < 0 or (limit is not None and limit < 2) or not 1 <= stride <= side:
        raise ValueError("Нужны budget >= 0, limit >= 2 и 1 <= stride <= tile")
    root, target = data / "songdo-v2" / "train", data / "prepared" / dataset
    if target.exists():
        raise FileExistsError(f"Уже есть {target}. Задайте другое --dataset.")
    frames, digest = load_songdo(root, limit)
    assign_splits(frames, groups, seed)
    short = [min(b[2:]) for f in frames if f["split"] == "train" for b in f["boxes"]]
    if not short:
        raise ValueError("В train нет машин")
    print(f"Медиана короткой стороны car в train = {median(short):.1f} px")
    manifest = dict(version=1, source="10.5281/zenodo.21728430", source_sha256=digest, seed=seed,
                    tile=side, stride=stride, train_budget=budget, grouped=bool(groups),
                    train_median_short_px=median(short), sources=frames, stats={})
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "prepared"
        dest.mkdir()
        for split in ("train", "valid"):
            manifest["stats"][split] = write_split(root, dest, frames, split, side, stride, budget, seed)
        (dest / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        dest.rename(target)
    print(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="pilot")
    parser.add_argument("--limit", type=int, help="Сколько первых кадров из train использовать")
    parser.add_argument("--budget", type=int, default=12, help="Окон на кадр в train. 0 = вся сетка")
    parser.add_argument("--groups", type=Path, help="CSV с колонками image_id,scene")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tile", type=int, default=512)
    parser.add_argument("--stride", type=int, default=416)
    args = parser.parse_args()
    try:
        prepare(DATA, args.dataset, args.limit, args.budget, args.groups, args.seed, args.tile, args.stride)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
