"""Сравнить детекцию car на полном кадре и по сетке на исходных кадрах valid."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from .paths import DATA
from .prepare import windows
from .train import _name


def ious(box, boxes):
    wh = np.maximum(0, np.minimum(box[2:4], boxes[:, 2:4]) - np.maximum(box[:2], boxes[:, :2]))
    intersection = wh.prod(axis=1)
    union = (box[2:4] - box[:2]).prod() + (boxes[:, 2:4] - boxes[:, :2]).prod(axis=1) - intersection
    return intersection / np.maximum(union, 1e-9)


def predict(model, image, class_id, threshold, tile=None, stride=None):
    """Результат в пикселях исходного кадра, отсортирован по уверенности."""
    w, h = image.size
    origins = windows(w, h, tile, stride) if tile else [(0, 0)]
    rows = []
    for x, y in origins:
        crop = image.crop((x, y, x + tile, y + tile)) if tile else image
        det = model.predict(crop, threshold=threshold)
        names = det.data.get("class_name")
        keep = (np.asarray(names) == "car") if names is not None else (det.class_id == class_id)
        boxes = det.xyxy[keep] + np.array([x, y, x, y])
        boxes = np.clip(boxes, 0, [w, h, w, h])
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        rows.append(np.column_stack((boxes, det.confidence[keep]))[valid])

    preds = np.concatenate(rows)
    preds = preds[np.argsort(-preds[:, 4], kind="stable")]
    if not tile:
        return preds, 1
    # Остался только класс car. NMS объединяет повторные предсказания соседних окон.
    result = []
    while len(preds):
        best = preds[0]
        result.append(best)
        preds = preds[1:][ious(best, preds[1:]) <= 0.5]
    return np.asarray(result).reshape(-1, 5), len(origins)


def matches(preds, xywh):
    """Каждый эталон может соответствовать не более чем одному предсказанию."""
    gt = np.array(xywh, dtype=float).reshape(-1, 4)
    gt[:, 2:] += gt[:, :2]
    used = np.zeros(len(gt), dtype=bool)
    for pred in preds:
        if used.all():
            break
        overlap = ious(pred, gt)
        overlap[used] = -1
        idx = overlap.argmax()
        if overlap[idx] >= 0.5:
            used[idx] = True
    return int(used.sum())


def preview(image, frame, path):
    thumb = image.copy()
    thumb.thumbnail((1200, 1200))
    w, h = thumb.size
    canvas = Image.new("RGB", (2 * w, h + 26), "#152233")
    draw = ImageDraw.Draw(canvas)
    for i, method in enumerate(("whole", "grid")):
        canvas.paste(thumb, (i * w, 26))
        boxes = frame[method]["xyxy_score"]
        draw.text((i * w + 6, 6), f"{method} | car: {len(boxes)}", fill="white")
        for a, b, c, d, _ in boxes:
            draw.rectangle((i*w + a*w/image.width, 26 + b*h/image.height,
                            i*w + c*w/image.width, 26 + d*h/image.height),
                           outline="#36ff94", width=2)
    canvas.save(path, quality=92)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=_name, default="pilot")
    parser.add_argument("--run", type=_name, required=True)
    parser.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    parser.add_argument("--checkpoint", type=Path, help="Собственная модель с одним классом car")
    parser.add_argument("--limit", type=int, default=3, help="0 для всех кадров valid")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    if args.limit < 0 or not 0 <= args.threshold <= 1:
        parser.error("Нужны limit >= 0 и threshold от 0 до 1")
    if args.checkpoint and not args.checkpoint.is_file():
        parser.error(f"Нет файла {args.checkpoint}")
    out = DATA / "comparisons" / args.run
    if out.exists():
        parser.error(f"Путь уже занят {out}. Выберите новый --run")
    manifest = DATA / "prepared" / args.dataset / "manifest.json"
    if not manifest.is_file():
        parser.error(f"Нет файла {manifest}")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    frames = [s for s in data["sources"] if s["split"] == "valid"][:args.limit or None]
    if not frames:
        parser.error("Нет исходных кадров valid")
    tile, stride = data["tile"], data["stride"]
    if args.device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    from rfdetr import RFDETRSmall

    if args.checkpoint:
        model = RFDETRSmall.from_checkpoint(str(args.checkpoint.resolve()), device=args.device)
        class_id = 0
    else:
        model = RFDETRSmall(device=args.device)
        class_id = 3  # Исходный ID категории COCO, не позиция в списке.
    report = dict(dataset=args.dataset, device=args.device, model=str(args.checkpoint or "RFDETRSmall-COCO"),
                  threshold=args.threshold, match_iou=0.5, nms_iou_grid=0.5, tile=tile, stride=stride, frames=[])
    for source in frames:
        with Image.open(DATA / "songdo-v2" / "train" / "images" / source["file_name"]) as im:
            image = im.convert("RGB")
        first = not report["frames"]
        if first:
            model.predict(image, threshold=args.threshold)
            model.predict(image.crop((0, 0, tile, tile)), threshold=args.threshold)
        frame = dict(id=source["id"], file_name=source["file_name"], gt=len(source["boxes"]))
        for mode, side in (("whole", None), ("grid", tile)):
            start = perf_counter()
            preds, calls = predict(model, image, class_id, args.threshold, side, stride)
            seconds = perf_counter() - start
            frame[mode] = dict(seconds=seconds, calls=calls, tp=matches(preds, source["boxes"]),
                               xyxy_score=preds.tolist())
        if first:
            out.mkdir(parents=True, exist_ok=False)
            preview(image, frame, out / "preview.jpg")
        report["frames"].append(frame)

    report["summary"] = {}
    total = sum(f["gt"] for f in report["frames"])
    for mode in ("whole", "grid"):
        items = [f[mode] for f in report["frames"]]
        n = sum(len(r["xyxy_score"]) for r in items)
        tp = sum(r["tp"] for r in items)
        report["summary"][mode] = dict(tp=tp, fp=n-tp, fn=total-tp,
            precision=tp/n if n else None, recall=tp/total if total else None,
            mean_seconds=sum(r["seconds"] for r in items)/len(items))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(out)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
