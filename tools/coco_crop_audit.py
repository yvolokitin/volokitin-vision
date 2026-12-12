#!/usr/bin/env python3
"""Offline spatial audit for COCO detection JSON. Python 3.9+, no dependencies.

Example
    python coco_crop_audit.py instances_train.json --category car --budget 12
    python coco_crop_audit.py data.json --tiles 640 960 1280 --input 640 --overlap .2

Only standard COCO images (id, width, height) and annotations (image_id,
category_id, bbox=[x,y,width,height]) are used. Select categories by name or
integer id. With no --category the audit uses all non-crowd, non-ignored boxes.

Each candidate is a square window of the requested side measured in original
pixels. The last window per axis is anchored to the image boundary. Smaller
images are padded. At inference each selected square is resized to --input.
A box must be entirely inside a window, along with optional --margin context
clipped at the original image boundary. The algorithm greedily selects the
window covering the most still-uncovered labeled boxes, separately for each
image. This is a label-informed diagnostic, NOT an inference policy, an exact
minimum, measured recall, or a prediction of training time. It does not pay
for missed proposals, negative examples, decoding or the low-resolution pass.
Use training annotations for design. Keep held-out test labels out of tuning.
"""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import heapq
import json
import math
from pathlib import Path
from statistics import median


def axis(length, side, step):
    last = max(0, length - side)
    return list(range(0, last, step)) + [last]


def cover(width, height, boxes, side, overlap, margin):
    """Return grid size, count of useful windows, peak box count and new hits per step."""
    step = max(1, round(side * (1 - overlap)))
    xs, ys = axis(width, side, step), axis(height, side, step)
    hits, membership = {}, []
    for i, (x, y, x1, y1) in enumerate(boxes):
        # left <= x - margin and left + side >= x1 + margin
        left = bisect_left(xs, min(width, x1 + margin) - side)
        right = bisect_right(xs, max(0, x - margin))
        top = bisect_left(ys, min(height, y1 + margin) - side)
        bottom = bisect_right(ys, max(0, y - margin))
        cells = []
        for j in range(top, bottom):
            for k in range(left, right):
                index = j * len(xs) + k
                cells.append(index)
                hits.setdefault(index, set()).add(i)
        membership.append(cells)
    peak = max(map(len, hits.values()), default=0)
    queue = [(-len(v), key) for key, v in hits.items()]
    heapq.heapify(queue)
    gains = []
    while queue:
        neg_count, key = heapq.heappop(queue)
        if not hits[key]:
            continue
        if -neg_count != len(hits[key]):
            heapq.heappush(queue, (-len(hits[key]), key))
            continue
        gains.append(-neg_count)
        for obj in tuple(hits[key]):
            for cell in membership[obj]:
                hits[cell].discard(obj)
    return len(xs) * len(ys), len(hits), peak, gains


def n_to_cover(gains, n, pct):
    if n == 0:
        return 0
    count = 0
    for i, gain in enumerate(gains, 1):
        count += gain
        if count * 100 >= n * pct:
            return i
    return None


def load_coco(data, names):
    if not isinstance(data, dict):
        raise ValueError("ожидается объект COCO JSON")
    selected = set()
    for name in names:
        matched = {c['id'] for c in data.get('categories', [])
                   if str(c['id']) == name or str(c['name']).casefold() == name.casefold()}
        if not matched and name.isdecimal():
            matched = {int(name)}
        if not matched:
            raise ValueError(f'неизвестная категория {name!r}. Доступны ' +
                             ', '.join(str(c['name']) for c in data.get('categories', [])))
        selected.update(matched)
    images = {}
    for image in data['images']:
        w, h = image['width'], image['height']
        key = image['id']
        if key in images or type(w) is not int or type(h) is not int or min(w, h) <= 0:
            raise ValueError(f'повторный id или некорректный размер кадра {key}')
        images[key] = (w, h, [])
    skipped = Counter()
    for ann in data['annotations']:
        if selected and ann['category_id'] not in selected:
            continue
        if ann.get('ignore') or ann.get('iscrowd'):
            skipped['ignore/crowd'] += 1
            continue
        if ann['image_id'] not in images:
            raise ValueError(f"неизвестный image_id {ann['image_id']}")
        w, h, rows = images[ann['image_id']]
        x, y, bw, bh = map(float, ann['bbox'])
        if not all(map(math.isfinite, (x, y, bw, bh))) or min(bw, bh) <= 0:
            skipped['invalid'] += 1
            continue
        x1, y1 = min(w, x+bw), min(h, y+bh)
        x, y = max(x, 0), max(y, 0)
        if x1 <= x or y1 <= y:
            skipped['outside'] += 1
            continue
        rows.append((x, y, x1, y1))
    if not any(row[2] for row in images.values()):
        raise ValueError("нет подходящих рамок")
    return images, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('json_file', type=Path)
    parser.add_argument('--category', action='append', default=[], help="COCO category id or name, repeatable")
    parser.add_argument('--tiles', type=int, nargs='+', default=[640, 1024, 1280], help="square crop sizes in native pixels")
    parser.add_argument('--input', type=int, default=640, help="square detector input")
    parser.add_argument('--budget', type=int, default=12, help="max selected crops per image")
    parser.add_argument('--overlap', type=float, default=0.20, help="fraction in [0, 0.8]")
    parser.add_argument('--margin', type=int, default=0, help="extra native pixels required around each box")
    a = parser.parse_args()
    if min(a.input, a.budget, *a.tiles) < 1 or a.margin < 0 or not 0 <= a.overlap <= .8:
        parser.error("проверь размеры, бюджет, отступ и перекрытие")
    try:
        with a.json_file.open(encoding='utf-8-sig') as f:
            images, skipped = load_coco(json.load(f), a.category)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as err:
        parser.error(str(err))
    native, preview = [], []
    for w, h, boxes in images.values():
        for x, y, x1, y1 in boxes:
            short = min(x1 - x, y1 - y)
            native.append(short)
            preview.append(short * a.input / max(w, h))
    count = len(native)
    positive = sum(bool(im[2]) for im in images.values())
    print(f"Кадров {len(images)}, с объектами {positive}, рамок {count}, пропущено {dict(skipped)}")
    print(f"Медиана короткой стороны рамки: исходник {median(native):.2f} px, весь кадр при входе {a.input} — {median(preview):.2f} px.")
    print(f"На обзоре меньше 2 px у {sum(v < 2 for v in preview) / count:.1%} рамок.")
    print(f"Перекрытие {a.overlap:.0%}, отступ {a.margin} px. K = {a.budget} на кадр.")
    for side in a.tiles:
        total = useful = full = selected = peak = 0
        counts = []
        for w, h, boxes in images.values():
            num, active, most, gains = cover(w, h, boxes, side, a.overlap, a.margin)
            total += num
            useful += active
            full += sum(gains)
            selected += sum(gains[:a.budget])
            peak = max(peak, most)
            if boxes:
                val = n_to_cover(gains, len(boxes), 99)
                if val is not None:
                    counts.append(val)
        print(f"\nОкно {side} × {side} → {a.input}, медиана короткой стороны {median(native)*a.input/side:.2f} px")
        print(f"  Полная сетка: {total} окон на весь набор. С целыми рамками: {useful} ({useful/total:.1%}).")
        print(f"  Доля рамок, которые целиком помещаются хотя бы в одно окно: {full/count:.2%}.")
        print(f"  Доля рамок в выбранных по разметке окнах при лимите K: {selected/count:.2%}.")
        if counts:
            print(f"  Медиана окон для охвата 99% рамок кадра: {median(counts):g} (достижимо на {len(counts)} из {positive} непустых кадров).")
        else:
            print("  При заданной сетке ни один непустой кадр не достигает 99% покрытия.")
        print(f"  Максимум целых рамок в одном окне: {peak}.")
    print("\nВыбор по известным рамкам жадный. Это геометрическое покрытие, без оценки точности детектора или скорости.")


if __name__ == '__main__':
    main()
