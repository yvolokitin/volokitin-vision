"""Диагностический фильтр обрезанных дубликатов после NMS для одного класса."""

import numpy as np


def filter_seams(preds, origins, side, width, height):
    """Вернуть xyxy_score в прежнем порядке. Координаты в пикселях полного кадра.

    После NMS источник рамки неизвестен. Проверяем только подходящие стороны
    реально использованных окон, включая длину ребра при разреженной сетке.
    Каждое решение принимается по исходным предсказаниям, без разметки.
    """
    rows = np.asarray(preds)
    if not rows.size:
        return rows.reshape(0, 5)
    if rows.ndim != 2 or rows.shape[1] != 5:
        raise ValueError("Ожидался массив xyxy_score формы (N, 5)")

    boxes = rows.astype(float, copy=False)
    area = (boxes[:, 2:4] - boxes[:, :2]).prod(axis=1)
    remove = np.zeros(len(rows), dtype=bool)
    for x, y in origins:
        for edge, line in enumerate((x, y, x + side, y + side)):
            axis = edge % 2
            other = 1 - axis
            if not 0 < line < (width, height)[axis]:
                continue
            start = (x, y)[other]
            stop = min(start + side, (width, height)[other])
            # Большая рамка должна пересекать ребро окна, а не только касаться его.
            crosses = (boxes[:, axis] < line) & (line < boxes[:, axis + 2])
            near = (np.abs(boxes[:, edge] - line) <= 4) & ~remove
            for i in np.flatnonzero(near):
                box = boxes[i]
                candidates = boxes[crosses & (area > area[i]) & (boxes[:, 4] >= box[4])]
                if not len(candidates):
                    continue
                lo = np.maximum(candidates[:, :2], box[:2])
                hi = np.minimum(candidates[:, 2:4], box[2:4])
                on_edge = (lo[:, other] < stop) & (hi[:, other] > start)
                intersection = np.maximum(0, hi - lo).prod(axis=1)
                remove[i] = np.any(on_edge & (intersection >= 0.8 * area[i]))
    return rows[~remove]
