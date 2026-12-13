"""Join matching observations across the *internal* sides of overlapping tiles."""
from collections import defaultdict
from math import floor

from . import Detection, iou, nms


def _intersection(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _envelope(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _cut_sides(d):
    # Subpixel predictions rarely end exactly at the crop boundary.
    for side in range(4):
        axis = side % 2
        margin = min(8, (d.window[axis + 2] - d.window[axis]) * 0.01)
        if abs(d.xyxy[side] - d.window[side]) <= margin:
            yield side


def _extends(a, b, side):
    # b has actually seen pixels beyond a's edge. This rules out frame edges.
    sign = -1 if side < 2 else 1
    return sign * (b.xyxy[side] - a.window[side]) > 0


def _cells(d):
    x, y, r, b = d.xyxy
    for i in range(floor(x / 256), floor(r / 256) + 1):
        for j in range(floor(y / 256), floor(b / 256) + 1):
            yield d.category_id, i, j


def _area(d):
    x, y, r, b = d.xyxy
    return (r - x) * (b - y)


def seam_nms(detections, iou_threshold, *, joins=None):
    """Match the part visible in both windows, then apply ordinary class NMS.

    A contained view yields to a more complete observation even at a higher
    score. Opposite cuts are stitched only along a shared row/column and
    with one observation per tile. Unmatched and outer edges survive.
    """
    by_window = defaultdict(list)
    for d in detections:
        by_window[d.window].append(d)
    if len(by_window) < 2:
        return nms((d for group in by_window.values() for d in group), iou_threshold)
    boxes = [d for w in sorted(by_window) for d in nms(by_window[w], iou_threshold)]
    cuts = [set(_cut_sides(d)) for d in boxes]
    bins = defaultdict(list)
    for idx, d in enumerate(boxes):
        for cell in _cells(d):
            bins[cell].append(idx)
    links, fragments = [], set()
    for i, a in enumerate(boxes):
        if not cuts[i]:
            continue
        for j in {k for cell in _cells(a) for k in bins[cell]}:
            b = boxes[j]
            if a.window == b.window or not iou(a.xyxy, b.xyxy):
                continue
            sides = [s for s in cuts[i] if _extends(a, b, s)]
            if not sides:
                continue
            observed = _intersection(a.window, b.window)
            agreement = iou(_intersection(a.xyxy, observed), _intersection(b.xyxy, observed))
            if agreement < 0.65:
                continue
            opposite = any(
                (s + 2) % 4 in cuts[j] and _extends(b, a, (s + 2) % 4)
                and a.window[1 - s % 2::2] == b.window[1 - s % 2::2]
                for s in sides
            )
            if opposite:
                if i < j:
                    links.append((-agreement, i, j))
            elif _area(b) > _area(a) and not any(_extends(b, a, s) for s in cuts[j]):
                fragments.add(i)

    # A component represents views of one object, never two from one tile.
    parent = list(range(len(boxes)))
    members = {i: {b.tile_id} for i, b in enumerate(boxes)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, i, j in sorted(links):
        if i in fragments or j in fragments:
            continue
        left, right = find(i), find(j)
        if left == right or not members[left].isdisjoint(members[right]):
            continue
        members[left].update(members.pop(right))
        parent[right] = left
        a, b = boxes[left], boxes[right]
        boxes[left] = Detection(a.category_id, a.name, max(a.score, b.score),
                                _envelope(a.xyxy, b.xyxy), -1, _envelope(a.window, b.window))
    # Joining along one axis can expose a clipped view on the other axis.
    # Restrict this second pass to newly assembled objects.
    stitched = [boxes[i] for i, ids in members.items() if len(ids) > 1]
    for i in members:
        a = boxes[i]
        for b in stitched:
            if a.category_id != b.category_id or _area(a) >= _area(b):
                continue
            if (any(_extends(a, b, side) for side in _cut_sides(a))
                    and iou(a.xyxy, _intersection(b.xyxy, a.window)) > 0.5
                    and iou(a.xyxy, _intersection(b.xyxy, a.xyxy)) >= 0.9):
                fragments.add(i)
                break
    merged = nms((boxes[i] for i in members if i not in fragments), iou_threshold)
    if joins is not None:
        provenance = {boxes[i]: sorted(ids) for i, ids in members.items() if len(ids) > 1}
        joins.extend({"detection": i, "tile_ids": provenance[d]}
                     for i, d in enumerate(merged) if d.tile_id == -1)
    return merged
