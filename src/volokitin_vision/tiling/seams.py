"""Join matching observations across the *internal* sides of overlapping tiles."""
from collections import defaultdict
from math import floor

from . import Detection, iou, nms

# Fixed evidence level for changing geometry. The output score threshold
# remains independent, including zero for an untruncated AP sweep.
SEAM_SCORE = 0.25


def _intersection(a, b):
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _envelope(a, b):
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _touches(d, side):
    return abs(d.xyxy[side] - d.window[side]) <= 1.5


def _cut_sides(d, peers=()):
    # Subpixel predictions rarely end exactly at the crop boundary.
    for side in range(4):
        axis = side % 2
        margin = min(12, (d.window[axis + 2] - d.window[axis]) * 0.01)
        if abs(d.xyxy[side] - d.window[side]) > margin:
            continue
        # A nearby uncut person can win local NMS against the actual cut
        # view. Do not let that winner take over the loser's seam.
        if not _touches(d, side) and any(
                p.category_id == d.category_id and _touches(p, side) and _area(p) >= _area(d)
                and iou(p.xyxy, d.xyxy) > .5 for p in peers):
            continue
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


def _anchor(d, global_views):
    best = max(global_views[d.category_id], key=lambda g: iou(g.xyxy, d.xyxy), default=None)
    return best if best is not None and iou(best.xyxy, d.xyxy) >= .5 else None


def _local_survivors(by_window, threshold):
    """Resolve non-transitive suppression before joining across windows.

    A beats B from the next window, B beats C within that window, yet A
    and C survive together. Joining A to B can then erase C a second time.
    Defer C to the final NMS unchanged. B can still identify clipped
    fragments in another view, but must not enlarge A or replace it.
    """
    local = [d for w in sorted(by_window) for d in nms(by_window[w], threshold)]
    if len(local) == sum(map(len, by_window.values())):
        return local, [], set()
    seen = set(local)
    rescued = [d for d in nms((d for ds in by_window.values() for d in ds), threshold)
               if d not in seen]
    if not rescued:
        return local, [], set()
    conflicts = defaultdict(list)
    for d in rescued:
        conflicts[d.window, d.category_id].append(d)
    blocked = {i for i, d in enumerate(local) if any(
        iou(d.xyxy, other.xyxy) > threshold for other in conflicts.get((d.window, d.category_id), ())
    )}
    return local, rescued, blocked


def _assemble(detections, iou_threshold, global_views):
    """Match the part visible in both windows before final class NMS.

    A contained view yields to a more complete observation even at a higher
    score. Opposite cuts are stitched only along a shared row/column and
    with one observation per tile. Unmatched and outer edges survive.
    """
    by_window = defaultdict(list)
    for d in detections:
        by_window[d.window].append(d)
    if len(by_window) < 2:
        return detections, {}
    boxes, rescued, blocked = _local_survivors(by_window, iou_threshold)
    cuts = [set(_cut_sides(d, by_window[d.window])) for d in boxes]
    anchors = [_anchor(d, global_views) for d in boxes]
    bins = defaultdict(list)
    for idx, d in enumerate(boxes):
        for cell in _cells(d):
            bins[cell].append(idx)
    links, fragments = [], blocked.copy()
    for i, a in enumerate(boxes):
        if not cuts[i]:
            continue
        for j in {k for cell in _cells(a) for k in bins[cell]}:
            b = boxes[j]
            overlap = iou(a.xyxy, b.xyxy)
            if a.window == b.window or not overlap or (j in blocked and overlap > iou_threshold):
                continue
            if anchors[i] and anchors[j] and anchors[i] != anchors[j]:
                continue
            sides = [s for s in cuts[i] if _extends(a, b, s)]
            if not sides:
                continue
            observed = _intersection(a.window, b.window)
            agreement = iou(_intersection(a.xyxy, observed), _intersection(b.xyxy, observed))
            if agreement < 0.65:
                continue
            opposite = [
                s for s in sides
                if (s + 2) % 4 in cuts[j] and _extends(b, a, (s + 2) % 4)
                and a.window[1 - s % 2::2] == b.window[1 - s % 2::2]
            ]
            if opposite:
                # Large boxes may fall a few pixels short in one view. Two
                # loose edges alone are insufficient evidence of a shared cut.
                if not any(_touches(a, s) or _touches(b, (s + 2) % 4) for s in opposite):
                    proposal = _envelope(a.xyxy, b.xyxy)
                    if not any(iou(g.xyxy, proposal) >= .8 for g in global_views[a.category_id]):
                        continue
                if i < j:
                    links.append((-agreement, -min(a.score, b.score), i, j))
            elif ((any(_touches(a, s) for s in sides) or (agreement >= .7 and _area(a) >= 1024))
                  and iou(a.xyxy, _intersection(a.xyxy, b.xyxy)) >= .9
                  and _area(b) > _area(a) and not any(_extends(b, a, s) for s in cuts[j])):
                fragments.add(i)

    # A component represents views of one object, never two from one tile.
    parent = list(range(len(boxes)))
    members = {i: {b.tile_id} for i, b in enumerate(boxes)}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for _, _, i, j in sorted(links):
        if i in fragments or j in fragments:
            continue
        left, right = find(i), find(j)
        if left == right or not members[left].isdisjoint(members[right]):
            continue
        if anchors[left] and anchors[right] and anchors[left] != anchors[right]:
            continue
        anchors[left] = anchors[left] or anchors[right]
        members[left].update(members.pop(right))
        parent[right] = left
        a, b = boxes[left], boxes[right]
        boxes[left] = Detection(a.category_id, a.name, max(a.score, b.score),
                                _envelope(a.xyxy, b.xyxy), -1, _envelope(a.window, b.window))
    # Joining along one axis can expose a clipped view on the other axis.
    # Restrict this second pass to newly assembled objects.
    stitched = [i for i, ids in members.items() if len(ids) > 1]
    for i in members:
        a = boxes[i]
        for j in stitched:
            b = boxes[j]
            if a.category_id != b.category_id or _area(a) >= _area(b):
                continue
            if anchors[i] and anchors[j] and anchors[i] != anchors[j]:
                continue
            if (any(_extends(a, b, side) for side in cuts[i])
                    and iou(a.xyxy, _intersection(b.xyxy, a.window)) > 0.5
                    and iou(a.xyxy, _intersection(b.xyxy, a.xyxy)) >= 0.9):
                fragments.add(i)
                break
    provenance = {boxes[i]: sorted(ids) for i, ids in members.items() if len(ids) > 1}
    return [boxes[i] for i in members if i not in fragments] + rescued, provenance


def _corroborated_fragment(a, local, raw, overview):
    """Require two independent views of the larger object at a real cut."""
    if a.tile_id < 0 or _area(a) < 1024:
        return False
    sides = [s for s in _cut_sides(a) if _touches(a, s)]
    if not sides:
        return False

    def extends(b):
        return any(_extends(a, b, side) for side in sides)

    def contains(b):
        return iou(a.xyxy, _intersection(a.xyxy, b.xyxy)) >= .8

    # Independent evidence of another object vetoes fragment suppression.
    for pool in (raw, overview):
        for other in pool:
            if other.window == a.window or iou(a.xyxy, other.xyxy) < .5:
                continue
            # A second window can see past this edge even when its box
            # ends at the exact same pixel as the first observation.
            if any(other.window[s] < a.window[s] if s < 2 else other.window[s] > a.window[s]
                   for s in sides):
                return False
    for b in local:
        if b.window == a.window or _area(b) <= _area(a) or not extends(b):
            continue
        inside = contains(b)
        if inside and (b.tile_id < 0 or any(
                d.window not in (a.window, b.window) and iou(d.xyxy, b.xyxy) >= .5 for d in raw)):
            return True
        if any(extends(g) and iou(g.xyxy, b.xyxy) >= .5 and (inside or contains(g)) for g in overview):
            return True
    return False


def seam_nms(detections, iou_threshold, *, joins=None, overview=(), score=0.0):
    """Stitch strong views, then retain the low-score tail for evaluation.

    Overview detections can confirm a fragment but never become outputs.
    Supply all candidates above min(score, SEAM_SCORE) for a stable sweep.
    """
    strong, weak = [], []
    for d in detections:
        (strong if d.score > SEAM_SCORE else weak).append(d)
    global_views = defaultdict(list)
    for d in nms((d for d in overview if d.score > SEAM_SCORE), iou_threshold):
        global_views[d.category_id].append(d)
    assembled, provenance = _assemble(strong, iou_threshold, global_views)
    merged = nms(assembled + weak, iou_threshold)
    by_class = defaultdict(list)
    local = defaultdict(list)
    for d in strong:
        by_class[d.category_id].append(d)
    for d in merged:
        if d.score > SEAM_SCORE:
            local[d.category_id].append(d)
    merged = [d for d in merged if d.score > score and (
        d.score <= SEAM_SCORE or not _corroborated_fragment(
            d, local[d.category_id], by_class[d.category_id], global_views[d.category_id]))]
    if joins is not None:
        joins.extend({"detection": i, "tile_ids": provenance[d]}
                     for i, d in enumerate(merged) if d.tile_id == -1)
    return merged
