"""Window replacement rule used by the frozen routing protocol."""

from volokitin_vision.tiling import nms
from .routing import IOU, _inside


def merge(windows, selected, coarse, proposals, *, iou=IOU):
    active = set(selected)
    regions = [windows[i] for i in active]
    keep = [d for d in coarse if not any(_inside(d.xyxy, w) for w in regions)]
    keep.extend(d for d in proposals if d.tile_id in active)
    return nms(keep, iou)
