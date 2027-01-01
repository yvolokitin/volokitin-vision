"""Run a native full-frame model or bound the working set of a crop detector."""
from pathlib import Path
from time import perf_counter
import warnings

from PIL import Image

from ..images import open_rgb

from ..detectors import BatchDetector, FrameDetector
from ..export import Result
from ..tiling.seams import SEAM_SCORE, seam_nms
from ..tiling import GridPlanner, WholeImage, nms, project


def _read(source):
    if isinstance(source, Image.Image):
        rgb = open_rgb(source)
        return rgb, rgb
    path = Path(source).expanduser().resolve(strict=True)
    return open_rgb(path), path


def _classes(categories, names):
    if names is None:
        return {c.head_index: c for c in categories}
    names = () if isinstance(names, str) else tuple(names)
    if not names:
        raise ValueError("classes must be a non-empty sequence of names or None")
    unknown = set(names) - {c.name for c in categories}
    if unknown:
        raise ValueError(f"Unknown classes: {sorted(unknown)}")
    return {c.head_index: c for c in categories if c.name in names}


def predict(adapter: BatchDetector | FrameDetector, source, *, classes=None, mode=None,
            tile_size=None, overlap=None, batch_size=4, score=None, iou=None,
            input_size=None, planner=None, merger=None):
    """Tile only batch adapters. A native detector owns its own scheduling.

    In seam modes, candidates include evidence below the requested output
    threshold and, for context, the overview. The stats identify both. If
    only the extra overview runs out of memory we keep the local result,
    warn, and report the effective mode so benchmarks can reject it.

    Without a score the detector's own cutoff applies, 0.25 unless it sets one.
    """
    selected = _classes(adapter.categories, classes)
    native = hasattr(adapter, "predict_frame")
    if mode is None:
        mode = "native" if native else getattr(adapter, "default_mode", "tiled")
    modes = getattr(adapter, "supported_modes", None)
    if modes is not None and mode not in modes:
        raise ValueError(f"{adapter.backend} {adapter.version} supports modes {modes}")
    fixed_iou = getattr(adapter, "whole_iou", None) if mode == "whole" and merger is None else None
    if iou is None:
        iou = 0.5 if fixed_iou is None else fixed_iou
    if score is None:
        score = getattr(adapter, "default_score", 0.25)
    if fixed_iou is not None and iou != fixed_iou:
        raise ValueError(f"{adapter.backend} uses fixed IoU {fixed_iou} in whole mode")
    if type(batch_size) is not int or batch_size < 1 or not (0 <= score <= 1 and 0 <= iou <= 1):
        raise ValueError("Use a positive integer batch_size and score/IoU in [0, 1]")
    maximum = getattr(adapter, "max_batch_size", None)
    if maximum is not None and batch_size > maximum:
        raise ValueError(f"This detector supports batch_size up to {maximum}")
    if native and getattr(adapter, "fixed_inference", None) is not None:
        settings = adapter.fixed_inference
        if (batch_size, iou) != settings:
            raise ValueError(f"Native detector requires batch_size={settings[0]} and iou={settings[1]}")
    if native and (mode != "native" or any(v is not None for v in (planner, input_size, tile_size, overlap))):
        raise ValueError("Native models own routing and input resolution")
    if not native and mode not in ("whole", "tiled", "context"):
        raise ValueError("Batch detectors support whole, tiled and context modes")
    if mode == "context" and merger is not None:
        raise ValueError("context uses its own seam merger")
    # A batch adapter can supply a paired plan and merge rule for its native views.
    views = getattr(adapter, "view_policy", None)
    if callable(views) and planner is None and mode != "context":
        planner, default_merger = views(mode, tile_size, overlap)
        if merger is None:
            merger = default_merger
    seams = merger is None and mode in ("tiled", "context")
    floor = min(score, SEAM_SCORE) if seams else score
    if mode == "whole" and any(v is not None for v in (planner, tile_size, overlap)):
        raise ValueError("whole mode already defines the single input window")
    settings = getattr(adapter, "settings", {})
    def setting(key, value, default):
        if value is None:
            return settings.get(key, default)
        if key in settings and value != settings[key]:
            warnings.warn(f"Overriding checkpoint {key}={settings[key]} with {value}", UserWarning)
        return value

    if not native:
        input_size = setting("input_size", input_size, None)
        if mode in ("tiled", "context") and planner is None:
            tile_size = setting("tile_size", tile_size, 1024)
            overlap = setting("overlap", overlap, 192)
    t0 = perf_counter()
    rgb, origin = _read(source)
    decoded = perf_counter()
    adapter.synchronize()
    start = perf_counter()
    if native:
        windows = [(0, 0, *rgb.size)]
    else:
        planner = planner or (WholeImage() if mode == "whole" else GridPlanner(tile_size, overlap))
        windows = list(planner(rgb))
        if not windows or any(
            any(type(n) is not int for n in (x, y, r, b))
            or not (0 <= x < r <= rgb.width and 0 <= y < b <= rgb.height)
            for x, y, r, b in windows
        ):
            raise ValueError("Planner returned no windows or out-of-image coordinates")
    local_count = len(windows)
    if mode == "context":
        full = (0, 0, *rgb.size)
        crops = [tuple(w) for w in windows if tuple(w) != full]
        # A custom planner may already include the entire frame. Use
        # that view only as evidence unless it is the only input.
        local_count = max(1, len(crops))
        windows = [*crops, full]
    timings = {"decode": (decoded - t0) * 1000, "plan": (perf_counter() - start) * 1000,
               "crop": 0.0, "detector": 0.0, "project": 0.0}
    candidates, joins = [], []
    known = {c.head_index for c in adapter.categories}
    dropped = dict(unknown_head=0, invalid_score=0, invalid_box=0, excluded_class=0, below_score=0)
    sizes, retries = [], []
    overview_failed = False
    offset = 0
    while offset < len(windows):
        # A separate overview batch preserves local batch sizes and shapes.
        end = local_count if offset < local_count else len(windows)
        batch = windows[offset:min(end, offset + batch_size)]
        t = perf_counter()
        stage = "crop"
        images = []
        try:
            images = [rgb if w == (0, 0, *rgb.size) else rgb.crop(w) for w in batch]
            timings[stage] += (perf_counter() - t) * 1000
            stage = "detector"
            t = perf_counter()
            if native:
                rows = [adapter.predict_frame(rgb, score)]
            else:
                options = {} if input_size is None else {"input_size": input_size}
                rows = adapter.predict_batch(images, floor, **options)
            adapter.synchronize()
        except (RuntimeError, MemoryError) as exc:
            allocation_error = isinstance(exc, MemoryError) or any(
                message in str(exc).lower() for message in (
                    "out of memory", "invalid buffer size", "can't allocate memory",
                    "cannot allocate memory", "failed to allocate memory",
                )
            )
            if not allocation_error:
                raise
            if mode == "context" and offset == local_count:
                timings[stage] += (perf_counter() - t) * 1000
                retries.append({"stage": stage, "offset": offset, "failed": 1, "retry": 0})
                overview_failed = True
                windows = windows[:local_count]
                warnings.warn("Out of memory during overview, returning tiled detections", RuntimeWarning)
                break
            if len(batch) == 1:
                raise
            batch_size = len(batch) // 2
            retries.append({"stage": stage, "offset": offset, "failed": len(batch), "retry": batch_size})
            warnings.warn(f"Out of memory at window {offset}, retrying with batch_size={batch_size}", RuntimeWarning)
            timings[stage] += (perf_counter() - t) * 1000
            del images
            continue
        timings["detector"] += (perf_counter() - t) * 1000
        t = perf_counter()
        sizes.append(len(batch))
        for index, (window, predictions) in enumerate(zip(batch, rows, strict=True), offset):
            for p in predictions:
                category = selected.get(p.head_index)
                if not 0 <= p.score <= 1:
                    dropped["invalid_score"] += 1
                elif category is None:
                    dropped["excluded_class" if p.head_index in known else "unknown_head"] += 1
                elif p.score <= floor:
                    dropped["below_score"] += 1
                else:
                    det = project(p, window, index, category)
                    if det is not None:
                        candidates.append(det)
                    else:
                        dropped["invalid_box"] += 1
        offset += len(batch)
        del images, rows
        timings["project"] += (perf_counter() - t) * 1000
    t = perf_counter()
    if native:
        detections = list(candidates)
    elif seams:
        local = [d for d in candidates if d.tile_id < local_count]
        overview = [d for d in candidates if d.tile_id == local_count]
        detections = seam_nms(local, iou, joins=joins, overview=overview, score=score)
    else:
        detections = (merger or nms)(candidates, iou)
    adapter.synchronize()
    end = perf_counter()
    timings.update(merge=(end - t) * 1000, total=(end - start) * 1000)
    stats = dict(mode=mode, windows=windows, batch_sizes=sizes, calls=len(sizes) + sum(r["stage"] == "detector" for r in retries),
                 joins=joins, dropped=dropped, weights_sha256=getattr(adapter, "weights_sha256", None),
                 retries=retries, timings_ms=timings, score=score, iou=None if native else iou,
                 input_size=input_size or getattr(adapter, "default_input_size", None))
    if seams:
        stats.update(candidate_score_exclusive=floor, seam_score_exclusive=SEAM_SCORE,
                     overview_tile_id=local_count if len(windows) > local_count else None)
        if score > floor:
            # These predictions still participate in the merge. Count them
            # separately from those discarded before projection.
            stats["local_candidates_below_score"] = sum(1 for d in local if d.score <= score)
        if mode == "context":
            stats["overview_candidates"] = len(overview)
        if overview_failed:
            stats.update(mode="tiled", requested_mode="context", fallback="overview_out_of_memory")
    if callable(getattr(planner, "view_stats", None)):
        stats.update(planner.view_stats())
    if mode == "whole" and callable(views):
        stats.update(overview_tile_id=0)
    if callable(getattr(adapter, "frame_stats", None)):
        stats = {**adapter.frame_stats(), **stats}
    return Result(adapter.backend, adapter.version, adapter.device, *rgb.size, detections,
                  stats, candidates, origin)
