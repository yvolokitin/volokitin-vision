"""Frame-only window proposals. No annotations, matching or parameter fitting here."""
from dataclasses import replace

import numpy as np

from .dynamic import Policy, choose_crops, plan
from .prepare import windows
from .selector import rank_windows

LABELS = {
    "grid": "Full grid 1024",
    "fixed": "Fixed grid 1280",
    "pilot01": "Pilot 01 · 8 из 15",
    "pilot02": "Pilot 02 · T = 0,25",
    "strict": "Dynamic без проверки",
    "grid_support": "Full grid с проверкой",
    "dynamic": "Dynamic с проверкой",
    "uncertain": "Неопределённость",
    "overlap": "Адаптивное перекрытие",
    "extra": "Дополнительное окно",
    "compact": "Dynamic · максимум 6",
    "peaks": "Dynamic · сильные пики",
    "compact_peaks": "До 6 окон · сильные пики",
}
WITH_SUPPORT = set(LABELS) - {"grid", "fixed", "pilot01", "strict"}


def support_rule(method):
    # (RF floor relative to the main threshold, minimum local selector heat).
    if method not in WITH_SUPPORT:
        return 1., None
    return (.30, .10) if method in ("peaks", "compact_peaks") else (.60, .05)


def selector_for(method):
    if method not in LABELS:
        raise ValueError(method)
    if method in ("grid", "fixed"):
        return None
    return "v1" if method == "pilot01" else "v2"


def uncertainty(heat):
    # A relative uncertainty proxy, not a calibrated probability. Ignore diffuse noise.
    p = heat ** .25
    return np.where(heat >= .003, 4*p*(1-p), 0)


def with_extra(heat, w, h, side, origins):
    """Offer one more view if uncertain signal is exposed at internal cuts or uncovered."""
    residual = uncertainty(heat)
    ys, xs = np.ogrid[:heat.shape[0], :heat.shape[1]]
    xs, ys = (xs+.5)*w/heat.shape[1], (ys+.5)*h/heat.shape[0]
    for x, y in origins:
        inside = (((x == 0) | (xs >= x+96)) & ((x+side == w) | (xs < x+side-96))
                  & ((y == 0) | (ys >= y+96)) & ((y+side == h) | (ys < y+side-96)))
        residual[inside] = 0
    if residual.sum() < 5:
        return origins
    xy, = plan(.08 * residual, w, h, Policy(side=side, min_windows=1, max_windows=1))
    x, y = xy
    in_view = (xs >= x) & (xs < x+side) & (ys >= y) & (ys < y+side)
    if xy not in origins and residual[in_view].sum() >= 5:
        return [*origins, xy]
    return origins


def propose(method, w, h, heat):
    if method in ("grid", "grid_support", "pilot01"):
        grid = windows(w, h, 1024, 832)
        if method == "pilot01":
            grid = rank_windows(heat, grid, 1024, w, h, 8)
        return 1024, grid
    if method == "fixed":
        return 1280, windows(w, h, 1280, 1040)
    if method not in LABELS:
        raise ValueError(method)
    policy = Policy()
    # Keep Pilot 02's weak-map fallback identical for all variants.
    if heat.sum() >= policy.weak_mass:
        if method == "uncertain":
            heat = heat + .012 * uncertainty(heat)
        elif method == "overlap":
            # Increase overlap for diffuse responses, shrink it for compact peaks.
            concentration = (heat >= .05).sum() / max(1, (heat >= .003).sum())
            policy = replace(policy, margin=96 if concentration < .28 else 32)
        elif method in ("compact", "compact_peaks"):
            policy = replace(policy, max_windows=6)
    side, origins = choose_crops(heat, w, h, policy)
    if method == "extra":
        origins = with_extra(heat, w, h, side, origins)
    return side, origins
