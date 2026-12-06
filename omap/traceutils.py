"""
traceutils.py -- pure helpers shared by the GUI.

Kept free of any Qt import so the interaction and display logic can be unit
tested without a display server.
"""

from __future__ import annotations

import numpy as np


def normalise_trace(tr, beats=None, pre: int | None = None,
                    post: int | None = None,
                    trim: int = 30, clip=(-1.0, 5.0)) -> np.ndarray:
    """Scale a trace to roughly 0..1 for display.

    When beat positions are known the scale is the *median* range across
    individual beats.  That is immune to motion artefacts or shutter spikes
    elsewhere in the recording, which would otherwise dominate a whole-trace
    percentile range and flatten the real signal.

    The per-beat window spans a whole cycle (a quarter before the peak, three
    quarters after) so that it contains the diastolic baseline as well as the
    transient; a window covering only the transient would put the low
    reference above the true resting level and clip the trace's foot.
    """
    tr = np.asarray(tr, dtype=float)
    core = tr[trim:-trim] if len(tr) > 4 * trim else tr

    lo = hi = None
    if beats is not None and len(beats) >= 3:
        beats = np.asarray(beats)
        cycle = float(np.median(np.diff(beats))) if len(beats) > 1 else 0.0
        if pre is None:
            pre = int(max(5, round(0.25 * cycle))) if cycle > 0 else 20
        if post is None:
            post = int(max(15, round(0.75 * cycle))) if cycle > 0 else 60
        lows, highs = [], []
        for b in beats:
            a, z = int(b) - pre, int(b) + post
            if a < 0 or z >= len(tr):
                continue
            seg = tr[a:z]
            # low reference from the whole cycle (captures diastole), high
            # reference near the very top (the transient is only a small
            # fraction of the cycle, so a 95th percentile would sit well
            # below the real peak and clip it)
            lows.append(np.percentile(seg, 5))
            highs.append(np.percentile(seg, 99.5))
        if len(lows) >= 3:
            lo, hi = float(np.median(lows)), float(np.median(highs))

    if lo is None or hi is None or hi - lo < 1e-12:
        lo = float(np.percentile(core, 1))
        hi = float(np.percentile(core, 99))
    if hi - lo < 1e-12:
        return np.zeros_like(tr)
    # The clip is only a safety valve against pathological artefacts; it is
    # deliberately wide so that genuine beats are never flattened into a fake
    # plateau.  Visual bounding is done by the axis limits instead, where an
    # off-scale excursion reads honestly as leaving the plot.
    return np.clip((tr - lo) / (hi - lo), clip[0], clip[1])


# --------------------------------------------------------------------------- #
# Draggable landmarks (t0, peak, CaD30 ...) on the kinetics plots
# --------------------------------------------------------------------------- #

# Which landmarks may sit where.  Automatic detection can be a frame or two
# out on a noisy trace, so every landmark can be corrected by hand -- but not
# into an order that has no physiological meaning (a foot after the peak, a
# repolarisation crossing before it).  The drag is bounded instead of being
# rejected afterwards, so the point simply stops where it may not go.
_UPSTROKE_MARKS = ("10%", "90%", "activation")


def landmark_bounds(name: str, marks: dict, t_lo: float, t_hi: float):
    """Allowed ``(lo, hi)`` time range for dragging landmark ``name``.

    ``marks`` is the current ``{name: (time_ms, value)}`` mapping; the bounds
    are relative to the landmarks that anchor the transient (t0 and peak), so
    they follow those as they are moved.
    """
    def tm(key, default):
        v = marks.get(key)
        t = v[0] if isinstance(v, (tuple, list)) else v
        try:
            t = float(t)
        except (TypeError, ValueError):
            return default
        return t if np.isfinite(t) else default

    t0 = tm("t0", t_lo)
    peak = tm("peak", t_hi)
    if name == "t0":
        return (t_lo, peak)
    if name == "peak":
        return (t0, t_hi)
    if name in _UPSTROKE_MARKS:
        return (t0, peak)
    # everything else (T50, CaDxx, APDxx) lives on the decay
    return (peak, t_hi)


def snap_to_trace(t, y, t_target, bounds=None):
    """``(time, value)`` on the trace nearest ``t_target``.

    Landmarks are dragged *along the waveform*: only the time is chosen by
    the mouse, the height is read off the trace.  That keeps a landmark
    meaning "this moment of the transient" instead of drifting into empty
    space where the amplitude it implies would be fiction.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size == 0:
        return (float("nan"), float("nan"))
    lo, hi = (float(t[0]), float(t[-1])) if bounds is None else bounds
    lo = max(float(lo), float(t[0]))
    hi = min(float(hi), float(t[-1]))
    if hi < lo:
        lo = hi = float(min(max(float(t_target), float(t[0])), float(t[-1])))
    tt = float(min(max(float(t_target), lo), hi))
    return (tt, float(np.interp(tt, t, y)))


def nearest_landmark(marks: dict, x: float, ypt: float,
                     x_span: float, y_span: float, radius: float = 0.05):
    """Name of the landmark nearest ``(x, ypt)``, or ``None`` if none is close.

    Distance is measured in axes fractions rather than data units, so a hit
    feels the same whether the plot spans 100 ms or 1000, and both axes count
    (several landmarks share a time but sit at different heights).
    """
    if not marks or not np.isfinite(x_span) or x_span <= 0 \
            or not np.isfinite(y_span) or y_span <= 0:
        return None
    best, best_d = None, None
    for name, pos in marks.items():
        if not isinstance(pos, (tuple, list)) or len(pos) != 2:
            continue
        tm, val = pos
        if tm is None or val is None:
            continue
        tm, val = float(tm), float(val)
        if not (np.isfinite(tm) and np.isfinite(val)):
            continue
        d = float(np.hypot((tm - x) / x_span, (val - ypt) / y_span))
        if d <= radius and (best_d is None or d < best_d):
            best, best_d = name, d
    return best


def ellipse_mask(shape, cy: float, cx: float, ry: float, rx: float):
    """Boolean (H, W) mask of an axis-aligned ellipse / circle.

    ``shape`` is (H, W).  Radii are in pixels; a circle is simply ry == rx.
    """
    h, w = shape
    ry = max(float(ry), 1e-6)
    rx = max(float(rx), 1e-6)
    yy, xx = np.ogrid[0:h, 0:w]
    return (((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0


def polygon_mask(shape, verts):
    """Boolean (H, W) mask of an arbitrary polygon / freehand outline.

    ``verts`` is a sequence of (x, y) points in pixel coordinates.  Pixel
    centres inside the closed path are selected.
    """
    from matplotlib.path import Path

    h, w = shape
    verts = np.asarray(verts, dtype=float)
    if verts.ndim != 2 or len(verts) < 3:
        return np.zeros((h, w), dtype=bool)
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.column_stack([xx.ravel(), yy.ravel()])
    inside = Path(verts).contains_points(pts)
    return inside.reshape(h, w)


def unsmoothed_pixel_trace(raw_stack, y: int, x: int, inverted: bool,
                           fps: float, baseline_window_ms: float = 200.0):
    """One pixel's trace with **no spatial or temporal smoothing**.

    Polarity and baseline drift are still handled, so the result lines up with
    the processed trace and the only difference is the filtering.  Used by the
    "raw overlay" so the effect of smoothing can be judged directly rather
    than taken on trust.
    """
    tr = np.asarray(raw_stack[:, y, x], dtype=np.float64)
    if inverted:
        tr = -tr
    win = max(3, int(round(baseline_window_ms * fps / 1000.0)))
    if win < tr.size:
        try:
            from scipy.ndimage import minimum_filter1d, uniform_filter1d
            base = minimum_filter1d(tr, size=win, mode="nearest")
            base = uniform_filter1d(base, size=win, mode="nearest")
        except Exception:
            base = np.full_like(tr, np.percentile(tr, 5))
        tr = tr - base
    return tr


def _zscore(img):
    img = np.asarray(img, dtype=float)
    return (img - img.mean()) / (img.std() + 1e-9)


def image_alignment(img_a, img_b) -> tuple[float, float]:
    """Correlation of two camera views, as recorded and left-right mirrored.

    Returns ``(r_as_recorded, r_mirrored)``.
    """
    a = _zscore(img_a)
    b = np.asarray(img_b, dtype=float)
    if a.shape != b.shape:
        return (float("nan"), float("nan"))
    return (float((a * _zscore(b)).mean()),
            float((a * _zscore(b[:, ::-1])).mean()))


def should_mirror(img_a, img_b) -> bool:
    """Whether camera B must be flipped to line up with camera A.

    Decided from the images themselves rather than from the ``cam2_mirror``
    header flag: on MiCAM systems that flag records that the acquisition
    software *already* corrected the second camera, so honouring it again
    would pull the two views out of register.
    """
    straight, mirrored = image_alignment(img_a, img_b)
    if not (np.isfinite(straight) and np.isfinite(mirrored)):
        return False
    return mirrored > straight


def nearest_cursor(cursors, y: float, x: float,
                   radius: float = 10.0) -> int | None:
    """Index of the cursor within ``radius`` of (y, x), else ``None``.

    When several cursors are in range the closest one wins, so overlapping
    cursors can still be picked apart by clicking nearer to one of them.
    """
    best, best_d = None, None
    for i, cur in enumerate(cursors):
        if cur is None:
            continue
        d = float(np.hypot(cur[0] - y, cur[1] - x))
        if d <= radius and (best_d is None or d < best_d):
            best, best_d = i, d
    return best
