"""
omap2014.py -- APD / CaTD computed the way OMAP2014 computes them.

OMAP2014 (the LabVIEW program ``Omap2014KMU.exe``) has no separate calcium
duration code: the same sub-VI, ``CL & APD.vi``, measures APD on the voltage
channel and CaTD on the calcium channel.  Its block diagram was stripped at
build time, but the compiled code and the front panel recovered from the
executable show:

1. the trace inside the analysis window is normalised to 0-1 using the
   **minimum and maximum of that window** (not a baseline taken from the
   whole recording);
2. the duration starts where the rising signal crosses ``AP Foot (%) / 100``;
3. it ends where the falling signal crosses ``1 - AP End (%) / 100`` --
   so ``AP End = 80`` is APD80 / CaTD80;
4. the result is an integer number of frames (the APD and CL outputs are
   16-bit integers): no sub-frame interpolation.

Two details could not be read from the compiled code and are therefore
settings here:

* the default ``AP Foot (%)`` value -- check it on the OMAP2014 front panel
  and set :data:`SETTINGS.foot_pct` to the value your lab used;
* which rising crossing is taken when the window holds more than one --
  ``"first"`` (first frame at or above the foot level from the start of the
  window; what a LabVIEW threshold search from index 0 does) or ``"last"``
  (the last rise through the foot level before the peak).  They differ only
  when the window starts on the tail of the previous beat.

**2014-compatible preset** (``SETTINGS.end_fallback`` with ``foot_pct`` 40):
reverse-engineered from OMAP2014's own per-pixel output (20200809-2 and -3,
PCL 150/130/100, baseline and apamin; 24 sets, ~12 000 pixels).  Two things
beyond the rules above were needed to reproduce it:

* when the trace does not fall back to the end level inside the window,
  OMAP2014 does **not** leave the point blank: it takes the **last frame of
  the window** as the end.  That is what LabVIEW's *Threshold 1D Array*
  returns when the threshold is never crossed, so the duration then equals
  "window end - foot" and depends on where the window was drawn;
* the start level that fits is about **40 %** of the window range (35-50 %
  all fit about as well), not 10 %.

With both, ROI-mean APD80 matched OMAP2014 within -1.1..+1.6 ms in all 12
sets (V4 default: +1..+3 ms, and half the pixels blank where windows were
short), CaTD80 within -3.2..+2.9 ms (V4 default: +3.6..+6.2 ms).  Smoothing,
window normalisation, frame numbering and integer rounding were already the
same as OMAP2014.

Because of (1), OMAP2014 values depend on where the window is drawn: a window
that starts after the foot raises the minimum, shrinks the amplitude and
shortens the duration.  These numbers are offered so results can be compared
with data analysed in OMAP2014; the V3 values (baseline from the whole
recording, sub-frame interpolation) do not depend on the window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SUFFIX = "_O2014"


@dataclass
class Settings:
    foot_pct: float = 40.0     # OMAP2014 "AP Foot (%)", fitted (see above)
    rule: str = "first"        # rising crossing: "first" | "last"
    # no end crossing in the window -> use the window's last frame (LabVIEW
    # Threshold 1D Array behaviour) instead of leaving the point blank
    end_fallback: bool = True


SETTINGS = Settings()
RULES = ("first", "last")

# the "2014-compatible" preset (see the module docstring)
COMPAT_FOOT_PCT = 40.0


def set_compat(on: bool = True, plain_foot_pct: float = 10.0) -> None:
    """Apply the 2014-compatible settings (the defaults: foot 40 %, first
    crossing, window-end fallback), or, with ``on=False``, the literal rules
    read from the compiled VI (``plain_foot_pct`` and blanks where there is
    no crossing) -- kept for testing only; the interface has no such option."""
    SETTINGS.end_fallback = bool(on)
    SETTINGS.rule = "first"
    SETTINGS.foot_pct = COMPAT_FOOT_PCT if on else float(plain_foot_pct)


def durations(W: np.ndarray, levels, dt_ms: float, foot_pct=None,
              rule=None, end_fallback=None) -> dict:
    """OMAP2014 duration for each column of ``W`` (frames x pixels).

    ``W`` is the signal inside the analysis window, upstroke positive (V3's
    processed signal already is).  Returns ``{level: (Npx,) ms}``, NaN where
    the trace never rises through the foot level or never falls back
    through the end level inside the window -- unless ``end_fallback``
    (default ``SETTINGS.end_fallback``) is set, in which case a trace that
    never falls back ends at the window's last frame, as in OMAP2014.
    """
    foot = (SETTINGS.foot_pct if foot_pct is None else foot_pct) / 100.0
    rule = SETTINGS.rule if rule is None else rule
    fallback = SETTINGS.end_fallback if end_fallback is None else end_fallback
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    W = np.asarray(W, dtype=np.float64)
    if W.ndim == 1:
        W = W[:, None]
    tw, npx = W.shape
    out = {lv: np.full(npx, np.nan) for lv in levels}
    if tw < 3 or npx == 0:
        return out
    mn = np.nanmin(W, axis=0)
    rng = np.nanmax(W, axis=0) - mn
    ok_px = rng > 0
    N = np.where(ok_px[None, :], (W - mn) / np.where(ok_px, rng, 1.0), 0.0)
    pk = np.argmax(N, axis=0)                         # (Npx,)
    k = np.arange(tw)[:, None]
    before = k <= pk[None, :]

    above = (N >= foot) & before
    if rule == "first":
        has_up = above.any(axis=0)
        up = np.argmax(above, axis=0)
    else:
        below = (N < foot) & before
        has_below = below.any(axis=0)
        last_below = tw - 1 - np.argmax(below[::-1], axis=0)
        up = last_below + 1
        has_up = has_below & (up <= pk)
    for lv in levels:
        end_level = 1.0 - lv / 100.0
        fall = (N <= end_level) & (k > pk[None, :])
        has_dn = fall.any(axis=0)
        dn = np.argmax(fall, axis=0)
        if fallback:
            dn = np.where(has_dn, dn, tw - 1)
            has_dn = has_dn | (pk < tw - 1)
        good = ok_px & has_up & has_dn
        d = (dn - up).astype(np.float64) * dt_ms
        d[~good] = np.nan
        d[d <= 0] = np.nan
        out[lv] = d
    return out


def beat_window(trace: np.ndarray, peak: int, next_peak: int | None,
                cl_frames: float) -> tuple[int, int]:
    """Window ``[a, b]`` (inclusive frame indices) for one beat when no range
    is drawn: from the diastolic minimum before this beat's upstroke to the
    diastolic minimum before the next one -- the window a careful OMAP2014
    user would draw ("foot to next foot")."""
    n = len(trace)
    look = int(round(0.6 * cl_frames)) if np.isfinite(cl_frames) else 60
    a0 = max(0, peak - max(look, 3))
    a = a0 + int(np.argmin(trace[a0:peak + 1]))
    if next_peak is not None and next_peak > peak + 2:
        b = peak + int(np.argmin(trace[peak:next_peak + 1]))
    else:
        span = int(round(0.95 * cl_frames)) if np.isfinite(cl_frames) else 150
        b = min(n - 1, peak + span)
    return int(a), int(min(b, n - 1))


def describe() -> str:
    return (f"OMAP2014-compatible: window min/max normalisation, "
            f"AP Foot {SETTINGS.foot_pct:g} % ({SETTINGS.rule} crossing) -> "
            f"x % recovery, integer frames"
            + ("; 2014-compatible: no crossing in the window -> window end"
               if SETTINGS.end_fallback else ""))
