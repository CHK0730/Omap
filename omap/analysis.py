"""
analysis.py -- action-potential and calcium-transient analysis.

Works on a :class:`~omap.preprocess.Processed` stack whose signals are
upward-going with baseline near zero.  Provides:

    * beat / peak detection on a global or per-pixel trace
    * activation map (time of maximum upstroke, dF/dt max)
    * APD / CaT duration maps (APDxx, CaTDxx) by up/down threshold crossing
    * amplitude, time-to-peak, rise time
    * calcium (or voltage) decay time-constant tau (mono-exponential fit)
    * single-trace parameter extraction for the ROI viewer
    * conduction velocity from the activation map
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from . import omap2014 as o2014

try:
    from scipy.optimize import curve_fit
    from scipy.signal import find_peaks
    _HAVE_SCIPY = True
except Exception:                                    # pragma: no cover
    _HAVE_SCIPY = False


# A duration this large a fraction of the pacing cycle length is not a
# measurement.  Repolarisation is followed past the end of a narrow selection
# so that a short hand-drawn box still yields a value, but that search must not
# be allowed to run into the *following* transient: when the trace never
# reaches the level on its own beat -- a calcium transient at fast pacing that
# has not fully relaxed before the next release is the usual case -- the first
# crossing found belongs to the next beat's decay and the reported duration
# lands just under one cycle.  That is how a CaTD80 of 99 ms appeared at a
# 100 ms cycle length, breaking restitution (it should *shorten* with rate).
# Such a value is rejected rather than reported: a blank that says "could not
# be measured" is recoverable, a plausible-looking wrong number is not.
DUR_CL_FRAC = 0.9

# How far the steepest point of an upstroke must stand out from a pixel's own
# frame-to-frame noise before it is accepted as an activation, expressed as
# (dF/dt at that point) / (noise per frame).  Measured on MC050808-004: a
# genuine action-potential upstroke sits around 3.3, a pixel that has not
# activated inside the window around 1.3.
#
# This is a calibration, not a derivation, and it is not a sharp line: the
# statistic is a maximum over every frame of the window, so on pure noise its
# expected value grows slowly with the window length and can reach ~2 over a
# few hundred frames.  1.5 was chosen because it rejects nothing on the clean
# beats of that recording and ~30 % on the worst one; a different preparation
# may want a different value, which is why it is a parameter rather than a
# constant buried in the code.
MIN_UPSTROKE_SNR = 1.5

# Where a duration (APD / CaTD) starts in the per-pixel maps and ROI Excel.
#
#   "maxslope"  dF/dt max -- the activation time.  The usual start point for
#               the optical APD (Efimov et al. 2004; Laughner et al. 2012),
#               and the one used for Vm.
#   "t0"        the foot of the upstroke: the last rise through baseline + 5 %
#               of amplitude before the upstroke.  Same landmark as t0 in the
#               Calcium tab (calcium.py), so CaTD there and here start at the
#               same point, as CaD does in Jaimes et al. 2016.
#   "d2max"     d2F/dt2 max between the foot and dF/dt max -- the initiation
#               of the calcium departure Jaimes et al. recommend.  Offered as
#               an option only: a second derivative of a single pixel is very
#               noise-sensitive.
#
# The calcium upstroke is slow, so these differ by several ms: on a synthetic
# transient with known onset (tests/synthetic_ca.py) d2max sits 2.2 ms after
# the onset, t0 3.0 ms and dF/dt max 7.5 ms.  Measuring CaTD from dF/dt max
# borrowed the voltage convention and shortened every CaTD by that gap.
DURATION_STARTS = ("maxslope", "t0", "d2max")
CA_DURATION_START = "t0"
VM_DURATION_START = "maxslope"
FOOT_FRAC = 0.05


# How far before the steepest point of the upstroke the diastolic level used
# for the foot t0 is looked for.
FOOT_LOOKBACK_MS = 30.0


def diastolic_level(y, peak_idx: int, dt_ms: float,
                    lookback_ms: float = FOOT_LOOKBACK_MS):
    """Baseline of a transient: the local diastolic level before it rises.

    The median of the 5 frames around the minimum in the ``lookback_ms``
    before the steepest point of the upstroke.  This is the single baseline
    definition used everywhere in V3 -- the Calcium and APD tabs, the ROI
    waveform values, the per-pixel maps and the ROI Excel -- for the
    amplitude, t0, the 10/90 % upstroke points and every APDx / CaDx level.

    Earlier versions used a percentile instead (of the analysis window in the
    tabs, of the whole recording in the maps).  A percentile depends on the
    rest of the window: a slowly drifting diastole or a dip later in the
    cycle pulls it below the level the beat actually starts from (t0 landed
    30 ms early on one action potential), on a noisy single pixel it sits
    ~1.6 noise SD below the floor, and at fast pacing, where the transient
    never relaxes fully, it is not the level this beat departs from.  The
    level just before the upstroke is, by definition, that level -- and it is
    what a "baseline" line drawn on the transient means to the eye.

    Returns ``(level, i_min, i_act)``: the level, the index of the minimum,
    and the index of dF/dt max.
    """
    y = np.asarray(y, dtype=float)
    peak_idx = int(min(max(peak_idx, 1), len(y) - 1))
    dy = np.gradient(y)
    act = int(np.argmax(dy[:peak_idx + 1]))
    w = max(3, int(round(lookback_ms / dt_ms)))
    lo = max(0, act - w)
    m = lo + int(np.argmin(y[lo:act + 1]))
    loc = float(np.median(y[max(0, m - 2):m + 3]))
    return loc, m, act


def local_foot(y, peak_idx: int, peak_val: float, dt_ms: float,
               lookback_ms: float = FOOT_LOOKBACK_MS, base=None):
    """Foot of the upstroke (t0): the last rise through baseline + FOOT_FRAC
    of the amplitude before the steepest point.

    ``base`` defaults to :func:`diastolic_level`; pass a value to use a
    baseline set by hand.  Returns ``(foot_i, level, clipped)``: the last
    frame at or below the level (the crossing lies between it and the next
    frame), the level itself, and whether the diastolic minimum sat on the
    first frame -- i.e. the foot may lie before the window.
    """
    y = np.asarray(y, dtype=float)
    loc, m, act = diastolic_level(y, peak_idx, dt_ms, lookback_ms)
    b = loc if base is None else float(base)
    level = b + FOOT_FRAC * (float(peak_val) - b)
    below = np.where(y[m:act + 1] <= level)[0]
    foot_i = m + int(below[-1]) if len(below) else m
    return foot_i, level, m == 0


def duration_start_for(role: str) -> str:
    """Start landmark of APD/CaTD for a channel role ("Vm" / "Ca")."""
    return CA_DURATION_START if role == "Ca" else VM_DURATION_START


# --------------------------------------------------------------------------- #
# Beat detection
# --------------------------------------------------------------------------- #
def global_trace(proc, mask=None, hot_fraction: float = 0.0) -> np.ndarray:
    """Mean signal over tissue.

    ``hot_fraction`` > 0 averages only the brightest-signal pixels (by
    amplitude), which gives a cleaner beat-detection trace when signal is
    localised.  ``hot_fraction=0.2`` keeps the top 20 %.
    """
    m = proc.mask if mask is None else mask
    if not m.any():
        return proc.dff.mean(axis=(1, 2))
    if hot_fraction and hot_fraction > 0:
        amp = proc.amplitude
        thr = np.nanpercentile(amp[m], 100 * (1 - hot_fraction))
        hot = m & (amp >= thr)
        if hot.sum() >= 4:
            return proc.dff[:, hot].mean(axis=1)
    return proc.dff[:, m].mean(axis=1)


def detect_beats(trace: np.ndarray, fps: float,
                 min_cycle_ms: float = 60.0,
                 prominence_frac: float = 0.3,
                 edge_trim_ms: float = 30.0) -> np.ndarray:
    """Return frame indices of detected peaks in an upward-going trace.

    The signal range for the prominence threshold is estimated robustly and
    the first/last ``edge_trim_ms`` are ignored, because MiCAM recordings
    often carry a shutter artefact in the opening and closing frames.
    """
    t = np.asarray(trace, dtype=np.float64)
    n = len(t)
    trim = int(round(edge_trim_ms * fps / 1000.0))
    lo, hi = trim, n - trim
    if hi - lo < 5:
        lo, hi = 0, n
    core = t[lo:hi]
    # robust range: ignore the extreme 2 % that shutter spikes live in
    rng = np.percentile(core, 98) - np.percentile(core, 2)
    if rng < 1e-9:
        return np.array([], dtype=int)
    distance = max(1, int(round(min_cycle_ms * fps / 1000.0)))
    prominence = prominence_frac * rng
    if _HAVE_SCIPY:
        peaks, _ = find_peaks(core, distance=distance, prominence=prominence)
        return peaks + lo
    thr = np.median(core) + prominence
    peaks = []
    i = 1
    while i < len(core) - 1:
        if core[i] >= thr and core[i] >= core[i - 1] and core[i] > core[i + 1]:
            if not peaks or i - peaks[-1] >= distance:
                peaks.append(i)
        i += 1
    return np.array(peaks, dtype=int) + lo


# --------------------------------------------------------------------------- #
# Single-trace parameters
# --------------------------------------------------------------------------- #
@dataclass
class TraceParams:
    activation_ms: float = np.nan     # time of dF/dt max, relative to window
    peak_ms: float = np.nan
    amplitude: float = np.nan
    apd50_ms: float = np.nan
    apd80_ms: float = np.nan
    apd90_ms: float = np.nan
    time_to_peak_ms: float = np.nan
    tau_ms: float = np.nan            # decay time constant
    upstroke_dvdt: float = np.nan


def _exp_decay(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def analyse_trace(trace: np.ndarray, fps: float,
                  peak_idx: int | None = None,
                  levels=(50, 80, 90),
                  cycle_length_ms: float | None = None) -> TraceParams:
    """Extract AP/CaT parameters from a single beat trace.

    ``trace`` should span roughly one cycle with the upstroke near the start.

    The repolarisation crossing is looked for only within this beat's own
    decay, and -- when ``cycle_length_ms`` is known -- a duration that fills
    more than :data:`DUR_CL_FRAC` of the cycle is rejected as a crossing found
    on the following beat.
    """
    t = np.asarray(trace, dtype=np.float64)
    dt_ms = 1000.0 / fps
    n = len(t)
    if n < 5:
        return TraceParams()

    baseline = np.percentile(t, 10)
    if peak_idx is None:
        peak_idx = int(np.argmax(t))
    peak_val = t[peak_idx]
    amp = peak_val - baseline
    if amp < 1e-9:
        return TraceParams()

    # upstroke: max derivative before the peak
    deriv = np.gradient(t) * fps
    pre = deriv[: peak_idx + 1]
    up_idx = int(np.argmax(pre)) if len(pre) else 0
    dvdt = float(deriv[up_idx]) if len(deriv) else np.nan

    # activation time = time of max upstroke
    activation_ms = up_idx * dt_ms
    peak_ms = peak_idx * dt_ms
    ttp = (peak_idx - up_idx) * dt_ms

    params = TraceParams(
        activation_ms=activation_ms,
        peak_ms=peak_ms,
        amplitude=amp,
        time_to_peak_ms=ttp,
        upstroke_dvdt=dvdt,
    )

    # duration at each repolarisation level
    # stop the downstroke search at the next upstroke: past it the trace is
    # rising again and the level can only be crossed on the wrong beat
    end_i = decay_end_index(t, peak_idx, amp)
    cl_cap = (DUR_CL_FRAC * cycle_length_ms
              if cycle_length_ms is not None and np.isfinite(cycle_length_ms)
              and cycle_length_ms > 0 else np.inf)
    # The rising crossing is looked for from the foot of the upstroke (the
    # diastolic minimum before the peak), not from the steepest point.  The
    # 80 % / 90 % thresholds lie at 20 % / 10 % of amplitude, which a
    # calcium upstroke crosses *before* its steepest point; searching from
    # there found the signal already above threshold and returned the
    # steepest point itself, so CaTD80/90 silently became "dF/dt max ->
    # crossing" and came out 2-4 ms short (8 ms at CL 150) on synthetic data
    # with known kinetics.  The last sub-threshold frame before the peak is
    # used, so a noise blip early in the rise cannot trigger the crossing.
    foot_idx = int(np.argmin(t[: peak_idx + 1])) if peak_idx > 0 else 0
    apd = {}
    for lvl in levels:
        frac = lvl / 100.0
        thresh = peak_val - frac * amp
        # upstroke crossing (before peak)
        up_cross = _last_rise_cross(t, foot_idx, peak_idx, thresh)
        # downstroke crossing (after peak, within this beat's decay)
        down_cross = _interp_cross(t, peak_idx, end_i, thresh, rising=False)
        if up_cross is not None and down_cross is not None:
            dur = (down_cross - up_cross) * dt_ms
            apd[lvl] = dur if dur <= cl_cap else np.nan
        else:
            apd[lvl] = np.nan
    params.apd50_ms = apd.get(50, np.nan)
    params.apd80_ms = apd.get(80, np.nan)
    params.apd90_ms = apd.get(90, np.nan)

    # decay tau: fit exponential from peak to end of window
    params.tau_ms = _fit_tau(t, peak_idx, baseline, dt_ms)
    return params


def _last_rise_cross(t, i0, i1, thresh):
    """Interpolated index where the rise from ``i0`` to peak ``i1`` last
    passes upward through ``thresh`` (``None`` if never below it)."""
    if i1 <= i0:
        return None
    seg = t[i0:i1 + 1]
    below = np.where(seg < thresh)[0]
    if len(below) == 0:
        return None
    k = int(below[-1])
    if k >= len(seg) - 1:
        return None
    y0, y1 = seg[k], seg[k + 1]
    frac = (thresh - y0) / (y1 - y0) if y1 != y0 else 0.0
    return float(i0 + k + min(max(frac, 0.0), 1.0))


def _interp_cross(t, i0, i1, thresh, rising):
    """Linear-interpolated crossing index of ``thresh`` between i0 and i1."""
    if i1 <= i0:
        return None
    seg = t[i0:i1 + 1]
    if rising:
        # first index where signal >= thresh
        idx = np.where(seg >= thresh)[0]
        if len(idx) == 0:
            return None
        k = idx[0]
        if k == 0:
            return float(i0)
        y0, y1 = seg[k - 1], seg[k]
        frac = (thresh - y0) / (y1 - y0) if y1 != y0 else 0.0
        return float(i0 + k - 1 + frac)
    else:
        # first index where signal <= thresh
        idx = np.where(seg <= thresh)[0]
        if len(idx) == 0:
            return None
        k = idx[0]
        if k == 0:
            return float(i0)
        y0, y1 = seg[k - 1], seg[k]
        frac = (y0 - thresh) / (y0 - y1) if y1 != y0 else 0.0
        return float(i0 + k - 1 + frac)


def _fit_tau(t, peak_idx, baseline, dt_ms):
    tail = t[peak_idx:]
    if len(tail) < 5:
        return np.nan
    y = tail - baseline
    y = np.clip(y, 1e-6, None)
    x = np.arange(len(y)) * dt_ms
    if _HAVE_SCIPY:
        try:
            a0 = y[0]
            popt, _ = curve_fit(_exp_decay, x, tail - baseline,
                                p0=(a0, max(dt_ms * 5, 20.0), 0.0),
                                maxfev=4000)
            tau = abs(popt[1])
            if 0 < tau < x[-1] * 5:
                return float(tau)
        except Exception:
            pass
    # fallback: log-linear slope over the decaying part
    try:
        logy = np.log(y)
        # use region from peak to where it drops to ~10%
        end = np.searchsorted(-y, -(0.1 * y[0]))
        end = max(5, min(len(y), end))
        coef = np.polyfit(x[:end], logy[:end], 1)
        if coef[0] < 0:
            return float(-1.0 / coef[0])
    except Exception:
        pass
    return np.nan


# --------------------------------------------------------------------------- #
# Ensemble-averaged single beat
# --------------------------------------------------------------------------- #
def local_rhythm(trace: np.ndarray, fps: float, session_cl_ms: float):
    """This trace's own beats and cycle length, when they disagree with the
    session's.

    The session cycle length comes from beat detection on the reference
    channel.  If that detection missed beats (a noisy calcium trace), or the
    region beats faster than the reference (2:1 conduction, a separate
    rhythm), a window sized from it holds several of this trace's
    transients, and the foot, peak and repolarisation are then found on
    different beats.

    The cycle length is read from the autocorrelation of the lightly
    smoothed trace -- robust to the frame-to-frame noise of a calcium ROI,
    which defeats plain peak picking -- and the peaks are then found with a
    minimum spacing of 60 % of it.  Returns ``(peaks, cl_ms)`` when the
    rhythm is regular and clearly faster than ``session_cl_ms``; otherwise
    ``(None, session_cl_ms)``.
    """
    try:
        dt = 1000.0 / fps
        x = np.asarray(trace, dtype=np.float64)
        n = len(x)
        if n < 100 or not np.all(np.isfinite(x)):
            return None, session_cl_ms
        k = max(1, int(round(8.0 / dt)))               # ~8 ms boxcar
        xs = np.convolve(x, np.ones(k) / k, mode="same")
        trim = max(k, int(round(30.0 / dt)))
        core = xs[trim:n - trim]
        core = core - core.mean()
        if core.size < 100 or np.ptp(core) < 1e-12:
            return None, session_cl_ms
        f = np.fft.rfft(core, 2 * core.size)
        ac = np.fft.irfft(f * np.conj(f))[:core.size]
        ac = ac / ac[0]
        lo = int(round(40.0 / dt))
        hi = min(int(round(1500.0 / dt)), core.size // 3)
        if hi - lo < 3:
            return None, session_cl_ms
        seg = ac[lo:hi]
        is_max = (seg[1:-1] > seg[:-2]) & (seg[1:-1] >= seg[2:]) & \
            (seg[1:-1] > 0.2)
        cand = np.where(is_max)[0] + 1
        if cand.size == 0:
            return None, session_cl_ms
        best = seg[cand].max()
        # the first strong peak is the cycle; later ones are its multiples
        lag = int(cand[np.argmax(seg[cand] >= 0.8 * best)]) + lo
        cl_ac = lag * dt
        pk = detect_beats(xs, fps, min_cycle_ms=0.6 * cl_ac,
                          prominence_frac=0.2)
        if len(pk) < 4:
            return None, session_cl_ms
        d = np.diff(pk) * dt
        cl = float(np.median(d))
        # regular: most intervals near the median (a robust test -- a pause
        # or a missed peak at the recording edges must not veto it)
        regular = float(np.mean(np.abs(d - cl) <= 0.15 * cl)) >= 0.7
        if regular and abs(cl - cl_ac) <= 0.2 * cl_ac and \
                (not np.isfinite(session_cl_ms)
                 or cl < 0.8 * float(session_cl_ms)):
            return np.asarray(pk, int), cl
    except Exception:
        pass
    return None, session_cl_ms


def refine_beats(trace: np.ndarray, beats, fps: float,
                 search_ms: float = 50.0) -> np.ndarray:
    """Snap beat markers onto the peak of *this* signal.

    Beats are detected once on a reference channel, but the two channels do
    not peak together: the calcium transient peaks tens of milliseconds after
    the action-potential upstroke.  Re-using the reference times directly
    would place the analysis window off the current beat -- far enough, at
    fast pacing, for the per-pixel maximum to land on the *next* upstroke and
    for the repolarisation crossing to be missed entirely.  Snapping each
    channel to its own local maximum keeps the window on the intended beat.
    """
    t = np.asarray(trace, dtype=float)
    beats = np.asarray(beats, dtype=int)
    if beats.size == 0 or t.size == 0:
        return beats
    half = max(1, int(round(search_ms * fps / 1000.0)))
    out = []
    for b in beats:
        lo, hi = max(0, b - half), min(t.size, b + half + 1)
        out.append(b if hi - lo < 3 else lo + int(np.argmax(t[lo:hi])))
    return np.asarray(out, dtype=int)


def value_at(t, y, tm) -> float:
    """Trace value at time ``tm``, linearly interpolated.

    A landmark dragged by hand travels *along the waveform*, so its marker
    height is read from the trace rather than from the amplitude level that
    placed it automatically.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t.size == 0:
        return float("nan")
    return float(np.interp(float(tm), t, y))


def manual_times(manual, t_lo: float, t_hi: float) -> dict:
    """Clean a ``{mark: time_ms}`` override dict.

    Non-numeric and non-finite entries are dropped and times are clamped into
    the analysed window, so a stray drag or a stale override from a previous
    recording cannot push a landmark off the trace.
    """
    out = {}
    for k, v in (manual or {}).items():
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fv):
            out[str(k)] = float(min(max(fv, t_lo), t_hi))
    return out


def transient_peak_index(y: np.ndarray, align_idx: int | None = None,
                         prominence_frac: float = 0.35) -> int:
    """Index of *this* beat's peak inside an analysis window.

    ``np.argmax`` is not safe here.  The window cut around a beat can reach
    into the next one, and that following upstroke is truncated by the end of
    the window: it has no summit inside the trace, so it is not a local
    maximum, yet its last sample can sit *above* the peak of the transient
    being analysed.  ``argmax`` then returns the final frame and every
    landmark derived from it (t0, TTP, CaD, tau) is measured on the wrong
    beat.

    Interior local maxima are therefore preferred -- a truncated rising edge
    is never one -- and, when the window is beat-aligned (``align_idx``, the
    frame the ensemble was aligned on), the candidate nearest that alignment
    wins.  Falls back to ``argmax`` only when the trace has no interior
    maximum at all.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if n < 5:
        return int(np.argmax(y)) if n else 0
    rng = float(np.percentile(y, 98) - np.percentile(y, 2))
    cand = np.array([], dtype=int)
    if _HAVE_SCIPY and rng > 0:
        cand, _ = find_peaks(y, prominence=prominence_frac * rng)
    if cand.size == 0:                      # no scipy, or nothing prominent
        interior = np.where((y[1:-1] >= y[:-2]) & (y[1:-1] > y[2:]))[0] + 1
        if interior.size and rng > 0:
            thr = float(np.percentile(y, 2)) + 0.5 * rng
            interior = interior[y[interior] >= thr]
        cand = interior
    if cand.size == 0:
        return int(np.argmax(y))
    if align_idx is None:
        return int(cand[np.argmax(y[cand])])
    # nearest to the alignment point, not tallest: the window was cut so that
    # *this* beat's maximum lands on ``align_idx``, so a taller candidate
    # further away belongs to a neighbouring beat, not to this one
    return int(cand[np.argmin(np.abs(cand - align_idx))])


def decay_end_index(y: np.ndarray, peak_idx: int, amp: float,
                    rise_frac: float = 0.15) -> int:
    """Last usable index of the decay, before any following upstroke.

    Exponential fits and repolarisation crossings must not run into the next
    beat.  Walking forward from the peak, the running minimum tracks the
    decay; a point that has climbed ``rise_frac`` of the amplitude back above
    it *and stays up* marks the next upstroke, and the decay is cut at the
    diastolic minimum just before it.  The "stays up" test matters: on a noisy
    single-beat trace an isolated bump clears the threshold for a frame or
    two, and cutting there would throw away most of a perfectly good decay.
    Returns the last index when the trace never turns back up.
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    if peak_idx >= n - 3 or not np.isfinite(amp) or amp <= 0:
        return n - 1
    tail = y[peak_idx:]
    rise = tail - np.minimum.accumulate(tail)
    over = rise > rise_frac * amp
    hold = max(2, (n - peak_idx) // 12)
    for k in np.flatnonzero(over):
        if bool(np.all(over[k:k + hold])) or k + hold > tail.size:
            j = int(np.argmin(tail[:k + 1]))
            return peak_idx + max(j, 1)
    return n - 1


def decay_end_index_vec(P: np.ndarray, peak_idx: np.ndarray, amp: np.ndarray,
                        rise_frac: float = 0.15) -> np.ndarray:
    """Per-column :func:`decay_end_index`, vectorised over pixels.

    ``P`` is (Tw, Npx); ``peak_idx`` and ``amp`` are (Npx,).  Returns the last
    index of each column's own decay, i.e. the diastolic minimum just before
    the next upstroke, or the last frame when the trace never turns back up.

    The per-pixel maps need this as much as the single traces do -- more so,
    because a map has no user watching each pixel -- but calling the scalar
    version once per pixel is far too slow for an interactive map, so the same
    rule (running minimum from the peak; a rise of ``rise_frac`` of the
    amplitude that *stays up* marks the next beat) is expressed column-wise.
    """
    P = np.asarray(P, dtype=np.float64)
    tw, npx = P.shape
    peak_idx = np.asarray(peak_idx, dtype=int)
    amp = np.asarray(amp, dtype=np.float64)
    if tw < 4:
        return np.full(npx, tw - 1, dtype=int)

    idx = np.arange(tw)[:, None]
    after = idx >= peak_idx[None, :]
    # +inf before each column's peak so the running minimum starts clean there
    Q = np.where(after, P, np.inf)
    runmin = np.minimum.accumulate(Q, axis=0)
    rise = np.where(after, P - runmin, -np.inf)
    thr = np.where(np.isfinite(amp) & (amp > 0), rise_frac * amp, np.inf)
    over = rise > thr[None, :]

    # "stays up" for ``hold`` frames; the tail of the window has no room for
    # the test, so a rise there is accepted as it is (matching the scalar
    # version's ``k + hold > tail.size`` branch)
    hold = max(2, tw // 12)
    held = over.copy()
    for s in range(1, hold):
        held[:tw - s] &= over[s:]
    held[max(0, tw - hold + 1):] = over[max(0, tw - hold + 1):]

    has = held.any(axis=0)
    first = np.where(has, held.argmax(axis=0), tw - 1)
    # cut at the diastolic minimum between the peak and that new upstroke
    Qc = np.where(idx <= first[None, :], Q, np.inf)
    end = np.argmin(Qc, axis=0)
    end = np.where(has, np.maximum(end, peak_idx + 1), tw - 1)
    return np.minimum(end, tw - 1).astype(int)


def upstrokes(trace, peaks, fps: float, lookback_ms: float) -> np.ndarray:
    """dF/dt max in the ``lookback_ms`` before each peak (frame indices)."""
    y = np.asarray(trace, dtype=float)
    peaks = np.asarray(peaks, dtype=int)
    dy = np.gradient(y) if y.size > 1 else np.zeros_like(y)
    w = max(2, int(round(lookback_ms * fps / 1000.0)))
    ups = []
    for pk in peaks:
        lo = max(0, pk - w)
        ups.append(lo + int(np.argmax(dy[lo:pk + 1])) if pk > lo else pk)
    return np.asarray(ups, int)


def align_on_upstroke(trace, peaks, fps: float, lookback_ms: float):
    """Move each beat marker so the beats line up on their upstroke.

    Averaging beats aligned on their *peak* only works when the peak is a
    sharp, well-defined point.  An action potential with a notch and a second
    hump, or a broad calcium plateau, has its maximum sometimes on one hump
    and sometimes on the other; peak-aligned beats are then shifted against
    each other by tens of ms, and the average has a smeared, two-step
    upstroke, too little amplitude and the wrong durations.  The upstroke
    (dF/dt max in the ``lookback_ms`` before the peak) is sharp on every beat.
    Each marker becomes ``upstroke + median(peak - upstroke)``, so the average
    stays centred where the peaks are on average.
    """
    peaks = np.asarray(peaks, dtype=int)
    if peaks.size < 2:
        return peaks
    ups = upstrokes(trace, peaks, fps, lookback_ms)
    off = int(round(np.median(peaks - ups)))
    return np.clip(ups + off, 0, len(trace) - 1)


def ensemble_beat(trace: np.ndarray, peaks: np.ndarray,
                  pre_ms: float, post_ms: float, fps: float):
    """Average aligned beats to reduce noise. Returns (window, avg_trace)."""
    pre = int(round(pre_ms * fps / 1000.0))
    post = int(round(post_ms * fps / 1000.0))
    segs = []
    for p in peaks:
        if p - pre >= 0 and p + post < len(trace):
            segs.append(trace[p - pre:p + post])
    if not segs:
        return None, None
    avg = np.mean(segs, axis=0)
    window = (np.arange(len(avg)) - pre) * (1000.0 / fps)
    return window, avg


# --------------------------------------------------------------------------- #
# Maps
# --------------------------------------------------------------------------- #
@dataclass
class MapResult:
    activation: np.ndarray            # (H, W) ms, NaN off-tissue
    apd: dict = field(default_factory=dict)   # level -> (H, W) ms
    amplitude: np.ndarray | None = None
    ttp: np.ndarray | None = None     # time-to-peak
    # max upstroke slope / amplitude, % of amplitude per ms (relative index)
    dvdt: np.ndarray | None = None
    tau: np.ndarray | None = None
    mask: np.ndarray | None = None
    fps: float = 1000.0
    beat_index: int = 0
    cycle_length_ms: float = float("nan")
    # level -> {"n_total", "n_no_crossing", "n_over_cl"}: why pixels are blank
    flags: dict = field(default_factory=dict)


def compute_maps(proc, peak_frame: int,
                 pre_ms: float = 40.0, post_ms: float = 300.0,
                 levels=(50, 80, 90),
                 compute_tau: bool = True,
                 mask: np.ndarray | None = None,
                 baseline: np.ndarray | None = None,
                 post_search_ms: float | None = None,
                 cycle_length_ms: float | None = None,
                 peak_search_ms: float | None = None,
                 min_upstroke_snr: float = MIN_UPSTROKE_SNR,
                 duration_start: str = "maxslope",
                 baseline_offset: float = 0.0) -> MapResult:
    """Per-pixel parameter maps around one beat at ``peak_frame``.

    Fully vectorised across pixels for interactive speed.  A window is cut
    around the beat; activation, amplitude, time-to-peak, APDxx and (optional)
    decay tau are computed for every tissue pixel simultaneously.

    ``mask`` restricts the computation to a region of interest; it defaults to
    the whole tissue mask.

    ``baseline`` supplies the per-pixel resting level (ordered like the masked
    pixels).  Passing the level measured over the whole recording makes the
    amplitude -- and therefore APDxx -- independent of where the analysis
    window is placed; estimating it from inside a tightly cropped window would
    otherwise inflate it and shorten every duration.

    ``post_search_ms`` extends the region searched for the repolarisation
    crossing beyond ``post_ms``.  The peak and activation are still located
    within ``post_ms`` (the beat the user picked), but repolarisation is
    followed past the end of a narrow selection -- so that a hand-drawn box
    that stops before the trace has fallen to 80 % still yields an APD instead
    of a blank.  This matches OMAP2014, where the selection chooses the beat
    and the duration is measured over the whole transient.  Defaults to
    ``post_ms``.

    That search is nevertheless stopped at each pixel's *own* next upstroke
    (:func:`decay_end_index_vec`): extending it was only ever meant to reach
    the rest of this beat's repolarisation, never the next beat's.  Passing
    ``cycle_length_ms`` adds the second guard described at :data:`DUR_CL_FRAC`
    and records, in ``MapResult.flags``, how many pixels were rejected by each.

    ``duration_start`` picks where APD/CaTD and time-to-peak start (see
    :data:`DURATION_STARTS`); activation times are always dF/dt max.

    The baseline of every pixel is its diastolic level before this beat's
    upstroke (:func:`diastolic_level`); ``baseline_offset`` shifts it by that
    fraction of the pixel's amplitude (a baseline moved by hand on a
    kinetics tab, expressed relative to the automatic one).
    """
    if duration_start not in DURATION_STARTS:
        raise ValueError(f"duration_start must be one of {DURATION_STARTS}")
    dff = proc.dff
    fps = proc.fps
    mask = proc.mask if mask is None else (mask & proc.mask)
    n = dff.shape[0]
    dt_ms = 1000.0 / fps
    pre = int(round(pre_ms * fps / 1000.0))
    post = int(round(post_ms * fps / 1000.0))
    if post_search_ms is None or post_search_ms < post_ms:
        post_search_ms = post_ms
    post_search = int(round(post_search_ms * fps / 1000.0))
    lo = max(0, peak_frame - pre)
    hi = min(n, peak_frame + post)                 # box: peak / activation
    hi_search = min(n, peak_frame + post_search)   # extended: repolarisation
    win = dff[lo:hi_search].astype(np.float32)     # (Tw, H, W)
    tw, h, w = win.shape
    box_tw = hi - lo
    # Half-width of the per-pixel peak search around the beat frame.  This has
    # to cover the whole wavefront: a pixel whose own peak falls outside it
    # cannot be found, and ``argmax`` then returns the tallest sample of
    # whatever *is* inside -- on a pixel that has not yet activated, that is
    # the decaying tail of the previous beat, and the activation time derived
    # from it is noise.  A fixed 40 ms was too narrow whenever the wavefront
    # took longer than that to cross the tissue, which is common in an atrial
    # preparation; it is now sized from the cycle length, so it scales with
    # the recording instead of being a constant that happens to fit some.
    # Widening it is *not* the fix for a scattered activation map: a wider
    # search lets the previous beat's upstroke into the window, and on a late
    # pixel that upstroke is the taller one, so the scatter gets worse rather
    # than better (measured on MC050808-004: 40 ms -> 72 discontinuous pixels,
    # 63 ms -> 72, and widening ``pre_ms`` with it -> 134).  It stays a fixed
    # 40 ms; pixels that genuinely have no upstroke here are rejected below.
    if peak_search_ms is None:
        peak_search_ms = 40.0
    peak_pad = int(round(min(post_ms, peak_search_ms) * fps / 1000.0))

    nan = np.float32(np.nan)
    activation = np.full((h, w), nan)
    apd_maps = {lvl: np.full((h, w), nan) for lvl in levels}
    amp_map = np.full((h, w), nan)
    ttp_map = np.full((h, w), nan)
    dvdt_map = np.full((h, w), nan)
    tau_map = np.full((h, w), nan) if compute_tau else None

    ys, xs = np.where(mask)
    if len(ys) == 0:
        return MapResult(activation=activation, apd=apd_maps,
                         amplitude=amp_map, ttp=ttp_map, tau=tau_map,
                         dvdt=dvdt_map,
                         mask=mask, fps=fps, beat_index=peak_frame)

    P = win[:, ys, xs].astype(np.float64)     # (Tw, Npx)
    npx = P.shape[1]

    # ``baseline`` is only a fallback now: every pixel's baseline is its own
    # diastolic level before this beat's upstroke (diastolic_level), computed
    # below once the upstroke is located
    if baseline is not None and np.size(baseline) == npx:
        baseline = np.asarray(baseline, dtype=np.float64)
    else:
        baseline = np.percentile(P, 10, axis=0)   # (Npx,)
    # Locate each pixel's peak only in a short window around the beat frame
    # we were given (which is already this beat's peak).  Searching the whole
    # box would, at fast pacing, let the *next* beat's upstroke win the argmax
    # whenever it is slightly taller -- which blanked scattered pixels.
    beat_i = peak_frame - lo                   # beat position within the window
    ps = max(0, beat_i - peak_pad)
    pe = min(box_tw, beat_i + peak_pad + 1)
    if pe - ps < 1:
        ps, pe = 0, box_tw
    peak_idx = ps + np.argmax(P[ps:pe], axis=0)   # (Npx,)
    peak_val = P[peak_idx, np.arange(npx)]
    amp = peak_val - baseline
    good = amp > 1e-6

    # upstroke (max derivative before peak) and activation time
    dP = np.gradient(P, axis=0) * fps         # (Tw, Npx)
    idx_grid = np.arange(tw)[:, None]
    before_peak = idx_grid <= peak_idx[None, :]
    dP_masked = np.where(before_peak, dP, -np.inf)
    up_idx = np.argmax(dP_masked, axis=0)
    activation_flat = up_idx * dt_ms

    # ---- baseline: each pixel's diastolic level before this upstroke ----
    # (analysis.diastolic_level -- the definition every page uses), moved by
    # ``baseline_offset`` x amplitude when a baseline was set by hand on the
    # Calcium / APD tab
    E_, _, upx_ = _ext_window(dff, ys, xs, lo, up_idx, fps, cycle_length_ms)
    loc, _ = _diastolic_level_vec(E_, upx_, fps)
    loc = np.where(np.isfinite(loc), loc, baseline)
    baseline = loc + float(baseline_offset) * (peak_val - loc)
    amp = peak_val - baseline
    good = amp > 1e-6
    start_idx = up_idx.astype(np.float64)
    foot_stats = {}
    if duration_start != "maxslope":
        start_idx, foot_stats = _foot_start(
            dff, ys, xs, lo, up_idx, baseline, peak_val - baseline, fps,
            cycle_length_ms, duration_start)
    ttp_flat = (peak_idx - start_idx) * dt_ms

    # ---- was an upstroke actually seen here? ----------------------------- #
    # ``argmax`` always returns something.  On a pixel that has not activated
    # inside this window -- its trace is the decaying tail of the previous
    # beat, or flat -- it returns whichever frame noise made steepest, and an
    # activation time is reported that means nothing.  Left in, these pixels
    # are not merely wrong themselves: ``activation -= nanmin(activation)``
    # below anchors the *whole map* to the earliest value, so a single bogus
    # zero shifts every other pixel and inflates the reported spread.  On the
    # test recording 15 % of pixels had their "upstroke" on the very first
    # frame of the window and 98 % of the pixels reported at ~0 ms had no
    # upstroke at all -- the early (blue) region of the map was an artefact,
    # and the true wavefront was less than half as wide as it appeared.
    #
    # Three rejections, the first two with nothing to tune:
    up_slope = dP[up_idx, np.arange(npx)]
    #   1. the steepest point is the first frame -- like the k == 0 case in
    #      _first_true_interp, the crossing happened before the window opened
    at_edge = up_idx == 0
    #   2. the peak is not preceded by any rise at all
    no_rise = (up_idx >= peak_idx) | (up_slope <= 0)
    #   3. the slope does not stand out from this pixel's own noise
    noise = np.std(np.diff(P, axis=0), axis=0) / np.sqrt(2.0)
    slope_snr = up_slope / np.maximum(noise * fps, 1e-12)
    too_flat = slope_snr < min_upstroke_snr
    has_upstroke = ~(at_edge | no_rise | too_flat)
    good = good & has_upstroke

    # End of each pixel's own decay: the repolarisation crossing may be looked
    # for past the drawn box, but not past the next transient.
    end_idx = decay_end_index_vec(P, peak_idx, amp)

    # APDxx by threshold crossing, vectorised
    flags = {}
    for lvl in levels:
        frac = lvl / 100.0
        thresh = peak_val - frac * amp        # (Npx,)
        st = {}
        apd_flat = _apd_vectorised(P, start_idx, peak_idx, thresh, dt_ms,
                                   end_idx=end_idx, cl_ms=cycle_length_ms,
                                   stats=st)
        flags[lvl] = st
        m = apd_maps[lvl]
        m[ys, xs] = np.where(good, apd_flat, nan)

    if compute_tau:
        tau_flat = _tau_vectorised(P, peak_idx, baseline, dt_ms)
        tau_map[ys, xs] = np.where(good, tau_flat, nan)

    activation[ys, xs] = np.where(good, activation_flat, nan)
    amp_map[ys, xs] = np.where(good, amp, nan)
    ttp_map[ys, xs] = np.where(good, ttp_flat, nan)
    # dF/dt max (signal per s -> per ms) as % of the pixel's amplitude
    with np.errstate(divide="ignore", invalid="ignore"):
        dvdt_flat = np.where(amp > 0, 100.0 * (up_slope / 1000.0) / amp, nan)
    dvdt_map[ys, xs] = np.where(good, dvdt_flat, nan)

    # zero is the earliest pixel that actually has an upstroke, so the rejected
    # ones cannot drag the origin of the map with them
    if np.isfinite(activation).any():
        activation -= np.nanmin(activation)

    flags["activation"] = {
        "n_total": int(npx),
        "n_at_window_edge": int(at_edge.sum()),
        "n_no_rise": int((no_rise & ~at_edge).sum()),
        "n_too_flat": int((too_flat & ~at_edge & ~no_rise).sum()),
        "n_kept": int(good.sum()),
    }
    flags["duration_start"] = duration_start
    if foot_stats:
        flags["foot"] = foot_stats
    return MapResult(activation=activation, apd=apd_maps,
                     amplitude=amp_map, ttp=ttp_map, tau=tau_map,
                     dvdt=dvdt_map,
                     mask=mask, fps=fps, beat_index=peak_frame,
                     cycle_length_ms=(float(cycle_length_ms)
                                      if cycle_length_ms is not None
                                      else float("nan")),
                     flags=flags)


def _ext_window(dff, ys, xs, lo, up_idx, fps, cycle_length_ms):
    """Pixel traces from up to min(40 ms, 0.35 CL) before the analysis window
    to just past each pixel's dF/dt max, for looking at the diastole that
    precedes the upstroke (it can lie before the window opens)."""
    n = dff.shape[0]
    look_ms = 40.0
    if cycle_length_ms is not None and np.isfinite(cycle_length_ms):
        look_ms = min(look_ms, 0.35 * float(cycle_length_ms))
    look = int(round(look_ms * fps / 1000.0))
    lo2 = max(0, lo - look)
    off = lo - lo2                              # window index 0 == ext. off
    hi2 = min(n, lo + int(np.max(up_idx)) + 2)
    E = dff[lo2:hi2][:, ys, xs].astype(np.float64)   # (Te, Npx)
    te = E.shape[0]
    upx = np.clip(up_idx + off, 0, te - 1)      # dF/dt max in extended index
    return E, off, upx


def _diastolic_level_vec(E, upx, fps):
    """Vectorised :func:`diastolic_level`: median of the 5 frames around the
    minimum in the FOOT_LOOKBACK_MS before dF/dt max.  Returns
    ``(level, i_min)`` per pixel (indices into ``E``)."""
    te, npx = E.shape
    cols = np.arange(npx)
    k = np.arange(te)[:, None]
    wlb = max(3, int(round(FOOT_LOOKBACK_MS * fps / 1000.0)))
    lo_j = np.maximum(upx - wlb, 0)
    inwin = (k >= lo_j[None, :]) & (k <= upx[None, :])
    m_loc = np.argmin(np.where(inwin, E, np.inf), axis=0)
    nb = np.clip(m_loc[None, :] + np.arange(-2, 3)[:, None], 0, te - 1)
    loc = np.median(E[nb, cols[None, :]], axis=0)
    return loc, m_loc


def _foot_start(dff, ys, xs, lo, up_idx, baseline, amp, fps,
                cycle_length_ms, mode):
    """Per-pixel start of the upstroke, as a (fractional) index into the
    analysis window that begins at frame ``lo``.

    "t0": the last upward crossing of baseline + FOOT_FRAC * amplitude before
    dF/dt max, linearly interpolated.  The foot of a slow calcium upstroke can
    lie before the analysis window opens, so the search looks back up to
    min(40 ms, 0.35 * cycle length) further; being the *last* crossing before
    the upstroke, it cannot land on an earlier beat.  A pixel whose trace
    never falls to the foot level (its diastolic level sits above it -- fast
    pacing, drift) is started at its diastolic minimum before the upstroke
    instead, and counted; one whose minimum is the first frame looked at has
    an unobserved foot and gets NaN rather than a clipped value.

    "d2max": d2F/dt2 max between (t0 - 3 frames) and dF/dt max.
    """
    E, off, upx = _ext_window(dff, ys, xs, lo, up_idx, fps, cycle_length_ms)
    te, npx = E.shape
    cols = np.arange(npx)
    k = np.arange(te)[:, None]
    # search from this beat's diastolic minimum (diastolic_level) up to dF/dt
    # max; the level is baseline + FOOT_FRAC of the amplitude, with the
    # baseline the caller uses for every other landmark
    _, m_loc = _diastolic_level_vec(E, upx, fps)
    level = baseline + FOOT_FRAC * amp
    below = ((E <= level[None, :]) & (k <= upx[None, :])
             & (k >= m_loc[None, :]))
    has = below.any(axis=0)
    # last True: argmax on the reversed array
    last = te - 1 - np.argmax(below[::-1], axis=0)
    out = np.full(npx, np.nan)
    # interpolate the rise through ``level`` between last and last + 1
    nxt = np.clip(last + 1, 0, te - 1)
    y0, y1 = E[last, cols], E[nxt, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(np.abs(y1 - y0) > 1e-12, (level - y0) / (y1 - y0), 0.)
    frac = np.clip(frac, 0.0, 1.0)
    t0 = last + frac
    ok = has & (last < upx)
    out[ok] = t0[ok]
    # never below the foot level (should not happen: the local minimum is at
    # or below it): start at the local minimum
    mn = m_loc
    fb = ~ok
    out[fb] = mn[fb].astype(np.float64)
    # a minimum on the first frame looked at: the foot may lie before it
    unobserved = (mn == 0)
    out[unobserved] = np.nan
    stats = {"n_total": int(npx), "n_min_fallback": int((fb & ~unobserved)
                                                        .sum()),
             "n_unobserved": int(unobserved.sum())}
    if mode == "d2max":
        d2 = np.gradient(np.gradient(E, axis=0), axis=0)
        a = np.where(np.isfinite(out), np.floor(out) - 3, upx - 20)
        a = np.clip(a, 0, te - 1).astype(int)
        win = (k >= a[None, :]) & (k <= upx[None, :])
        d2m = np.where(win, d2, -np.inf)
        dd = np.argmax(d2m, axis=0).astype(np.float64)
        dd[~np.isfinite(out)] = np.nan
        out = dd
    return out - off, stats


def _apd_vectorised(P, up_idx, peak_idx, thresh, dt_ms,
                    end_idx=None, cl_ms=None, stats=None):
    """Duration (ms) between rising and falling crossings of ``thresh``.

    P: (Tw, Npx).  Returns (Npx,) with NaN where a crossing is missing.

    ``end_idx`` (Npx,) is the last index of each pixel's own decay -- past it
    the next transient has begun and any crossing found belongs to that beat,
    not this one.  ``cl_ms`` adds an independent sanity check on the result:
    anything longer than :data:`DUR_CL_FRAC` of a cycle is discarded even if a
    crossing was found inside the decay, because a transient cannot occupy
    essentially the whole cycle and leave no diastolic interval.

    ``stats`` is an optional dict that receives the rejection counts, so the
    caller can tell the user *why* points are blank instead of leaving them to
    guess.
    """
    tw, npx = P.shape
    idx = np.arange(tw)[:, None]

    # Downstroke crossing: first frame after the peak where the signal has
    # fallen back to the threshold.
    le = P <= thresh[None, :]
    le_after_peak = le & (idx > peak_idx[None, :])
    if end_idx is not None:
        end_idx = np.asarray(end_idx, dtype=int)
        le_after_peak &= idx <= end_idx[None, :]
    down_cross = _first_true_interp(P, le_after_peak, thresh, rising=False)

    # The duration runs from ``up_idx`` -- the start landmark chosen by the
    # caller (dF/dt max for Vm, the foot t0 for Ca; see DURATION_STARTS) --
    # to that recovery crossing.  Neither start depends on the threshold
    # level, so APD50/80/90 share one start point.  (OMAP2014 instead runs
    # from a rising "AP Foot %" crossing to the falling crossing, on a trace
    # normalised to the min/max of the drawn window -- which is why its
    # durations change with the selection; see README.)
    dur = (down_cross - np.asarray(up_idx, dtype=np.float64)) * dt_ms
    no_cross = ~np.isfinite(down_cross)
    dur[no_cross] = np.nan
    dur[dur <= 0] = np.nan

    # reject anything that has run into the next beat
    over_cl = np.zeros(npx, bool)
    if cl_ms is not None and np.isfinite(cl_ms) and cl_ms > 0:
        over_cl = np.isfinite(dur) & (dur > DUR_CL_FRAC * cl_ms)
        dur[over_cl] = np.nan

    if stats is not None:
        stats["n_total"] = stats.get("n_total", 0) + int(npx)
        stats["n_no_crossing"] = stats.get("n_no_crossing", 0) \
            + int(no_cross.sum())
        stats["n_over_cl"] = stats.get("n_over_cl", 0) + int(over_cl.sum())
    return dur


def _first_true_interp(P, cond, thresh, rising):
    """For each column, sub-frame index of the first True in ``cond`` with
    linear interpolation of the ``thresh`` crossing.  NaN if none."""
    tw, npx = P.shape
    has = cond.any(axis=0)
    first = np.where(has, cond.argmax(axis=0), 0)      # (Npx,)
    cols = np.arange(npx)
    k = first
    out = np.full(npx, np.nan)
    valid = has & (k >= 1)
    # interpolate between k-1 and k
    y1 = P[k, cols]
    y0 = P[np.clip(k - 1, 0, tw - 1), cols]
    dy = y1 - y0
    with np.errstate(divide="ignore", invalid="ignore"):
        if rising:
            frac = (thresh - y0) / dy
        else:
            frac = (y0 - thresh) / (-dy)
    frac = np.clip(np.where(np.abs(dy) > 1e-12, frac, 0.0), 0.0, 1.0)
    out[valid] = (k[valid] - 1) + frac[valid]
    # k == 0 means the signal was already past the threshold on the first
    # frame, so the crossing happened outside the window and was never
    # observed.  Reporting the window edge would silently under-estimate the
    # duration (a bracket that clips the upstroke would look like a short
    # APD), so this is left undefined instead.
    out[has & (k == 0)] = np.nan
    return out


def _tau_vectorised(P, peak_idx, baseline, dt_ms):
    """Fast decay-tau estimate per column via log-linear fit from peak to
    10 % of amplitude.  Returns (Npx,) in ms."""
    tw, npx = P.shape
    y = P - baseline[None, :]
    peak_val = np.max(y, axis=0)
    idx = np.arange(tw)[:, None]
    after_peak = idx >= peak_idx[None, :]
    target = 0.10 * peak_val                      # (Npx,)
    # region: after peak and above target and positive
    region = after_peak & (y > target[None, :]) & (y > 0)
    logy = np.log(np.clip(y, 1e-6, None))
    t_axis = idx * dt_ms
    # weighted least squares slope per column using only region points
    wsum = region.sum(axis=0).astype(np.float64)
    out = np.full(npx, np.nan)
    ok = wsum >= 4
    if not ok.any():
        return out
    W = region.astype(np.float64)
    sx = (W * t_axis).sum(0)
    sy = (W * logy).sum(0)
    sxx = (W * t_axis * t_axis).sum(0)
    sxy = (W * t_axis * logy).sum(0)
    denom = wsum * sxx - sx * sx
    slope = np.full(npx, np.nan)
    good = ok & (np.abs(denom) > 1e-9)
    slope[good] = (wsum[good] * sxy[good] - sx[good] * sy[good]) / denom[good]
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(slope < 0, -1.0 / slope, np.nan)
    tau[~np.isfinite(tau)] = np.nan
    tau[(tau <= 0) | (tau > tw * dt_ms * 5)] = np.nan
    return tau


# --------------------------------------------------------------------------- #
# Conduction velocity
# --------------------------------------------------------------------------- #
@dataclass
class TwoPointCV:
    """Conduction velocity between two hand-picked points on an activation map.

    The simplest possible measurement -- distance over time difference -- and
    the one that is easiest to get wrong, because it is only the true speed
    when the line joining the two points runs *along* the direction of
    propagation.  Measured across the wavefront instead, the same tissue looks
    arbitrarily fast; at 45 degrees it reads about 1.4x too fast.  So the angle
    between the picked line and the local direction of propagation is measured
    too, and reported alongside the speed rather than left to the eye.
    """

    p1: tuple = ()                  # (y, x) in pixels
    p2: tuple = ()
    t1_ms: float = np.nan
    t2_ms: float = np.nan
    dt_ms: float = np.nan           # always >= 0: p1 is the earlier point
    distance_px: float = np.nan
    distance_mm: float = np.nan
    speed_cm_s: float = np.nan
    pixel_size_mm: float = np.nan
    # angle between the picked line and the local propagation direction, in
    # degrees; 0 is perfectly aligned
    misalignment_deg: float = np.nan
    # the same speed corrected onto the propagation direction, for comparison
    speed_along_wavefront_cm_s: float = np.nan
    # speed if the time difference were one frame shorter / longer: activation
    # times are whole frames, so this is the quantisation error, and over a
    # few frames it dominates everything else
    speed_lo_cm_s: float = np.nan
    speed_hi_cm_s: float = np.nan
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(np.isfinite(self.speed_cm_s))


def _local_propagation_angle(activation, y, x, radius=4):
    """Direction of steepest increase in activation time, in radians.

    Fitting a plane to the activation times around the point gives the local
    wavefront normal, which is the direction propagation is travelling.  A
    plane fit rather than a two-pixel difference because the activation map is
    quantised to whole frames: over a few pixels the difference is often zero
    or one, and an angle from that is meaningless.
    """
    act = np.asarray(activation, float)
    h, w = act.shape
    y0, y1 = max(0, int(y) - radius), min(h, int(y) + radius + 1)
    x0, x1 = max(0, int(x) - radius), min(w, int(x) + radius + 1)
    sub = act[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    ok = np.isfinite(sub)
    if ok.sum() < 6:
        return np.nan
    A = np.column_stack([xx[ok].ravel(), yy[ok].ravel(),
                         np.ones(int(ok.sum()))])
    b = sub[ok].ravel()
    try:
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return np.nan
    gx, gy = float(coef[0]), float(coef[1])     # ms per pixel
    if not np.isfinite(gx) or not np.isfinite(gy) or (gx == 0 and gy == 0):
        return np.nan
    return float(np.arctan2(gy, gx))


def two_point_cv(activation: np.ndarray, p1, p2, pixel_size_mm: float,
                 sample_radius: int = 0,
                 frame_interval_ms: float = 1.0) -> TwoPointCV:
    """Speed between two points, from their activation times and separation.

    ``p1``/``p2`` are ``(y, x)`` pixel coordinates.  ``sample_radius`` > 0
    reads each end as the median of the valid pixels within that radius
    instead of the single pixel, which is worth doing on a noisy map; 0 uses
    the pixel itself.

    The result is undefined -- not merely imprecise -- when either point has
    no activation time (a pixel where no upstroke was seen), or when the two
    times are equal, since a zero time difference gives an infinite speed.
    """
    act = np.asarray(activation, float)
    r = TwoPointCV(p1=tuple(p1), p2=tuple(p2),
                   pixel_size_mm=float(pixel_size_mm))

    def sample(pt):
        y, x = int(round(pt[0])), int(round(pt[1]))
        if not (0 <= y < act.shape[0] and 0 <= x < act.shape[1]):
            return np.nan
        if sample_radius <= 0:
            return float(act[y, x])
        y0, y1 = max(0, y - sample_radius), min(act.shape[0], y + sample_radius + 1)
        x0, x1 = max(0, x - sample_radius), min(act.shape[1], x + sample_radius + 1)
        sub = act[y0:y1, x0:x1]
        vals = sub[np.isfinite(sub)]
        return float(np.median(vals)) if vals.size else np.nan

    t1, t2 = sample(p1), sample(p2)
    r.t1_ms, r.t2_ms = t1, t2
    dy = float(p2[0]) - float(p1[0])
    dx = float(p2[1]) - float(p1[1])
    r.distance_px = float(np.hypot(dy, dx))
    r.distance_mm = r.distance_px * float(pixel_size_mm)

    if not np.isfinite(t1) or not np.isfinite(t2):
        r.warnings.append(
            "one of the points has no activation time -- no upstroke was "
            "detected there on this beat, so pick a point on measured tissue")
        return r
    r.dt_ms = abs(t2 - t1)
    if r.distance_px < 1e-9:
        r.warnings.append("the two points are the same pixel")
        return r
    if r.dt_ms <= 0:
        r.warnings.append(
            "both points activate in the same frame, so the speed is not "
            "measurable here -- pick points further apart, or along a "
            "direction where the activation time actually changes")
        return r

    r.speed_cm_s = (r.distance_mm / r.dt_ms) * 100.0   # mm/ms -> cm/s

    # Quantisation error.  Activation times are whole frames, so the time
    # difference carries about +/- one frame; over a handful of frames that
    # single frame is worth tens of percent of the answer, and quoting a
    # speed to three figures from a 3 ms difference implies a precision that
    # is not there.  The bracket is reported rather than a +/- because it is
    # markedly asymmetric: the short-dt end runs away much faster.
    fi = float(frame_interval_ms)
    r.speed_hi_cm_s = ((r.distance_mm / max(r.dt_ms - fi, fi / 10.0)) * 100.0)
    r.speed_lo_cm_s = (r.distance_mm / (r.dt_ms + fi)) * 100.0
    if r.dt_ms < 5 * fi:
        r.warnings.append(
            f"the time difference is only {r.dt_ms:.0f} ms ({r.dt_ms / fi:.0f} "
            f"frames), so ±1 frame puts this anywhere between "
            f"{r.speed_lo_cm_s:.0f} and {r.speed_hi_cm_s:.0f} cm/s -- pick "
            "points further apart")

    # how well does the picked line line up with the way the wave is going?
    early = p1 if t1 <= t2 else p2
    ang = _local_propagation_angle(act, early[0], early[1])
    if np.isfinite(ang):
        line = np.arctan2(dy if t1 <= t2 else -dy, dx if t1 <= t2 else -dx)
        d = abs((line - ang + np.pi) % (2 * np.pi) - np.pi)
        r.misalignment_deg = float(np.degrees(d))
        if r.misalignment_deg > 90:
            # The wave appears to be travelling *against* the order of the two
            # points.  Nothing sensible can be projected onto that, so no
            # corrected figure is offered: the disagreement itself is the
            # finding, and usually means the points straddle a line of block
            # or the local fit sits on a boundary between two wavefronts.
            r.warnings.append(
                f"the local direction of propagation is {r.misalignment_deg:.0f}°"
                " from the line, i.e. it disagrees with which of your two "
                "points activated first -- the points probably straddle a "
                "conduction boundary, or one of them sits on unreliable "
                "tissue; this is not a usable velocity")
        else:
            # the component of the picked line that lies along propagation
            c = np.cos(d)
            if abs(c) > 1e-6:
                r.speed_along_wavefront_cm_s = r.speed_cm_s * abs(c)
            if r.misalignment_deg > 30:
                r.warnings.append(
                    f"the line is {r.misalignment_deg:.0f}° off the local "
                    "direction of propagation, so this over-reads the true "
                    "speed (along-propagation estimate: "
                    f"{r.speed_along_wavefront_cm_s:.1f} cm/s)")
    else:
        r.warnings.append(
            "the local direction of propagation could not be estimated, so "
            "the alignment of the line could not be checked")
    return r


def conduction_velocity(activation: np.ndarray, mask: np.ndarray,
                        pixel_size_mm: float) -> dict:
    """Estimate conduction velocity from the activation-time gradient.

    Returns mean/median/std speed (mm/s equivalent, using ms time units ->
    mm/ms then *1000 for mm/s) and the local speed map.
    """
    act = activation.copy()
    act[~mask] = np.nan
    gy, gx = np.gradient(act)              # ms per pixel
    grad_mag = np.sqrt(gy ** 2 + gx ** 2)  # ms per pixel
    # speed = pixel_size / time-gradient  (mm per ms)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = pixel_size_mm / grad_mag   # mm/ms
    speed[~np.isfinite(speed)] = np.nan
    speed[~mask] = np.nan
    # discard implausible extremes
    valid = speed[np.isfinite(speed)]
    if valid.size:
        hi = np.percentile(valid, 95)
        speed[speed > hi] = np.nan
    valid = speed[np.isfinite(speed)]
    stats = {
        "mean_cm_s": float(np.nanmean(speed) * 100.0) if valid.size else np.nan,
        "median_cm_s": float(np.nanmedian(speed) * 100.0) if valid.size else np.nan,
        "std_cm_s": float(np.nanstd(speed) * 100.0) if valid.size else np.nan,
        "speed_map_mm_ms": speed,
    }
    return stats


# --------------------------------------------------------------------------- #
# Summary statistics
# --------------------------------------------------------------------------- #
@dataclass
class RoiResult:
    """Regional APD / CaTD statistics inside one ROI over a time range."""

    role: str
    n_pixels: int = 0
    n_beats: int = 0
    t_start_ms: float = np.nan
    t_end_ms: float = np.nan
    per_beat: list = field(default_factory=list)   # one dict per beat
    summary: dict = field(default_factory=dict)    # param -> mean/std/n
    ensemble: TraceParams | None = None            # (unused; see waveform)
    # ROI waveform kinetics, filled by pipeline.roi_analysis with the same
    # function the Calcium / APD tab uses (CaParams / APParams)
    waveform: object = None
    waveform_info: dict = field(default_factory=dict)
    baseline_offset: float = 0.0
    cycle_length_ms: float = np.nan
    # per-pixel values inside the ROI: column name -> 1-D array, one entry
    # per pixel (averaged over the beats in range).  Includes "y" and "x".
    pixels: dict = field(default_factory=dict)
    # every individual measurement: column -> 2-D array (n_beats, n_pixels),
    # i.e. one value per pixel per beat, before any averaging
    raw: dict = field(default_factory=dict)
    beat_times_ms: np.ndarray = field(
        default_factory=lambda: np.array([], float))
    # beat times before per-channel refinement -- identical for every channel,
    # so they can be used to line the channels up row for row
    ref_beat_times_ms: np.ndarray = field(
        default_factory=lambda: np.array([], float))
    shape: tuple = ()               # (H, W) of the analysed frame
    levels: tuple = ()
    # "V4": V4 durations (whole-recording baseline, plausibility checks);
    # "OMAP2014": OMAP2014's rules, no checks (see roi_statistics)
    duration_rule: str = "V4"
    # why measurements are missing: column name -> {"n_total",
    # "n_no_crossing", "n_over_cl"}, summed over every beat and pixel
    flags: dict = field(default_factory=dict)


def roi_statistics(proc, roi_mask: np.ndarray, beats,
                   t_start_ms: float | None = None,
                   t_end_ms: float | None = None,
                   levels=(50, 80, 90),
                   pre_ms: float = 40.0,
                   post_ms: float | None = None,
                   role: str = "",
                   progress=None,
                   omap2014_compat: bool = True,
                   baseline_offset: float = 0.0,
                   omap2014_rules: bool = False) -> RoiResult:
    """APD / CaTD statistics for the pixels in ``roi_mask``.

    Only beats whose peak falls inside ``[t_start_ms, t_end_ms]`` are used.
    Every such beat is analysed per pixel inside the ROI; the ROI mean for
    each beat is recorded, and the summary reports mean +/- SD across beats.
    The ROI-averaged trace is also ensemble-averaged and analysed, which
    gives a low-noise representative waveform for the region.

    ``omap2014_rules=True`` reproduces OMAP2014's point set and durations
    instead, with none of V4's plausibility checks:

    * every pixel of the ROI as drawn is a point, for every channel alike --
      no intersection with each camera's own tissue (SNR) mask, so Vm and Ca
      have exactly the same pixels;
    * the beats are the detected beat markers themselves, the same for every
      channel (no per-channel re-picking at the edges of a range);
    * APD / CaTD come from omap2014.durations: window min/max normalisation,
      start at AP Foot %, integer frames, and **no rejection** of durations
      near a full cycle.  A point is blank only where the rule itself finds
      no crossing (e.g. a flat, non-tissue pixel).
    Tau, amplitude, activation and time-to-peak are still V4's and stay
    blank outside the tissue mask.
    """
    dt = proc.frame_interval_ms
    fps = proc.fps
    roi_mask = np.asarray(roi_mask, bool)
    tissue = roi_mask & proc.mask
    if omap2014_rules:
        mask = roi_mask.copy()                # every ROI pixel is a point
        omap2014_compat = True
        if not tissue.any():
            tissue = mask
    else:
        mask = tissue
    res = RoiResult(role=role, n_pixels=int(mask.sum()))
    res.duration_rule = "OMAP2014" if omap2014_rules else "V4"
    res.shape = tuple(mask.shape)
    beats = np.asarray(beats, dtype=int)
    if res.n_pixels == 0 or beats.size == 0:
        return res

    # which beats a range holds is decided on this channel's own peaks, the
    # way the Calcium / APD tab decides it (pipeline.roi_ensemble_transient):
    # the reference-channel markers sit tens of ms off the other channel's
    # peaks, so a range drawn around this channel's beats could otherwise
    # gain or lose a beat at its edges
    if beats.size > 1 and not omap2014_rules:
        _cl0 = float(np.median(np.diff(beats)) * dt)
        beats = refine_beats(proc.dff[:, mask].mean(axis=1), beats, fps,
                             search_ms=_cl0 * 0.4)
    times = beats * dt
    keep = np.ones(beats.shape, bool)
    if t_start_ms is not None:
        keep &= times >= t_start_ms
    if t_end_ms is not None:
        keep &= times <= t_end_ms
    sel = beats[keep]
    n_frames = proc.dff.shape[0]
    res.t_start_ms = float(t_start_ms) if t_start_ms is not None else 0.0
    res.t_end_ms = (float(t_end_ms) if t_end_ms is not None
                    else float(n_frames * dt))
    roi_trace = proc.dff[:, tissue].mean(axis=1)

    # ---- single-window mode --------------------------------------------
    # If the user brackets one transient by hand, that selection *is* the
    # beat to measure -- exactly how OMAP2014 behaves.  Requiring a
    # previously detected beat marker to fall inside the range would reject
    # a perfectly good single-AP selection (and, when detection had drifted,
    # report "0 beats" for a window that clearly contains one).
    # cycle length from all detected beats, used to size the analysis window
    # even when only one (or none) falls inside the selection
    all_beats = np.asarray(beats, dtype=int)
    global_cl = (float(np.median(np.diff(all_beats)) * dt)
                 if all_beats.size > 1 else np.nan)
    # a single hand-bracketed beat is measured over one cycle of *this ROI's*
    # rhythm, which can be faster than the reference channel's detection
    _, global_cl = local_rhythm(roi_trace, fps, global_cl)

    single_window = False
    drawn_window = None
    if t_start_ms is not None and t_end_ms is not None and sel.size < 2:
        lo = max(0, int(round(t_start_ms / dt)))
        hi = min(n_frames - 1, int(round(t_end_ms / dt)))
        if hi - lo >= 5:
            drawn_window = (lo, hi)
            # The selection marks *which* transient to measure, exactly like
            # bracketing a beat in OMAP2014.  Find its peak, then snap to the
            # true local maximum in case the box clipped it.
            span = hi - lo
            search_end = lo + max(3, int(round(span * 0.85)))
            peak = lo + int(np.argmax(roi_trace[lo:search_end + 1]))
            snap = int(round(0.25 * global_cl)) if np.isfinite(global_cl) \
                else max(5, span)
            a, b = max(0, peak - snap), min(len(roi_trace), peak + snap + 1)
            peak = a + int(np.argmax(roi_trace[a:b]))
            sel = np.array([peak], dtype=int)

            # The analysis window is a whole cycle around that peak, NOT the
            # drawn box: APD needs the foot of the upstroke and the full
            # repolarisation, which a short bracket would cut off (producing
            # the missing points).  Repolarisation is taken as the first
            # crossing after the peak, so reaching into the next beat is safe.
            pre_ms = 45.0
            post_ms = (global_cl * 0.98
                       if np.isfinite(global_cl) else 350.0)
            single_window = True

    res.n_beats = int(sel.size)
    if sel.size == 0:
        return res
    if sel.size > 1:
        res.cycle_length_ms = float(np.median(np.diff(sel)) * dt)
    elif single_window and np.isfinite(global_cl):
        res.cycle_length_ms = global_cl
    if post_ms is None:
        post_ms = (res.cycle_length_ms * 0.95
                   if np.isfinite(res.cycle_length_ms) else 300.0)

    res.ref_beat_times_ms = sel.astype(float) * dt
    if not single_window:
        # align the analysis window to this ROI's own transient rather than
        # to the reference channel's beat marker (see refine_beats)
        search = (res.cycle_length_ms * 0.4
                  if np.isfinite(res.cycle_length_ms) else 50.0)
        sel = refine_beats(roi_trace, sel, fps, search_ms=search)

    keys = [f"APD{l}" if role != "Ca" else f"CaTD{l}" for l in levels]
    res.levels = tuple(levels)
    ys, xs = np.where(mask)
    # stacks of per-pixel values, one row per beat
    stacks = {k: [] for k in keys}
    stacks.update({"tau_ms": [], "amplitude": [], "activation_ms": [],
                   "time_to_peak_ms": [], "dvdt_max_pct_per_ms": []})
    # OMAP2014-compatible durations (omap2014.py), stored next to the V3 ones
    o_keys = ([f"{k}{o2014.SUFFIX}" for k in keys] if omap2014_compat
              else [])
    if omap2014_rules:
        o_keys = []      # the OMAP2014 values *are* the main columns
    stacks.update({k: [] for k in o_keys})
    sel_list = [int(b) for b in sel]

    # Resting level over the whole recording, so the amplitude (and hence
    # APDxx) does not depend on how tightly the user bracketed.  Preprocessing
    # caches this; only fall back to measuring it here if it is missing.
    rest = getattr(proc, "rest_level", None)
    if rest is not None and rest.shape == mask.shape:
        gbase = rest[ys, xs].astype(np.float64)
    else:
        gbase = np.percentile(proc.dff[::4, ys, xs].astype(np.float64),
                              5, axis=0)

    # Follow repolarisation past the end of a narrow selection, up to the next
    # transient.  A whole cycle is ample for even a long action potential, so
    # this fills in APDs that a short hand-drawn box would otherwise blank --
    # the way OMAP2014 behaves.  The window being a whole cycle wide is *not*
    # on its own a guarantee that the crossing found belongs to this beat: a
    # transient that has not relaxed by the time the next one arrives has no
    # crossing of its own, and the search would happily take the next beat's.
    # compute_maps is therefore told the cycle length, and cuts each pixel at
    # its own next upstroke as well as rejecting durations near a full cycle.
    cl = res.cycle_length_ms
    if not np.isfinite(cl) and beats.size > 1:
        cl = float(np.median(np.diff(beats)) * dt)   # recording-wide pacing
    post_search_ms = cl * 0.98 if np.isfinite(cl) else max(post_ms, 400.0)
    cl_guard = float(cl) if np.isfinite(cl) else None

    for bi, beat in enumerate(sel):
        if progress is not None:
            progress(bi / max(1, len(sel)),
                     f"{role or 'ROI'}: beat {bi + 1}/{len(sel)}")
        mr = compute_maps(proc, int(beat), pre_ms=pre_ms, post_ms=post_ms,
                          levels=levels, compute_tau=True, mask=mask,
                          baseline=gbase, post_search_ms=post_search_ms,
                          cycle_length_ms=cl_guard,
                          duration_start=duration_start_for(role),
                          baseline_offset=baseline_offset)
        if not omap2014_rules:
            for lvl, key in zip(levels, keys):
                stacks[key].append(mr.apd[lvl][ys, xs])
                st = mr.flags.get(lvl, {})
                acc = res.flags.setdefault(
                    key, {"n_total": 0, "n_no_crossing": 0, "n_over_cl": 0})
                for k in acc:
                    acc[k] += int(st.get(k, 0))
        stacks["tau_ms"].append(mr.tau[ys, xs])
        stacks["amplitude"].append(mr.amplitude[ys, xs])
        stacks["activation_ms"].append(mr.activation[ys, xs])
        stacks["time_to_peak_ms"].append(mr.ttp[ys, xs])
        stacks["dvdt_max_pct_per_ms"].append(
            mr.dvdt[ys, xs] if mr.dvdt is not None
            else np.full(len(ys), np.nan))
        if o_keys or omap2014_rules:
            # OMAP2014 applies one window to every pixel: the drawn range for
            # a hand-bracketed beat, otherwise foot-to-next-foot of the ROI
            # mean (what a careful OMAP2014 user would draw for each beat)
            if single_window and drawn_window is not None:
                wa, wb = drawn_window
            else:
                nxt = sel_list[bi + 1] if bi + 1 < len(sel_list) else None
                wa, wb = o2014.beat_window(
                    roi_trace, int(beat), nxt,
                    cl / dt if np.isfinite(cl) else np.nan)
            od = o2014.durations(proc.dff[wa:wb + 1][:, ys, xs], levels, dt)
            for lvl, ok_ in zip(levels, o_keys):
                stacks[ok_].append(od[lvl])
            if omap2014_rules:
                for lvl, key in zip(levels, keys):
                    stacks[key].append(od[lvl])
                    acc = res.flags.setdefault(
                        key, {"n_total": 0, "n_no_crossing": 0,
                              "n_over_cl": 0})
                    acc["n_total"] += int(od[lvl].size)
                    acc["n_no_crossing"] += int((~np.isfinite(od[lvl])).sum())
        row = {"beat_ms": round(float(beat * dt), 1)}
        for lvl, key in zip(levels, keys):
            s = map_stats(stacks[key][-1] if omap2014_rules else mr.apd[lvl])
            row[f"{key}_mean_ms"] = _r(s["mean"])
            row[f"{key}_sd_ms"] = _r(s["std"])
        for ok_ in o_keys:
            vals = stacks[ok_][-1]
            vals = vals[np.isfinite(vals)]
            row[f"{ok_}_mean_ms"] = _r(float(vals.mean()) if vals.size
                                       else np.nan)
        row["tau_mean_ms"] = _r(map_stats(mr.tau)["mean"])
        row["amplitude_mean"] = _r(map_stats(mr.amplitude)["mean"], 4)
        if mr.dvdt is not None:
            row["dvdt_max_mean_pct_per_ms"] = _r(map_stats(mr.dvdt)["mean"])
        act = map_stats(mr.activation)
        row["activation_spread_ms"] = _r(act["max"] - act["min"]
                                         if act["n"] else np.nan)
        row["n_pixels"] = int(map_stats(
            stacks[keys[0]][-1] if omap2014_rules
            else mr.apd[levels[0]])["n"])
        res.per_beat.append(row)

    # per-pixel values: mean (and SD) across the beats in range,
    # plus every individual measurement for full-detail export
    res.pixels = {"y": ys.astype(int), "x": xs.astype(int)}
    res.beat_times_ms = sel.astype(float) * dt
    for key, rows in stacks.items():
        if not rows:
            continue
        arr = np.vstack(rows)                     # (n_beats, n_pixels)
        res.raw[key] = arr
        # an all-NaN pixel, or a single beat, legitimately yields NaN / zero
        # spread -- silence the expected numpy warnings
        with np.errstate(invalid="ignore"), \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(arr, axis=0)
            sd = np.nanstd(arr, axis=0)
        n_ok = np.sum(np.isfinite(arr), axis=0)
        res.pixels[key] = mean
        res.pixels[f"{key}_sd"] = sd
        res.pixels[f"{key}_n_beats"] = n_ok

    # aggregate across beats
    for field_name in list(res.per_beat[0].keys()):
        if field_name == "beat_ms":
            continue
        vals = np.array([r[field_name] for r in res.per_beat], dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size:
            res.summary[field_name] = {"mean": float(vals.mean()),
                                       "std": float(vals.std()),
                                       "n": int(vals.size)}

    # the ROI waveform (ROI mean, ensemble-averaged) is analysed by
    # pipeline.roi_analysis with the Calcium / APD tab's own function, so the
    # two pages cannot disagree
    return res


def _r(v, nd=2):
    return float("nan") if v is None or not np.isfinite(v) else round(float(v), nd)


def map_stats(values: np.ndarray) -> dict:
    v = values[np.isfinite(values)]
    if v.size == 0:
        return {"mean": np.nan, "std": np.nan, "median": np.nan,
                "n": 0, "min": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
        "median": float(np.median(v)),
        "n": int(v.size),
        "min": float(np.min(v)),
        "max": float(np.max(v)),
    }
