"""
calcium.py -- calcium-transient kinetics.

Parameters and definitions follow Jaimes et al. (2016), "A technical review of
optical mapping of intracellular calcium within myocardial tissue"
(Am J Physiol Heart Circ Physiol), Table 1 and Fig. 3.

The calcium transient has two phases, analysed separately:

    upstroke  -- SR release through the ryanodine receptor (RyR)
    extrusion -- removal by SERCA (early/fast) and NCX (late/slow)

All times are in milliseconds.  ``t0`` is the initiation of the calcium
departure (the foot of the upstroke); durations such as CaDxx are measured
from ``t0``, while T50 and tau are measured from the peak.

Because the derivative and the exponential fits need a clean signal, these are
meant to be run on an ensemble-averaged transient (e.g. the ROI mean averaged
over beats), not a single noisy pixel.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import analysis

try:
    from scipy.optimize import curve_fit
    _HAVE_SCIPY = True
except Exception:                                    # pragma: no cover
    _HAVE_SCIPY = False


@dataclass
class CaParams:
    """Calcium-transient kinetics for one averaged transient."""

    # landmarks (ms, relative to the start of the supplied trace)
    t0_ms: float = np.nan
    peak_ms: float = np.nan
    baseline: float = np.nan
    peak_value: float = np.nan
    amplitude: float = np.nan

    # --- upstroke (RyR / SR release) ---
    ttp_ms: float = np.nan               # t0 -> peak
    rise_time_ms: float = np.nan         # 10% -> 90% of the upstroke
    max_departure_velocity: float = np.nan   # (dF/dt)max, amplitude-units / ms

    # --- extrusion (SERCA / NCX) ---
    cad: dict = field(default_factory=dict)   # {30/50/80/90: ms from t0}
    t50_ms: float = np.nan               # peak -> 50% extrusion (SERCA)
    tau_fall_ms: float = np.nan          # single-exponential decay constant
    tau_fall_bi_ms: float = np.nan       # tau_fall from the biexponential fit
    tau_rise_bi_ms: float = np.nan       # tau_rise from the biexponential fit
    cad30_cad80_ratio: float = np.nan    # SERCA / NCX balance

    # fit quality (R^2) so a poor fit can be flagged
    tau_fall_r2: float = np.nan
    tau_bi_r2: float = np.nan
    # level the mono-exponential decays towards (estimated, see _fit_tau)
    tau_fall_asymptote: float = np.nan
    # automatic baseline (local diastolic level) and whether ``baseline`` was
    # set by hand instead
    baseline_auto: float = np.nan
    baseline_manual: bool = False
    # standard error of tau_fall_ms from the fit
    tau_fall_se: float = np.nan
    # tau on the early / late half of the fitted segment (model check)
    tau_fall_halves: tuple = (np.nan, np.nan)
    # OMAP2014-compatible CaTD {level: ms} (see omap2014.py); filled by the
    # pipeline, which knows the analysis window
    omap2014: dict = field(default_factory=dict)

    # data for plotting: landmark (time_ms, value) and the fitted curves
    marks: dict = field(default_factory=dict)
    fit_mono: tuple = ()                 # (t_ms, F) of the single-exp fit
    fit_bi: tuple = ()                   # (t_ms, F) of the biexponential fit

    # end of the usable decay (ms); beyond this the next beat has begun
    decay_end_ms: float = np.nan
    # human-readable problems with the window, for the GUI to surface
    warnings: list = field(default_factory=list)
    # landmarks the user placed by hand (mark name -> time, ms)
    manual: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
def _interp_time(t, y, i0, i1, level, rising):
    """Sub-sample time where ``y`` crosses ``level`` between i0 and i1."""
    if i1 <= i0:
        return np.nan
    seg = y[i0:i1 + 1]
    if rising:
        idx = np.where(seg >= level)[0]
    else:
        idx = np.where(seg <= level)[0]
    if len(idx) == 0:
        return np.nan
    k = idx[0]
    if k == 0:
        return float(t[i0])
    y0, y1 = seg[k - 1], seg[k]
    frac = (level - y0) / (y1 - y0) if y1 != y0 else 0.0
    frac = min(max(frac, 0.0), 1.0)
    return float(t[i0 + k - 1] + frac * (t[i0 + k] - t[i0 + k - 1]))


value_at = analysis.value_at


def _mono(t, a, tau, c):
    return a * np.exp(-t / tau) + c


def _biexp(t, a, tau_fall, tau_rise, c):
    # difference of exponentials: rises with tau_rise, decays with tau_fall
    return a * (np.exp(-t / tau_fall) - np.exp(-t / tau_rise)) + c


def _r2(y, yhat):
    y = np.asarray(y, float)
    ss_res = np.nansum((y - yhat) ** 2)
    ss_tot = np.nansum((y - np.nanmean(y)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan


# --------------------------------------------------------------------------- #
def analyse_ca_transient(trace, fps, baseline=None,
                         levels=(30, 50, 80, 90),
                         tau_skip_ms=0.0,
                         peak_hint_ms=None,
                         manual=None,
                         cycle_length_ms=None) -> CaParams:
    """Kinetics of one (ensemble-averaged) calcium transient.

    Parameters
    ----------
    trace
        1-D fluorescence over one cycle, upstroke near the start.
    fps
        Frames per second.
    baseline
        Baseline set by hand (a signal value).  ``None`` (default) uses the
        local diastolic level before the upstroke (analysis.diastolic_level).
    levels
        Extrusion percentages for CaD.
    tau_skip_ms
        The single exponential is fitted from 30 % extrusion (Jaimes et al.
        2016, Fig. 3), which already clears the rounded summit; a non-zero
        value starts it at least this long after the peak instead.
    peak_hint_ms
        Where in the window the analysed beat's peak is expected (the
        alignment point of the ensemble average).  Used to disambiguate the
        peak search when the window also contains part of a neighbouring
        beat.  ``None`` lets the peak be found from the shape alone.
    manual
        ``{mark_name: time_ms}`` landmarks placed by hand, overriding the
        automatic ones (``"t0"``, ``"peak"``, ``"10%"``, ``"90%"``, ``"T50"``,
        ``"CaD30"`` ...).  Automatic detection is right most of the time but
        not always -- on a noisy trace a crossing can be a few frames out --
        so every landmark can be corrected, and everything derived from it is
        then recomputed here rather than patched into the table, which keeps
        the reported parameters consistent with the marks on the plot.
    cycle_length_ms
        Pacing cycle length, if known.  A CaD longer than
        ``analysis.DUR_CL_FRAC`` of a cycle is reported as unmeasured and
        flagged: the transient would have to fill the entire cycle, leaving no
        diastolic interval, which in practice means the crossing was found on
        the next beat rather than this one.  This bites at fast pacing, where
        the calcium transient is precisely the signal that fails to relax in
        time -- and where a wrong CaD80 is most damaging, because it inverts
        the restitution relation instead of merely blurring it.
    """
    y = np.asarray(trace, dtype=np.float64)
    n = y.size
    p = CaParams()
    if n < 5:
        return p
    dt = 1000.0 / fps
    t = np.arange(n) * dt
    man = analysis.manual_times(manual, float(t[0]), float(t[-1]))
    p.manual = dict(man)

    if "peak" in man:
        peak_idx = int(round(man["peak"] / dt))
    else:
        align = None if peak_hint_ms is None else int(round(peak_hint_ms / dt))
        peak_idx = analysis.transient_peak_index(y, align_idx=align)
    peak_idx = int(min(max(peak_idx, 0), n - 1))
    peak_val = float(y[peak_idx])
    # baseline: the local diastolic level before the upstroke, unless one was
    # set by hand (a value, dragged on the Calcium tab) -- see
    # analysis.diastolic_level; the same definition as the maps and Excel
    p.baseline_auto = analysis.diastolic_level(y, peak_idx, dt)[0]
    base = p.baseline_auto if baseline is None else float(baseline)
    p.baseline_manual = baseline is not None
    amp = peak_val - base
    if amp <= 1e-9:
        return p
    p.baseline, p.peak_value, p.amplitude = base, peak_val, amp
    p.peak_ms = float(t[peak_idx])

    # everything after this index belongs to the next beat, not this decay
    end_i = analysis.decay_end_index(y, peak_idx, amp)
    p.decay_end_ms = float(t[end_i])

    # ---- t0: initiation of departure (foot of the upstroke) ----
    # last rise through the LOCAL diastolic level + 5 % of amplitude before
    # the upstroke (analysis.local_foot) -- not the window-wide baseline,
    # which a drifting diastole or a later dip pulls below the real foot
    foot_i_auto, foot_level, clipped = analysis.local_foot(
        y, peak_idx, peak_val, dt, base=base)
    up_base, up_amp = base, amp          # one baseline for every landmark
    if "t0" in man:
        # a hand-placed foot cannot sit after the peak; the fit windows below
        # all run foot -> peak -> decay and would be empty
        p.t0_ms = float(min(man["t0"], p.peak_ms))
        foot_i = int(min(max(round(p.t0_ms / dt), 0), max(peak_idx - 1, 0)))
    else:
        foot_i = foot_i_auto
        if clipped:
            p.warnings.append(
                "the upstroke starts before the window: t0 / TTP / rise time "
                "are clipped -- start the sampling range earlier, or drag t0")
        p.t0_ms = _interp_time(t, y, foot_i, peak_idx, foot_level, rising=True)
        if not np.isfinite(p.t0_ms):
            p.t0_ms = float(t[foot_i])
    p.ttp_ms = p.peak_ms - p.t0_ms

    # ---- rise time 10% -> 90% ----
    t10 = man.get("10%", _interp_time(t, y, foot_i, peak_idx,
                                      up_base + 0.10 * up_amp, rising=True))
    t90 = man.get("90%", _interp_time(t, y, foot_i, peak_idx,
                                      up_base + 0.90 * up_amp, rising=True))
    if np.isfinite(t10) and np.isfinite(t90):
        p.rise_time_ms = t90 - t10

    # ---- maximum departure velocity (dF/dt)max on the upstroke ----
    if peak_idx >= 1:
        dydt = np.gradient(y) / dt            # amplitude-units per ms
        up = dydt[foot_i:peak_idx + 1]
        if up.size:
            p.max_departure_velocity = float(np.max(up))

    # ---- CaD: t0 -> x% extrusion ----
    cad_ms = {}                       # absolute time of each CaD crossing
    for lvl in levels:
        # x% extruded == fallen to (1 - x/100) of amplitude above baseline
        target = base + (1.0 - lvl / 100.0) * amp
        tx = man.get(f"CaD{lvl}",
                     _interp_time(t, y, peak_idx, end_i, target, rising=False))
        cad_ms[lvl] = tx
        p.cad[lvl] = (tx - p.t0_ms) if np.isfinite(tx) else np.nan

    # a CaD that fills the cycle is the next beat's crossing, not this one's
    cl_cap = np.inf
    if cycle_length_ms is not None and np.isfinite(cycle_length_ms) \
            and cycle_length_ms > 0:
        cl_cap = analysis.DUR_CL_FRAC * float(cycle_length_ms)
    # a landmark the user placed by hand is deliberate and overrides the
    # guard: the point of being able to drag one is to overrule the automatic
    # judgement, including this one
    rejected = [lvl for lvl in levels
                if np.isfinite(p.cad[lvl]) and p.cad[lvl] > cl_cap
                and f"CaD{lvl}" not in man and "t0" not in man]
    for lvl in rejected:
        p.cad[lvl] = np.nan
        cad_ms[lvl] = np.nan
    if rejected:
        p.warnings.append(
            "CaD" + "/".join(str(m) for m in rejected) +
            f" exceeded {analysis.DUR_CL_FRAC:.0%} of the {cycle_length_ms:.0f}"
            " ms cycle and was discarded -- the transient had not relaxed "
            "before the next beat, so the crossing found belongs to that "
            "beat; measure CaD50 instead, or ensemble-average more beats")

    missing = [lvl for lvl in levels
               if not np.isfinite(p.cad[lvl]) and lvl not in rejected]
    if missing:
        p.warnings.append(
            "CaD" + "/".join(str(m) for m in missing) +
            " not reached before the next beat -- the window is shorter than "
            "the decay")

    # ---- T50: peak -> 50% extrusion ----
    # This is the same instant as CaD50 -- one crossing, reported twice (from
    # the peak, and from t0).  So it shares CaD50's landmark instead of
    # getting one of its own: two markers on the same point cannot be told
    # apart by clicking, and dragging one would leave the other behind.
    if 50 in levels:
        t50_abs = cad_ms[50]
        own_t50_mark = False
    else:
        t50_abs = man.get("T50", _interp_time(t, y, peak_idx, end_i,
                                              base + 0.5 * amp, rising=False))
        own_t50_mark = True
    if np.isfinite(t50_abs):
        p.t50_ms = t50_abs - p.peak_ms

    # ---- CaD30 / CaD80 ratio ----
    if p.cad.get(30) and p.cad.get(80) and np.isfinite(p.cad[30]) \
            and np.isfinite(p.cad[80]) and p.cad[80] != 0:
        p.cad30_cad80_ratio = p.cad[30] / p.cad[80]

    # ---- tau_fall: single exponential on the decay ----
    _fit_tau(p, t, y, peak_idx, base, amp, dt, tau_skip_ms, fps, end_i)

    # ---- biexponential over the whole transient from t0 ----
    _fit_bi(p, t, y, foot_i, base, amp, dt, end_i)

    # ---- fit quality: say so rather than let a bad tau look authoritative --
    if np.isfinite(p.tau_fall_r2) and p.tau_fall_r2 < 0.8:
        p.warnings.append(f"mono-exponential fit is poor (R²="
                          f"{p.tau_fall_r2:.2f}): treat tau_Fall with care")
    if np.isfinite(p.tau_bi_r2) and p.tau_bi_r2 < 0.8:
        p.warnings.append(f"biexponential fit is poor (R²={p.tau_bi_r2:.2f}): "
                          "an ROI mean spanning tissue with different "
                          "activation times has a non-exponential upstroke")

    # landmarks for plotting, in the order they occur in the transient
    p.marks = {
        "t0": (p.t0_ms, foot_level),
        "10%": (t10, up_base + 0.10 * up_amp),
        "90%": (t90, up_base + 0.90 * up_amp),
        "peak": (p.peak_ms, peak_val),
    }
    if own_t50_mark:
        p.marks["T50"] = (t50_abs, base + 0.5 * amp)
    for lvl in levels:
        p.marks[f"CaD{lvl}"] = (cad_ms[lvl], base + (1.0 - lvl / 100.0) * amp)
    # a hand-placed landmark rides on the trace itself, so it stays visibly
    # attached to the waveform it was dragged along
    for nm, tm in man.items():
        if nm in p.marks and np.isfinite(tm):
            p.marks[nm] = (float(tm), value_at(t, y, tm))
    return p


# Prior SD of the mono-exponential asymptote around the diastolic level, as a
# fraction of amplitude (see _fit_tau).
TAU_ASYMPTOTE_PRIOR_SD = 0.05
# Relative standard error of tau above which the fit is flagged as poorly
# determined.
TAU_MAX_REL_SE = 0.15
# |tau(early half) - tau(late half)| above this fraction of tau flags a decay
# that is not a single exponential.
TAU_MAX_HALF_DIFF = 0.30


def _tau_halves(x, z, tau0):
    """tau of ``z`` (asymptote removed) fitted on each half of ``x``."""
    out = []
    mid = x[-1] / 2.0
    for sel in (x <= mid, x > mid):
        xs, zs = x[sel], z[sel]
        if xs.size < 5 or np.any(zs <= 0):
            ok = zs > 0
            xs, zs = xs[ok], zs[ok]
        if xs.size < 5:
            out.append(np.nan)
            continue
        try:
            k = np.polyfit(xs, np.log(zs), 1)[0]
            out.append(float(-1.0 / k) if k < 0 else np.nan)
        except Exception:
            out.append(np.nan)
    return tuple(out)


def _fit_tau(p, t, y, peak_idx, base, amp, dt, tau_skip_ms, fps,
             end_i=None):
    """Single-exponential decay constant, F(t) = A e^(-t/tau) + B.

    Follows Jaimes et al. 2016 (Fig. 3): the fit covers the *late* extrusion
    phase, from 30 % of extrusion to the start of the next beat, not from the
    peak.  The rounded summit is not exponential; starting at the peak biased
    tau by +5 % on synthetic transients with a known constant, and on
    MC050808-004 it gave ~50 ms where the late decay alone gives ~30 ms.
    ``tau_skip_ms`` can push the start further (measured from the peak).

    The asymptote ``B`` is estimated, with a Gaussian prior centred on the
    measured diastolic level (SD = TAU_ASYMPTOTE_PRIOR_SD x amplitude) --
    a maximum-a-posteriori fit.  The two alternatives both failed a test:

    * B pinned to the diastolic level: stable, but at fast pacing the decay
      heads for a level below the diastolic minimum (the next beat arrives
      before calcium is back at rest), so tau was underestimated by 4 % at
      CL 300, 18 % at CL 200 and 34 % at CL 150 on synthetic data -- a bias
      that changes with the cycle length and so fakes a rate dependence;
    * B completely free: unbiased on clean synthetic ensembles, but on real
      recordings the short decay cannot separate B from tau and the result
      swung between 23 and 90 ms for different beat selections of the same
      recording (coefficient of variation 24-42 %).

    With the prior the synthetic error stays within 2 % at every cycle length
    and the spread on MC050808-004 drops to 16-24 % (validation/
    tau_candidates.py).  The standard error of tau is taken from the fit and
    stored in ``p.tau_fall_se``; above TAU_MAX_REL_SE of tau a warning is
    raised, because a single beat or a short decay often cannot pin tau down.
    If the fit fails or R^2 < 0.8 the pinned-B fit is used instead, with a
    warning.  The segment never runs past ``end_i``, where the following
    beat's upstroke starts.
    """
    stop_i = len(y) - 1 if end_i is None else int(end_i)
    skip = int(round(tau_skip_ms * fps / 1000.0))
    # first frame after the peak at or below 30 % extrusion
    after = np.where(y[peak_idx:stop_i + 1] <= base + 0.70 * amp)[0]
    start30 = peak_idx + int(after[0]) if len(after) else peak_idx
    start = min(max(start30, peak_idx + skip), len(y) - 3)
    tail = y[start:stop_i + 1] - base
    if tail.size < 4:
        return
    x = t[start:stop_i + 1] - t[start]
    span = float(x[-1]) if x.size else 0.0

    if _HAVE_SCIPY and tail.size >= 8:
        try:
            from scipy.optimize import least_squares

            def model(q):
                return q[0] * np.exp(-x / q[1]) + q[2]

            lb = [0.0, dt, -1.0 * amp]
            ub = [amp * 5, span * 10 + dt, 0.7 * amp]
            q0 = (max(tail[0], 1e-3), max(dt * 5, 40.0), 0.0)
            # noise level for the likelihood: residual RMS of a free fit
            free = least_squares(lambda q: model(q) - tail, q0,
                                 bounds=(lb, ub))
            sig = max(float(np.sqrt(np.mean(free.fun ** 2))), 1e-4 * amp)
            sd_b = TAU_ASYMPTOTE_PRIOR_SD * amp
            fit = least_squares(
                lambda q: np.concatenate([(model(q) - tail) / sig,
                                          [q[2] / sd_b]]),
                free.x, bounds=(lb, ub))
            a, tau, c = fit.x
            yhat = model(fit.x)
            r2 = _r2(tail, yhat)
            if 0 < tau < span * 8 and np.isfinite(r2) and r2 >= 0.8:
                p.tau_fall_ms = float(tau)
                p.tau_fall_r2 = r2
                p.tau_fall_asymptote = float(c + base)
                J = fit.jac
                try:
                    cov = np.linalg.inv(J.T @ J)
                    p.tau_fall_se = float(np.sqrt(max(cov[1, 1], 0.0)))
                except np.linalg.LinAlgError:
                    p.tau_fall_se = np.nan
                if np.isfinite(p.tau_fall_se) and \
                        p.tau_fall_se > TAU_MAX_REL_SE * tau:
                    p.warnings.append(
                        f"tau_Fall is poorly determined ({tau:.0f} ± "
                        f"{p.tau_fall_se:.0f} ms): the decay after 30 % "
                        "extrusion is too short or noisy -- average more "
                        "beats, or rely on CaD/T50 instead")
                # Model check: tau fitted separately on the first and second
                # half of the segment (asymptote held at the fitted B).  The
                # SE above only reflects noise; a decay that is not a single
                # exponential gives a small SE yet a tau that depends on how
                # much of the decay is included -- on MC050808-004 the SE was
                # 2-3 ms while tau ranged 21-53 ms across beat selections.
                p.tau_fall_halves = _tau_halves(x, tail - c, tau)
                t1, t2 = p.tau_fall_halves
                if np.isfinite(t1) and np.isfinite(t2) and \
                        abs(t1 - t2) > TAU_MAX_HALF_DIFF * tau:
                    p.warnings.append(
                        f"tau_Fall: the decay is not a single exponential "
                        f"(tau {t1:.0f} ms on the early half, {t2:.0f} ms on "
                        "the late half of the fitted segment), so tau depends "
                        "on how much decay the window holds -- compare "
                        "recordings by CaD/T50 rather than tau")
                p.fit_mono = (t[start:stop_i + 1], yhat + base)
                return
        except Exception:
            pass
        p.warnings.append(
            "tau_Fall: the asymptote fit failed or was poor, so the "
            "asymptote was pinned to the diastolic level -- at fast pacing "
            "this underestimates tau_Fall")
    _fit_tau_pinned(p, t, y, start, stop_i, base, amp, dt)


def _fit_tau_pinned(p, t, y, start, stop_i, base, amp, dt):
    """Fallback: B pinned to the measured baseline, fit down to ~2 %."""
    tail = y[start:stop_i + 1] - base
    x = t[start:stop_i + 1] - t[start]
    # stop once the signal first returns to ~2% of amplitude above baseline
    below = np.where(tail <= 0.02 * amp)[0]
    stop = int(below[0]) if len(below) else len(tail)
    stop = max(5, min(len(tail), stop))
    xf, yf = x[:stop], tail[:stop]
    if _HAVE_SCIPY:
        try:
            popt, _ = curve_fit(lambda tt, a, tau: a * np.exp(-tt / tau),
                                xf, yf,
                                p0=(max(yf[0], 1e-3), max(dt * 5, 40.0)),
                                maxfev=8000)
            tau = abs(popt[1])
            if 0 < tau < x[-1] * 8:
                p.tau_fall_ms = float(tau)
                yhat = popt[0] * np.exp(-xf / tau)
                p.tau_fall_r2 = _r2(yf, yhat)
                p.tau_fall_asymptote = float(base)
                tt = t[start:start + stop]
                p.fit_mono = (tt, popt[0] * np.exp(-(tt - tt[0]) / tau) + base)
                return
        except Exception:
            pass
    # last resort: log-linear slope
    yy = np.clip(yf, 1e-6, None)
    try:
        coef = np.polyfit(xf, np.log(yy), 1)
        if coef[0] < 0:
            p.tau_fall_ms = float(-1.0 / coef[0])
    except Exception:
        pass


def _fit_bi(p, t, y, foot_i, base, amp, dt, end_i=None):
    """Biexponential over the whole transient from t0, asymptote fitted.

    F(t) = A (e^(-t/tau_fall) - e^(-t/tau_rise)) + B, per Jaimes Eq. 2, giving
    a rise and a fall constant; the fall constant often differs from the
    single-exponential one when the post-peak is rounded.

    ``B`` is fitted within bounds rather than pinned to the diastolic level,
    for the same reason as in :func:`_fit_tau`: at fast pacing the decay
    heads below the diastolic minimum.  On synthetic data this reduced the
    tau_fall error at CL 150 ms from -54 % to about -29 %; the remainder is
    the model itself (a measured upstroke is not an exponential rise), which
    is why the single-exponential tau_fall is the one to report.

    The segment stops at ``end_i``: a difference of exponentials cannot
    represent a second upstroke, so including the start of the next beat
    inflates both constants and collapses R^2.
    """
    if not _HAVE_SCIPY:
        return
    stop_i = len(y) - 1 if end_i is None else int(end_i)
    seg = y[foot_i:stop_i + 1] - base
    if seg.size < 8:
        return
    x = t[foot_i:stop_i + 1] - t[foot_i]

    def model(tt, a, tau_fall, tau_rise, c):     # baseline removed
        return a * (np.exp(-tt / tau_fall) - np.exp(-tt / tau_rise)) + c

    try:
        popt, _ = curve_fit(
            model, x, seg, p0=(amp * 1.5, 80.0, 10.0, 0.0), maxfev=20000,
            bounds=([0, 1.0, 0.5, -1.0 * amp],
                    [amp * 20, x[-1] * 4, x[-1] * 4, 0.7 * amp]))
        a, tf, tr, _c = popt
        if tr > tf:                            # tau_fall is the slower one
            tf, tr = tr, tf
        p.tau_fall_bi_ms = float(tf)
        p.tau_rise_bi_ms = float(tr)
        p.tau_bi_r2 = _r2(seg, model(x, *popt))
        p.fit_bi = (t[foot_i:stop_i + 1], model(x, *popt) + base)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
def params_table(p: CaParams, levels=(30, 50, 80, 90)) -> list[tuple]:
    """(name, value, unit, physiology, source) rows for display / export.

    ``source`` says whether a value still rests on the automatic landmarks or
    on one the user moved by hand, naming the landmarks responsible -- a
    measurement that was adjusted should never be indistinguishable from one
    that was not, least of all months later in a spreadsheet.
    """
    def f(v, nd=2):
        return "" if v is None or not np.isfinite(v) else round(float(v), nd)

    man = set(p.manual or ())

    def src(*depends):
        # every level, amplitude and onset is measured from the baseline, so
        # a hand-set baseline touches them all
        touched = [d for d in depends if d in man and d != "baseline"]
        if getattr(p, "baseline_manual", False):
            touched = ["baseline"] + touched
        return "manual: " + ", ".join(touched) if touched else ""

    rows = [
        ("Time-to-peak (TTP)", f(p.ttp_ms), "ms", "RyR / SR release kinetics",
         src("t0", "peak")),
        ("Rise time (10-90%)", f(p.rise_time_ms), "ms",
         "RyR / SR release kinetics", src("10%", "90%")),
        ("Max departure velocity", f(p.max_departure_velocity, 4),
         "amp/ms", "fastest SR release rate", src("t0", "peak")),
    ]
    for lvl in levels:
        rows.append((f"CaD{lvl}", f(p.cad.get(lvl)), "ms",
                     "cytosolic Ca extrusion time course",
                     src("t0", f"CaD{lvl}")))
    for lvl in levels:
        if lvl in (p.omap2014 or {}):
            rows.append((f"CaTD{lvl} (OMAP2014)", f(p.omap2014[lvl]), "ms",
                         "OMAP2014 definition: window min/max, foot % to "
                         f"{lvl}% recovery, whole frames", ""))
    rows += [
        ("T50 (peak-50%)", f(p.t50_ms), "ms", "SERCA activity (early/fast)",
         src("peak", "T50", "CaD50")),   # shares CaD50's landmark
        ("tau_Fall (mono)", f(p.tau_fall_ms), "ms", "NCX / late extrusion",
         src("peak")),
        ("tau_Fall (bi)", f(p.tau_fall_bi_ms), "ms", "late extrusion (bi-exp)",
         src("t0", "peak")),
        ("tau_Rise (bi)", f(p.tau_rise_bi_ms), "ms", "upstroke (bi-exp)",
         src("t0", "peak")),
        ("CaD30/CaD80", f(p.cad30_cad80_ratio, 3), "",
         "SERCA / NCX balance", src("t0", "CaD30", "CaD80")),
        ("baseline", f(p.baseline, 4), "",
         "diastolic level before the upstroke"
         + ("" if not getattr(p, "baseline_manual", False) else
            f" (automatic: {f(p.baseline_auto, 4)})"), src("baseline")),
        ("amplitude", f(p.amplitude, 4), "", "", src("peak")),
        ("tau_Fall fit R^2", f(p.tau_fall_r2, 3), "", "", src("peak")),
        ("tau_Fall SE", f(p.tau_fall_se), "ms",
         "standard error of tau_Fall (mono)", src("peak")),
    ]
    return rows
