"""
apd.py -- action-potential kinetics, focused on the Phase 0 upstroke.

The headline upstroke parameter is the **upstroke duration (rise time)** --
the 10%-to-90% rise of the action potential, the reliable, calibration-free
descriptor of Phase 0.

The maximum upstroke velocity (dV/dt max) is reported too, on request, but
read it with care: optical Vm is a relative fluorescence signal (ΔF/F) with
no absolute calibration, so it is given in signal units per ms and, more
usefully, normalised to the beat's own amplitude (% of amplitude per ms).
Even normalised it is only a relative index: at 1 kHz a mouse upstroke spans
a few frames, and the spatiotemporal smoothing, the dye response and the
optical depth averaging all flatten it, so values are far below
microelectrode dV/dt and depend on the acquisition and filter settings.

Meant to run on an ensemble-averaged action potential (the ROI mean averaged
over beats), so the landmarks are read from a clean waveform.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import analysis


@dataclass
class APParams:
    """Action-potential kinetics for one averaged upstroke."""

    # landmarks (ms, relative to the start of the supplied trace)
    t0_ms: float = np.nan               # foot / initiation of depolarisation
    activation_ms: float = np.nan       # time of the steepest upstroke point
    peak_ms: float = np.nan
    baseline: float = np.nan
    peak_value: float = np.nan
    amplitude: float = np.nan

    # --- Phase 0 upstroke ---
    rise_time_ms: float = np.nan        # upstroke duration, 10% -> 90%
    ttp_ms: float = np.nan              # t0 -> peak
    # maximum upstroke velocity (dF/dt max on the rise, foot -> peak); see the
    # module docstring for why it is only a relative index
    dvdt_max: float = np.nan            # signal units per ms
    dvdt_max_norm: float = np.nan       # % of amplitude per ms

    # --- repolarisation ---
    apd: dict = field(default_factory=dict)   # {30/50/80/90: ms from activation}

    # data for plotting
    marks: dict = field(default_factory=dict)
    # automatic baseline (local diastolic level) and whether ``baseline`` was
    # set by hand instead
    baseline_auto: float = np.nan
    baseline_manual: bool = False
    # human-readable problems with the measurement, for the GUI to surface
    warnings: list = field(default_factory=list)
    # landmarks the user placed by hand (mark name -> time, ms)
    manual: dict = field(default_factory=dict)
    # OMAP2014-compatible APD {level: ms} (see omap2014.py); filled by the
    # pipeline, which knows the analysis window
    omap2014: dict = field(default_factory=dict)


def _interp_time(t, y, i0, i1, level, rising):
    if i1 <= i0:
        return np.nan
    seg = y[i0:i1 + 1]
    idx = np.where(seg >= level)[0] if rising else np.where(seg <= level)[0]
    if len(idx) == 0:
        return np.nan
    k = idx[0]
    if k == 0:
        return float(t[i0])
    y0, y1 = seg[k - 1], seg[k]
    frac = (level - y0) / (y1 - y0) if y1 != y0 else 0.0
    frac = min(max(frac, 0.0), 1.0)
    return float(t[i0 + k - 1] + frac * (t[i0 + k] - t[i0 + k - 1]))


def analyse_ap(trace, fps, baseline=None, levels=(30, 50, 80, 90),
               peak_hint_ms=None, manual=None,
               cycle_length_ms=None) -> APParams:
    """Kinetics of one (ensemble-averaged) action potential.

    Reports the upstroke duration (10-90% rise time), activation time, and
    APDxx.  No absolute-slope measure is produced, by design (see module doc).

    ``peak_hint_ms`` says where the analysed beat's peak is expected inside
    the window (the ensemble alignment point), so a neighbouring beat caught
    at the window edge cannot be mistaken for this one.

    ``manual`` is ``{mark_name: time_ms}`` for landmarks placed by hand
    (``"t0"``, ``"activation"``, ``"peak"``, ``"10%"``, ``"90%"``,
    ``"APD50"`` ...); every parameter derived from a moved landmark is
    recomputed from it, so the table always matches the plot.

    ``cycle_length_ms``, when known, rejects an APD longer than
    ``analysis.DUR_CL_FRAC`` of a cycle: an action potential that leaves no
    diastolic interval is a crossing picked up on the following beat, not a
    long APD, and is flagged in ``warnings`` rather than reported.
    """
    y = np.asarray(trace, dtype=np.float64)
    n = y.size
    p = APParams()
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
    # baseline: the local diastolic level before the upstroke, unless set by
    # hand (dragged on the APD tab) -- analysis.diastolic_level, the same
    # definition as the Calcium tab, the maps and the ROI Excel
    p.baseline_auto = analysis.diastolic_level(y, peak_idx, dt)[0]
    base = p.baseline_auto if baseline is None else float(baseline)
    p.baseline_manual = baseline is not None
    amp = peak_val - base
    if amp <= 1e-9:
        return p
    p.baseline, p.peak_value, p.amplitude = base, peak_val, amp
    p.peak_ms = float(t[peak_idx])

    # ---- foot (t0): last rise through the LOCAL diastolic level + 5 % of
    # amplitude before the upstroke (analysis.local_foot); the window-wide
    # baseline put t0 ~30 ms early on a drifting diastole ----
    foot_i_auto, foot_level, _ = analysis.local_foot(y, peak_idx, peak_val,
                                                     dt, base=base)
    up_base, up_amp = base, amp          # one baseline for every landmark
    if "t0" in man:
        p.t0_ms = float(min(man["t0"], p.peak_ms))
        foot_i = int(min(max(round(p.t0_ms / dt), 0), max(peak_idx - 1, 0)))
    else:
        foot_i = foot_i_auto
        p.t0_ms = _interp_time(t, y, foot_i, peak_idx, foot_level, rising=True)
        if not np.isfinite(p.t0_ms):
            p.t0_ms = float(t[foot_i])
    p.ttp_ms = p.peak_ms - p.t0_ms

    # ---- activation: time of the steepest point of the upstroke ----
    # (used only as the reference for APD; the slope magnitude is not
    # reported because the optical signal is uncalibrated)
    dvdt = np.gradient(y) / dt
    up = dvdt[foot_i:peak_idx + 1]
    if up.size:
        p.dvdt_max = float(np.max(up))
        if np.isfinite(amp) and amp > 0:
            p.dvdt_max_norm = 100.0 * p.dvdt_max / amp
    if "activation" in man:
        p.activation_ms = float(man["activation"])
    elif up.size:
        p.activation_ms = float(t[foot_i + int(np.argmax(up))])

    # ---- upstroke duration: 10% -> 90% rise time ----
    t10 = man.get("10%", _interp_time(t, y, foot_i, peak_idx,
                                      up_base + 0.10 * up_amp, rising=True))
    t90 = man.get("90%", _interp_time(t, y, foot_i, peak_idx,
                                      up_base + 0.90 * up_amp, rising=True))
    if np.isfinite(t10) and np.isfinite(t90):
        p.rise_time_ms = t90 - t10

    # ---- APDxx: from activation to x% repolarisation ----
    act_ref = p.activation_ms if np.isfinite(p.activation_ms) else p.t0_ms
    # stop at the next upstroke: past it the trace is rising again, so a
    # repolarisation level could only be crossed on the wrong beat
    end_i = analysis.decay_end_index(y, peak_idx, amp)
    apd_ms = {}
    for lvl in levels:
        target = base + (1.0 - lvl / 100.0) * amp
        tx = man.get(f"APD{lvl}",
                     _interp_time(t, y, peak_idx, end_i, target, rising=False))
        apd_ms[lvl] = tx
        p.apd[lvl] = (tx - act_ref) if np.isfinite(tx) else np.nan

    cl_cap = np.inf
    if cycle_length_ms is not None and np.isfinite(cycle_length_ms) \
            and cycle_length_ms > 0:
        cl_cap = analysis.DUR_CL_FRAC * float(cycle_length_ms)
    # a hand-placed landmark overrules the guard, as it overrules every other
    # automatic judgement
    rejected = [lvl for lvl in levels
                if np.isfinite(p.apd[lvl]) and p.apd[lvl] > cl_cap
                and f"APD{lvl}" not in man and "activation" not in man]
    for lvl in rejected:
        p.apd[lvl] = np.nan
        apd_ms[lvl] = np.nan
    if rejected:
        p.warnings.append(
            "APD" + "/".join(str(m) for m in rejected) +
            f" exceeded {analysis.DUR_CL_FRAC:.0%} of the {cycle_length_ms:.0f}"
            " ms cycle and was discarded -- the repolarisation level was "
            "crossed on the next beat, not this one")
    missing = [lvl for lvl in levels
               if not np.isfinite(p.apd[lvl]) and lvl not in rejected]
    if missing:
        p.warnings.append(
            "APD" + "/".join(str(m) for m in missing) +
            " not reached before the next upstroke -- the window is shorter "
            "than the repolarisation")

    p.marks = {
        "t0": (p.t0_ms, foot_level),
        "activation": (p.activation_ms,
                       analysis.value_at(t, y, p.activation_ms)
                       if np.isfinite(p.activation_ms) else np.nan),
        "peak": (p.peak_ms, peak_val),
    }
    # every landmark keeps an entry even when it could not be measured, so a
    # missing one can still be shown (and placed by hand) rather than simply
    # vanishing from the plot
    p.marks["10%"] = (t10, up_base + 0.10 * up_amp)
    p.marks["90%"] = (t90, up_base + 0.90 * up_amp)
    for lvl in levels:
        p.marks[f"APD{lvl}"] = (apd_ms[lvl], base + (1.0 - lvl / 100.0) * amp)
    # hand-placed landmarks ride on the trace they were dragged along
    for nm, tm in man.items():
        if nm in p.marks and np.isfinite(tm):
            p.marks[nm] = (float(tm), analysis.value_at(t, y, tm))
    return p


def params_table(p: APParams, levels=(30, 50, 80, 90)) -> list[tuple]:
    """(name, value, unit, note, source) rows for display / export.

    ``source`` names the hand-placed landmarks a value rests on, so an
    adjusted measurement is never mistaken for an automatic one.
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
        ("Upstroke duration (rise 10-90%)", f(p.rise_time_ms), "ms",
         "Phase 0 depolarisation duration", src("10%", "90%")),
        ("Time-to-peak (TTP)", f(p.ttp_ms), "ms", "t0 to peak",
         src("t0", "peak")),
        ("dV/dt max (normalised)", f(p.dvdt_max_norm), "%amp/ms",
         "max upstroke slope / amplitude x 100; relative index only "
         "(uncalibrated optical signal, limited by 1 kHz sampling and "
         "smoothing)", src("t0", "peak")),
        ("dV/dt max (signal units)", f(p.dvdt_max, 5), "ΔF/F per ms",
         "max upstroke slope in the processed signal's units; depends on "
         "dye loading and illumination -- do not compare across hearts",
         src("t0", "peak")),
        ("Activation time", f(p.activation_ms), "ms",
         "steepest point of the upstroke; APD reference",
         "manual: activation" if "activation" in man else ""),
    ]
    for lvl in levels:
        rows.append((f"APD{lvl}", f(p.apd.get(lvl)), "ms",
                     "activation to " + str(lvl) + "% repolarisation",
                     src("activation", f"APD{lvl}")))
    for lvl in levels:
        if lvl in (p.omap2014 or {}):
            rows.append((f"APD{lvl} (OMAP2014)", f(p.omap2014[lvl]), "ms",
                         "OMAP2014 definition: window min/max, foot % to "
                         f"{lvl}% repolarisation, whole frames", ""))
    rows += [
        ("baseline", f(p.baseline, 4), "",
         "diastolic level before the upstroke"
         + ("" if not getattr(p, "baseline_manual", False) else
            f" (automatic: {f(p.baseline_auto, 4)})"), src("baseline")),
        ("amplitude", f(p.amplitude, 4), "", "", src("peak")),
    ]
    return rows
