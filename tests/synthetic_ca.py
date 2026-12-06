"""
synthetic_ca.py -- calcium transients with analytically known kinetics.

Used by ``test_calcium_synthetic.py`` and ``synthetic_error_table.py`` to
measure how far OMap's numbers are from ground truth.

Two kinds of ground truth are produced, and they answer different questions:

* **Physiological truth** -- the constants the waveform was built from: the
  true onset of the upstroke and the true decay constant ``tau_fall``.
  Comparing against these shows how far a *definition* (e.g. "t0 is the 5 %
  crossing") sits from the underlying event.

* **Definition truth** -- each OMap definition applied exactly to the
  noise-free, continuous waveform (evaluated on a 5 us grid).  Comparing
  against these isolates the *algorithm* error: sampling, noise, filtering,
  ensemble averaging, baseline estimation.  A perfect implementation of the
  definition scores zero here.

Waveform models
---------------
``sigmoid`` (default)  F(s) = (1 - e^(-s/tau_rise))^n * e^(-s/tau_fall)
    Smooth foot (dF/dt = 0 at onset) like a measured upstroke; the late decay
    is exactly mono-exponential with ``tau_fall``.
``biexp``              F(s) = e^(-s/tau_fall) - e^(-s/tau_rise)
    Jaimes et al. 2016 Eq. 2 -- lets the biexponential fit be checked
    against its own model.  Its steepest point is the onset itself.

Beats are superimposed (steady-state train), so at fast pacing the next beat
starts on the unfinished decay of the previous one, as it does in tissue.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

DENSE_DT = 0.005          # ms, grid for the definition truth


@dataclass
class Shape:
    model: str = "sigmoid"
    tau_rise: float = 8.0     # ms
    tau_fall: float = 55.0    # ms
    n: int = 3                # sigmoid power

    def g(self, s):
        """Unit waveform, s = time since onset (ms); zero before onset."""
        s = np.asarray(s, float)
        out = np.zeros_like(s)
        m = s > 0
        if self.model == "biexp":
            out[m] = np.exp(-s[m] / self.tau_fall) - np.exp(-s[m] / self.tau_rise)
        else:
            out[m] = ((1 - np.exp(-s[m] / self.tau_rise)) ** self.n
                      * np.exp(-s[m] / self.tau_fall))
        return out

    def peak_scale(self):
        s = np.arange(0, 20 * self.tau_fall, DENSE_DT)
        return float(self.g(s).max())


def train(t, onsets, shape, amp, base):
    """Superimposed beat train sampled at times ``t`` (ms)."""
    k = 1.0 / shape.peak_scale()
    y = np.full(np.shape(t), float(base))
    for o in onsets:
        y += amp * k * shape.g(t - o)
    return y


# --------------------------------------------------------------------------- #
@dataclass
class Truth:
    """Landmarks of one steady-state beat, times relative to its onset."""
    onset: float = 0.0
    t_foot5: float = np.nan
    t10: float = np.nan
    t90: float = np.nan
    t_peak: float = np.nan
    t_maxslope: float = np.nan
    t_d2max: float = np.nan
    vmax: float = np.nan                  # amplitude units per ms
    base: float = np.nan                  # diastolic floor the beat leaves
    amp: float = np.nan
    down: dict = field(default_factory=dict)   # x% extruded -> time
    up: dict = field(default_factory=dict)     # rising crossing of the same
    tau_fall: float = np.nan
    tau_rise: float = np.nan

    # ---- Calcium signal tab (calcium.py) ----
    def ca_tab(self):
        d = {
            "TTP": self.t_peak - self.t_foot5,
            "Rise10-90": self.t90 - self.t10,
            "Vmax": self.vmax,
            "T50": self.down[50] - self.t_peak,
            "tau_mono": self.tau_fall,
            "tau_bi_fall": self.tau_fall,
        }
        for x in (30, 50, 80, 90):
            d[f"CaD{x}"] = self.down[x] - self.t_foot5
        return d

    # ---- maps / ROI Excel (compute_maps): Ca starts at the foot t0 ----
    def maps(self, start="t0"):
        t = {"t0": self.t_foot5, "maxslope": self.t_maxslope,
             "d2max": self.t_d2max}[start]
        d = {"TTP_map": self.t_peak - t}
        for x in (50, 80, 90):
            d[f"CaTD{x}"] = self.down[x] - t
        return d

    # ---- ROI waveform in the ROI results / Excel summary: since the pages
    # were unified this is the Calcium tab's own measurement (from t0) ----
    def trace(self):
        return {f"CaTD{x}": self.down[x] - self.t_foot5 for x in (50, 80, 90)}

    # ---- how far each t0 definition sits from the true onset ----
    def t0_definitions(self):
        return {
            "onset (true)": 0.0,
            "d2F/dt2 max (Jaimes, preferred)": self.t_d2max,
            "5% of amplitude (OMap V3)": self.t_foot5,
            "10% of amplitude (Jaimes, alternative)": self.t10,
            "dF/dt max (OMap maps / OMAP2014)": self.t_maxslope,
        }


def _cross(t, y, level, rising):
    idx = np.where(y >= level)[0] if rising else np.where(y <= level)[0]
    if not len(idx):
        return np.nan
    k = idx[0]
    if k == 0:
        return float(t[0])
    y0, y1 = y[k - 1], y[k]
    f = (level - y0) / (y1 - y0) if y1 != y0 else 0.0
    return float(t[k - 1] + f * (t[k] - t[k - 1]))


def truth(shape, cl, amp=1.0, base=0.0, n_prev=40):
    """Definition truth for a steady-state beat at cycle length ``cl``."""
    t = np.arange(-0.5 * cl, cl, DENSE_DT)
    onsets = [-k * cl for k in range(n_prev + 1)]
    y = train(t, onsets, shape, amp, base)
    i_on = int(np.searchsorted(t, 0.0))
    # this beat's peak: the maximum within the cycle that starts at onset
    seg = slice(i_on, i_on + int(cl / DENSE_DT) - 1)
    i_pk = i_on + int(np.argmax(y[seg]))
    floor = float(y[:i_pk].min())       # diastolic level it departs from
    peak = float(y[i_pk])
    A = peak - floor
    tr = Truth(base=floor, amp=A, tau_fall=shape.tau_fall,
               tau_rise=shape.tau_rise)
    tr.t_peak = float(t[i_pk])
    r = slice(i_on, i_pk + 1)
    tr.t_foot5 = _cross(t[r], y[r], floor + 0.05 * A, True)
    tr.t10 = _cross(t[r], y[r], floor + 0.10 * A, True)
    tr.t90 = _cross(t[r], y[r], floor + 0.90 * A, True)
    dy = np.gradient(y, DENSE_DT)
    i_ms = i_on + int(np.argmax(dy[r]))
    tr.t_maxslope = float(t[i_ms])
    tr.vmax = float(dy[i_ms])
    d2 = np.gradient(dy, DENSE_DT)
    if i_ms > i_on:
        tr.t_d2max = float(t[i_on + int(np.argmax(d2[i_on:i_ms + 1]))])
    else:                               # biexp: steepest at the onset
        tr.t_d2max = 0.0
    dseg = slice(i_pk, i_on + int(cl / DENSE_DT) - 1)
    for x in (30, 50, 80, 90):
        lvl = floor + (1 - x / 100.0) * A
        tr.down[x] = _cross(t[dseg], y[dseg], lvl, False)
        tr.up[x] = _cross(t[r], y[r], lvl, True)
    return tr


# --------------------------------------------------------------------------- #
@dataclass
class Scenario:
    name: str
    fps: float = 1000.0
    cl: float = 500.0
    snr: float = np.inf          # amplitude / per-pixel noise SD (pre-filter)
    filt: bool = True            # OMap default: 3x3x3 box, 3 passes
    shape: Shape = field(default_factory=Shape)
    n_beats: int = 20
    size: int = 9                # ROI is size x size pixels
    spread_ms: float = 0.0       # activation spread across the ROI
    amp: float = 1.0
    base: float = 0.2


def make_recording(sc: Scenario, seed=0):
    """(proc, beats, cycle_length_ms) ready for OMap's analysis functions.

    The camera clock is not locked to the stimulator, so the first onset gets
    a random sub-frame phase per seed.
    """
    rng = np.random.default_rng(seed)
    dt = 1000.0 / sc.fps
    lead = 0.6 * sc.cl + 30.0
    dur = lead + sc.n_beats * sc.cl + 0.6 * sc.cl
    nT = int(round(dur / dt))
    t = np.arange(nT) * dt
    first = lead + rng.uniform(0, dt)
    # beats that happened before the recording started, so the first
    # recorded beat is already at steady state
    onsets = first + sc.cl * np.arange(-40, sc.n_beats)
    H = W = sc.size
    yy, xx = np.mgrid[0:H, 0:W]
    # plane wave along x
    delay = (xx / max(W - 1, 1)) * sc.spread_ms
    stack = np.empty((nT, H, W), np.float64)
    cache = {}
    for i in range(H):
        for j in range(W):
            d = float(delay[i, j])
            if d not in cache:
                cache[d] = train(t, onsets + d, sc.shape, sc.amp, sc.base)
            stack[:, i, j] = cache[d]
    if np.isfinite(sc.snr):
        stack += (sc.amp / sc.snr) * rng.standard_normal(stack.shape)
    if sc.filt:
        from omap.preprocess import spatiotemporal_filter
        stack = spatiotemporal_filter(stack, kernel=3, passes=3)
    stack = stack.astype(np.float32)
    proc = SimpleNamespace(dff=stack, mask=np.ones((H, W), bool),
                           fps=sc.fps, frame_interval_ms=dt,
                           rest_level=None)
    tr = truth(sc.shape, sc.cl)
    ttp = tr.t_peak
    beats = np.array([int(round((o + ttp + delay.mean()) / dt))
                      for o in onsets if first - 1 <= o < dur - sc.cl * 0.5],
                     int)
    beats = beats[(beats > 0) & (beats < nT - 1)]
    return proc, beats, float(sc.cl)


def session_for(proc, beats, cl):
    """Minimal pipeline.Session around a synthetic recording."""
    from omap import pipeline
    ch = SimpleNamespace(processed=proc, trace=proc.dff.mean(axis=(1, 2)))
    s = pipeline.Session(channels={"Ca": ch}, beats=np.asarray(beats, int),
                         reference_role="Ca", cycle_length_ms=cl)
    return s


# --------------------------------------------------------------------------- #
def run_omap(sc: Scenario, seed=0):
    """Run OMap's three calcium paths on one synthetic recording.

    Returns ``{"ca_tab": {...}, "maps_px": {name: array}, "trace": {...}}``
    with durations in ms; ``maps_px`` holds every pixel x beat measurement.
    """
    from omap import pipeline, analysis
    proc, beats, cl = make_recording(sc, seed)
    ses = session_for(proc, beats, cl)

    _, _, p, info = pipeline.calcium_transient(ses, "Ca")
    ca = {"TTP": p.ttp_ms, "Rise10-90": p.rise_time_ms,
          "Vmax": p.max_departure_velocity, "T50": p.t50_ms,
          "tau_mono": p.tau_fall_ms, "tau_bi_fall": p.tau_fall_bi_ms,
          "tau_bi_rise": p.tau_rise_bi_ms}
    for x in (30, 50, 80, 90):
        ca[f"CaD{x}"] = p.cad.get(x, np.nan)
    ca["_n_beats"] = info.get("n_beats")
    ca["_warnings"] = list(p.warnings)

    res = analysis.roi_statistics(proc, proc.mask, beats[1:-1],
                                  levels=(50, 80, 90), role="Ca")
    mp = {f"CaTD{x}": res.raw.get(f"CaTD{x}", np.array([[np.nan]])).ravel()
          for x in (50, 80, 90)}
    mp["TTP_map"] = res.raw.get("time_to_peak_ms",
                                np.array([[np.nan]])).ravel()
    # ROI waveform as reported by the ROI analysis (pipeline.roi_analysis)
    wp = pipeline.roi_analysis(ses, proc.mask, levels=(50, 80, 90))["Ca"] \
        .waveform
    trc = ({f"CaTD{x}": wp.cad.get(x, np.nan) for x in (50, 80, 90)}
           if wp is not None else {})
    return {"ca_tab": ca, "maps_px": mp, "trace": trc}
