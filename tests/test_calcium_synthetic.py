"""
Ground-truth accuracy tests for OMap's calcium measurements.

Synthetic recordings with known kinetics (tests/synthetic_ca.py) are pushed
through the same functions the GUI uses -- ``pipeline.calcium_transient``
(Calcium signal tab), ``analysis.roi_statistics`` (maps / ROI Excel) and the
ROI waveform reported by ``pipeline.roi_analysis`` -- and every result is
compared with the truth.

Tolerances were fixed *before* the first run, from what a 1 kHz recording can
resolve: at most one frame (1 ms) of error on noise-free data, 2 ms under
realistic noise, 5 % on rates and time constants.  Where OMap misses them the
test is marked ``xfail(strict=True)`` with the cause, so the deviation stays
documented and the suite flags it (XPASS -> failure) once it is fixed.

The full error table is produced by ``tests/synthetic_error_table.py``.

Run:  python3 -m pytest tests/test_calcium_synthetic.py -v
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synthetic_ca as S                                     # noqa: E402

SEEDS = range(3)
FRAME_MS = 1.0

_cache = {}


def _errors(sc, path):
    """Mean error (OMap - truth) per parameter over SEEDS."""
    key = (sc.name, path)
    if key in _cache:
        return _cache[key]
    tr = S.truth(sc.shape, sc.cl)
    T = {"ca_tab": tr.ca_tab(), "maps_px": tr.maps(), "trace": tr.trace()}
    if sc.shape.model == "biexp":
        T["ca_tab"]["tau_bi_rise"] = sc.shape.tau_rise
    acc = {}
    for sd in SEEDS:
        r = S.run_omap(sc, seed=sd)
        for k, tv in T[path].items():
            v = r[path].get(k, np.nan)
            v = np.nanmean(v) if np.ndim(v) else v
            acc.setdefault(k, []).append((v - tv, tv))
    out = {k: (float(np.mean([e for e, _ in v])), v[0][1])
           for k, v in acc.items()}
    _cache[key] = out
    return out


IDEAL = S.Scenario("ideal", fps=1000, snr=np.inf, filt=False)
REAL = S.Scenario("SNR10+filter", fps=1000, snr=10, filt=True)
SLOW_CAM = S.Scenario("500fps", fps=500, snr=np.inf, filt=False)
FAST = S.Scenario("CL150", cl=150, snr=np.inf, filt=False)
BIEXP = S.Scenario("biexp", snr=np.inf, filt=False,
                   shape=S.Shape(model="biexp", tau_rise=8.0, tau_fall=55.0))

CA_DUR = ["TTP", "Rise10-90", "CaD30", "CaD50", "CaD80", "CaD90", "T50"]


# ---------------------------------------------------------------- truth --- #
def test_truth_is_self_consistent():
    tr = S.truth(S.Shape(), 500.0)
    assert 0 < tr.t_d2max < tr.t_foot5 < tr.t10 < tr.t_maxslope \
        < tr.t90 < tr.t_peak
    assert tr.down[30] < tr.down[50] < tr.down[80] < tr.down[90]
    assert abs(tr.amp - 1.0) < 1e-3


# --------------------------------------------- Calcium signal tab --------- #
@pytest.mark.parametrize("param", CA_DUR)
def test_ca_tab_noise_free_within_one_frame(param):
    err, _ = _errors(IDEAL, "ca_tab")[param]
    assert abs(err) <= FRAME_MS, f"{param}: error {err:+.2f} ms"


@pytest.mark.parametrize("param", CA_DUR)
def test_ca_tab_500fps_within_one_frame(param):
    err, _ = _errors(SLOW_CAM, "ca_tab")[param]
    assert abs(err) <= 2.0, f"{param}: error {err:+.2f} ms"


@pytest.mark.parametrize("param", CA_DUR)
def test_ca_tab_realistic_noise_within_2ms(param):
    err, _ = _errors(REAL, "ca_tab")[param]
    assert abs(err) <= 2.0, f"{param}: error {err:+.2f} ms"


def test_ca_tab_vmax_within_5pct():
    err, tv = _errors(IDEAL, "ca_tab")["Vmax"]
    assert abs(err / tv) <= 0.05


CL200_NOISY = S.Scenario("CL200+SNR10", cl=200, snr=10)


@pytest.mark.parametrize("sc", [IDEAL, REAL, FAST, CL200_NOISY],
                         ids=lambda sc: sc.name)
def test_ca_tab_tau_mono_within_5pct(sc):
    """Fitted from 30 % extrusion, asymptote with a prior at the diastolic
    level (Jaimes Fig. 3; see calcium._fit_tau).

    From the peak with B pinned it was +5 % on every waveform and -20 % at
    CL 150 ms; from 30 % with B pinned, -18 % at CL 200 and -34 % at CL 150."""
    err, tv = _errors(sc, "ca_tab")["tau_mono"]
    assert abs(err / tv) <= 0.05, f"tau_mono: {100 * err / tv:+.1f} %"


def test_tau_standard_error_is_reported_and_small_on_a_clean_ensemble():
    from omap import pipeline
    proc, beats, cl = S.make_recording(REAL, seed=0)
    ses = S.session_for(proc, beats, cl)
    _, _, p, _ = pipeline.calcium_transient(ses, "Ca")
    assert np.isfinite(p.tau_fall_se) and p.tau_fall_se > 0
    assert p.tau_fall_se < 0.05 * p.tau_fall_ms
    assert not any("poorly determined" in w for w in p.warnings)


def _two_rate_decay(fast=25.0, slow=70.0, w_fast=0.5):
    t = np.arange(400, dtype=float)
    y = np.full(t.size, 0.1)
    s = t[30:] - 30
    rise = (1 - np.exp(-s / 6.0)) ** 3
    y[30:] += rise * (w_fast * np.exp(-s / fast)
                      + (1 - w_fast) * np.exp(-s / slow))
    return y


def test_model_check_flags_a_decay_that_is_not_single_exponential():
    from omap import calcium
    p = calcium.analyse_ca_transient(_two_rate_decay(), 1000.0)
    assert any("not a single exponential" in w for w in p.warnings), \
        p.tau_fall_halves


def test_model_check_is_quiet_on_a_single_exponential_decay():
    from omap import pipeline
    for sc in (REAL, FAST, CL200_NOISY):
        proc, beats, cl = S.make_recording(sc, seed=1)
        _, _, p, _ = pipeline.calcium_transient(
            S.session_for(proc, beats, cl), "Ca")
        assert not any("not a single exponential" in w for w in p.warnings), \
            (sc.name, p.tau_fall_halves)


def test_biexp_fit_recovers_tau_fall_of_its_own_model():
    err, tv = _errors(BIEXP, "ca_tab")["tau_bi_fall"]
    assert abs(err / tv) <= 0.05, f"tau_bi_fall: {100 * err / tv:+.1f} %"


@pytest.mark.xfail(strict=False, reason=(
    "the biexponential is anchored at the integer frame of t0, not at a "
    "fitted onset, so up to one frame of onset error lands on tau_Rise: "
    "-3 % to +11 % depending on sub-frame phase (8 ms tau at 1 kHz)"))
def test_biexp_fit_recovers_tau_rise_of_its_own_model():
    err, tv = _errors(BIEXP, "ca_tab")["tau_bi_rise"]
    assert abs(err / tv) <= 0.05, f"tau_bi_rise: {100 * err / tv:+.1f} %"


@pytest.mark.parametrize("param", ["CaD80", "CaD90"])
def test_ca_tab_fast_pacing_within_2ms(param):
    """The baseline is the diastolic level this beat departs from
    (analysis.diastolic_level).  With the window's 5th percentile it sat
    ~1.5 % of amplitude above that floor at CL 150 ms and CaD80/90 came out
    2-3.5 ms early."""
    err, _ = _errors(FAST, "ca_tab")[param]
    assert abs(err) <= 2.0, f"{param}: error {err:+.2f} ms"


# ------------------------------------------ maps / ROI Excel (per pixel) -- #
@pytest.mark.parametrize("param", ["TTP_map", "CaTD50", "CaTD80", "CaTD90"])
def test_maps_noise_free_within_one_frame(param):
    err, _ = _errors(IDEAL, "maps_px")[param]
    assert abs(err) <= FRAME_MS, f"{param}: error {err:+.2f} ms"


@pytest.mark.parametrize("param", ["TTP_map", "CaTD50"])
def test_maps_realistic_noise_within_2ms(param):
    err, _ = _errors(REAL, "maps_px")[param]
    assert abs(err) <= 2.0, f"{param}: error {err:+.2f} ms"


@pytest.mark.parametrize("param", ["CaTD80", "CaTD90"])
@pytest.mark.xfail(strict=True, reason=(
    "two biases add up at SNR 10: the default filter plus noise put the foot "
    "t0 ~1 ms early (the Calcium tab's t0 behaves the same), and "
    "the single-pixel baseline (median of 5 frames around the diastolic "
    "minimum) sits below the true floor on a noisy pixel, so the 80/90 % "
    "crossings fall late: CaTD80 +2.9 ms, CaTD90 +4.4 ms at SNR 10, 9x9 ROI, "
    "default filter"))
def test_maps_late_levels_realistic_noise_within_2ms(param):
    err, _ = _errors(REAL, "maps_px")[param]
    assert abs(err) <= 2.0, f"{param}: error {err:+.2f} ms"


@pytest.mark.parametrize("start", ["maxslope", "t0", "d2max"])
def test_maps_duration_start_options_match_their_truth(start):
    """Each start landmark lands on its own definition (noise-free)."""
    from omap import analysis
    sc = IDEAL
    proc, beats, cl = S.make_recording(sc, seed=0)
    tr = S.truth(sc.shape, sc.cl)
    T = tr.maps(start)
    errs = {k: [] for k in T}
    for b in beats[2:-2]:
        mr = analysis.compute_maps(proc, int(b), post_ms=cl * 0.95,
                                   post_search_ms=cl * 0.98,
                                   cycle_length_ms=cl, duration_start=start)
        for lv in (50, 80, 90):
            errs[f"CaTD{lv}"].append(np.nanmean(mr.apd[lv]) - T[f"CaTD{lv}"])
    for k, e in errs.items():
        if not e:
            continue
        # d2max is an integer frame (no interpolation): allow one frame more
        tol = FRAME_MS * (2 if start == "d2max" else 1)
        assert abs(np.mean(e)) <= tol, f"{start} {k}: {np.mean(e):+.2f} ms"


def test_vm_keeps_activation_start_and_ca_uses_t0():
    from omap import analysis
    assert analysis.duration_start_for("Vm") == "maxslope"
    assert analysis.duration_start_for("Ca") == "t0"
    with pytest.raises(ValueError):
        proc, beats, cl = S.make_recording(IDEAL, seed=0)
        analysis.compute_maps(proc, int(beats[3]), duration_start="nope")


# ------------------------------- waveform panel / ROI ensemble (trace) ---- #
def test_trace_catd50_noise_free_within_one_frame():
    err, _ = _errors(IDEAL, "trace")["CaTD50"]
    assert abs(err) <= FRAME_MS


@pytest.mark.parametrize("param", ["CaTD80", "CaTD90"])
def test_trace_late_levels_noise_free_within_one_frame(param):
    """ROI waveform in the ROI results = the Calcium tab's CaD (from t0)."""
    err, _ = _errors(IDEAL, "trace")[param]
    assert abs(err) <= FRAME_MS, f"{param}: error {err:+.2f} ms"


@pytest.mark.parametrize("param", ["CaTD50", "CaTD80", "CaTD90"])
def test_trace_realistic_noise_within_2ms(param):
    err, _ = _errors(REAL, "trace")[param]
    assert abs(err) <= 2.0, f"{param}: error {err:+.2f} ms"


def test_roi_waveform_is_identical_to_the_calcium_tab():
    """Cross-page: the ROI results report exactly the Calcium tab's numbers."""
    for sc in (IDEAL, REAL):
        for sd in SEEDS:
            r = S.run_omap(sc, seed=sd)
            for x in (50, 80, 90):
                a, b = r["trace"][f"CaTD{x}"], r["ca_tab"][f"CaD{x}"]
                assert (np.isnan(a) and np.isnan(b)) or a == b, (sc.name, x)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
