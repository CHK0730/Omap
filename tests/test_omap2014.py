"""
Tests for the OMAP2014-compatible durations (omap/omap2014.py) and their
plumbing into the ROI Excel export and the Calcium / APD tabs.

Run:  python3 -m pytest tests/test_omap2014.py -v
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from omap import omap2014 as o2014                          # noqa: E402
import synthetic_ca as S                                     # noqa: E402


def _trapezoid():
    """0 for 20 frames, linear rise over 10, flat 30, linear fall over 40,
    0 after: every crossing is known exactly."""
    y = np.zeros(140)
    y[20:30] = np.linspace(0, 1, 10, endpoint=False)
    y[30:60] = 1.0
    y[60:100] = np.linspace(1, 0, 40, endpoint=False)
    return y


@pytest.fixture(autouse=True)
def _default_settings():
    old = (o2014.SETTINGS.foot_pct, o2014.SETTINGS.rule,
           o2014.SETTINGS.end_fallback)
    o2014.SETTINGS.foot_pct, o2014.SETTINGS.rule = 10.0, "first"
    o2014.SETTINGS.end_fallback = False
    yield
    (o2014.SETTINGS.foot_pct, o2014.SETTINGS.rule,
     o2014.SETTINGS.end_fallback) = old


def test_foot_to_end_crossing_in_whole_frames():
    y = _trapezoid()
    d = o2014.durations(y, (50, 80, 90), dt_ms=1.0)
    # rise reaches >= 0.1 at frame 21; falls to <= 0.5 at 80, <= 0.2 at 92,
    # <= 0.1 at 96 (first frame at or below each level)
    assert d[50][0] == 80 - 21
    assert d[80][0] == 92 - 21
    assert d[90][0] == 96 - 21
    for v in d.values():
        assert float(v[0]).is_integer()


def test_end_percent_is_percent_recovery():
    """AP End 80 -> crossing at 20 % of amplitude, i.e. APD80."""
    y = _trapezoid()
    d80 = o2014.durations(y, (80,), 1.0)[80][0]
    d20 = o2014.durations(y, (20,), 1.0)[20][0]
    assert d80 > d20


def test_window_min_max_normalisation_makes_it_window_dependent():
    """Starting the window on the upstroke raises the minimum and shortens
    the duration -- the OMAP2014 behaviour V3 reproduces on purpose."""
    y = _trapezoid() + 0.0
    full = o2014.durations(y, (80,), 1.0)[80][0]
    cut = o2014.durations(y[25:], (80,), 1.0)[80][0]     # starts mid-rise
    assert cut < full


def test_first_vs_last_crossing_rule_on_a_previous_tail():
    """A window that starts on the previous beat's tail: the first-crossing
    rule starts at the window edge, the last-crossing rule at the upstroke."""
    tail = np.linspace(0.5, 0.0, 15)
    y = np.concatenate([tail, _trapezoid()])
    first = o2014.durations(y, (80,), 1.0, rule="first")[80][0]
    last = o2014.durations(y, (80,), 1.0, rule="last")[80][0]
    clean = o2014.durations(_trapezoid(), (80,), 1.0)[80][0]
    assert last == clean
    assert first > last


def test_foot_setting_moves_the_start():
    y = _trapezoid()
    d10 = o2014.durations(y, (80,), 1.0, foot_pct=10)[80][0]
    d50 = o2014.durations(y, (80,), 1.0, foot_pct=50)[80][0]
    assert d50 == d10 - 4         # 0.1 reached at frame 21, 0.5 at frame 25


def test_no_recovery_inside_window_is_blank():
    y = _trapezoid()[:85]          # reaches 50 % (frame 80), not 20 %
    d = o2014.durations(y, (50, 80), 1.0)
    assert np.isfinite(d[50][0]) and np.isnan(d[80][0])


def test_many_pixels_at_once():
    y = _trapezoid()
    W = np.column_stack([y, 4 * y, np.zeros_like(y)])
    d = o2014.durations(W, (80,), 1.0)[80]
    assert d[0] == d[1] and np.isnan(d[2])   # scale-free; flat -> nan


# ---------------------------------------------------------------- plumbing --
def _roi(sc=None):
    from omap import analysis
    sc = sc or S.Scenario("o2014", snr=np.inf, filt=False, cl=300)
    proc, beats, cl = S.make_recording(sc, seed=0)
    return proc, beats, cl, analysis


def test_roi_statistics_stores_o2014_values_next_to_v3():
    proc, beats, cl, analysis = _roi()
    res = analysis.roi_statistics(proc, proc.mask, beats[1:-1], role="Ca")
    for lv in (50, 80, 90):
        k = f"CaTD{lv}{o2014.SUFFIX}"
        assert k in res.raw and np.isfinite(res.raw[k]).mean() > 0.9
        assert f"{k}_mean_ms" in res.summary
    # with a foot-to-next-foot window the OMAP2014 CaTD starts at the 10 %
    # crossing and stops at whole frames: within ~2 ms of the V3 value
    # measured from t0 (5 %) to the interpolated crossing
    v3 = np.nanmean(res.raw["CaTD80"])
    old = np.nanmean(res.raw[f"CaTD80{o2014.SUFFIX}"])
    assert abs(old - v3) < 3.0


def test_single_bracketed_beat_uses_the_drawn_window():
    proc, beats, cl, analysis = _roi()
    b = int(beats[3])
    dt = proc.frame_interval_ms
    wide = analysis.roi_statistics(proc, proc.mask, beats,
                                   t_start_ms=(b - 60) * dt,
                                   t_end_ms=(b + 200) * dt, role="Ca")
    tight = analysis.roi_statistics(proc, proc.mask, beats,
                                    t_start_ms=(b - 8) * dt,
                                    t_end_ms=(b + 60) * dt, role="Ca")
    k = f"CaTD50{o2014.SUFFIX}"
    # V3 is independent of the bracket, the OMAP2014 value is not
    assert np.nanmean(wide.raw["CaTD50"]) == \
        pytest.approx(np.nanmean(tight.raw["CaTD50"]), abs=0.01)
    assert np.nanmean(tight.raw[k]) < np.nanmean(wide.raw[k]) - 2


def test_excel_export_has_o2014_columns(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    from omap import pipeline
    proc, beats, cl, analysis = _roi()
    res = analysis.roi_statistics(proc, proc.mask, beats[1:-1], role="Ca")
    path = str(tmp_path / "roi.xlsx")
    pipeline.export_roi_excel({"Ca": res}, path)
    wb = openpyxl.load_workbook(path)
    header = [c.value for c in wb["All_points"][3]]
    for lv in (50, 80, 90):
        assert f"CaTD{lv}{o2014.SUFFIX}" in header
    assert f"CaTD80{o2014.SUFFIX}" in [c.value for c in wb["Ca_pixels"][3]]
    summary = " ".join(str(c.value) for row in wb["Summary"].iter_rows()
                       for c in row if c.value is not None)
    assert "_O2014" in summary


def test_calcium_and_apd_tabs_list_o2014_rows():
    from omap import pipeline, calcium, apd
    proc, beats, cl, _ = _roi()
    ses = S.session_for(proc, beats, cl)
    _, _, p, _ = pipeline.calcium_transient(ses, "Ca")
    names = [r[0] for r in calcium.params_table(p)]
    assert "CaTD80 (OMAP2014)" in names
    assert np.isfinite(p.omap2014[80])
    ses.channels["Vm"] = ses.channels["Ca"]
    _, _, ap, _ = pipeline.ap_transient(ses, "Vm")
    assert "APD80 (OMAP2014)" in [r[0] for r in apd.params_table(ap)]


def test_settings_are_honoured():
    proc, beats, cl, analysis = _roi()
    k = f"CaTD80{o2014.SUFFIX}"
    o2014.SETTINGS.foot_pct = 10
    a = np.nanmean(analysis.roi_statistics(proc, proc.mask, beats[1:-1],
                                           role="Ca").raw[k])
    o2014.SETTINGS.foot_pct = 50
    b = np.nanmean(analysis.roi_statistics(proc, proc.mask, beats[1:-1],
                                           role="Ca").raw[k])
    assert b < a - 3                     # later start -> shorter


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# ---- 2014-compatible preset ------------------------------------------------
def _cut_before_recovery():
    """Trapezoid cut at frame 85: the fall reaches only ~0.38, so there is no
    80 % (0.2) crossing inside the window."""
    return _trapezoid()[:86]


def test_no_crossing_is_blank_by_default():
    d = o2014.durations(_cut_before_recovery(), (80,), 1.0)[80][0]
    assert np.isnan(d)


def test_end_fallback_takes_the_window_end():
    y = _cut_before_recovery()
    d = o2014.durations(y, (50, 80), 1.0, end_fallback=True)
    assert d[80][0] == (len(y) - 1) - 21        # window end - foot
    assert d[50][0] == 80 - 21                  # real crossing unchanged


def test_end_fallback_does_not_change_measurable_points():
    y = _trapezoid()
    a = o2014.durations(y, (50, 80, 90), 1.0)
    b = o2014.durations(y, (50, 80, 90), 1.0, end_fallback=True)
    for lv in a:
        assert a[lv][0] == b[lv][0]


def test_end_fallback_needs_a_peak_before_the_end():
    y = np.linspace(0, 1, 30)                   # still rising at the end
    d = o2014.durations(y, (80,), 1.0, end_fallback=True)[80][0]
    assert np.isnan(d)


def test_module_defaults_are_2014_compatible():
    fresh = o2014.Settings()
    assert fresh.foot_pct == 40.0 and fresh.rule == "first"
    assert fresh.end_fallback


def test_set_compat_preset_and_restore():
    o2014.set_compat(True, plain_foot_pct=10.0)
    assert o2014.SETTINGS.end_fallback
    assert o2014.SETTINGS.foot_pct == o2014.COMPAT_FOOT_PCT == 40.0
    assert "window end" in o2014.describe()
    y = _trapezoid()
    # foot 40 %: rise reaches >= 0.4 at frame 24
    assert o2014.durations(y, (80,), 1.0)[80][0] == 92 - 24
    o2014.set_compat(False, plain_foot_pct=10.0)
    assert not o2014.SETTINGS.end_fallback
    assert o2014.SETTINGS.foot_pct == 10.0
