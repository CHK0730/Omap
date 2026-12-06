"""
One measurement, every page.

The Calcium tab, the APD tab, the ROI results dialog and the ROI Excel summary
all report the kinetics of the ROI waveform through ``pipeline.kinetics``;
hand adjustments made on a tab are stored on the session and used by every
page measuring the same ROI and range.  The per-pixel maps use the same
baseline definition (each beat's diastolic level, analysis.diastolic_level)
and follow a hand-set baseline as a fraction of the amplitude.
"""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synthetic_ca as S                                     # noqa: E402
from omap import analysis, pipeline                           # noqa: E402

SC = S.Scenario("unified", cl=300, snr=20, n_beats=12)


@pytest.fixture(scope="module")
def ses():
    proc, beats, cl = S.make_recording(SC, seed=1)
    s = S.session_for(proc, beats, cl)
    # the same signal as a "voltage" channel exercises the APD path too
    s.channels["Vm"] = s.channels["Ca"]
    return s


@pytest.fixture(scope="module")
def roi(ses):
    m = np.zeros(ses.channels["Ca"].processed.mask.shape, bool)
    m[2:7, 2:7] = True
    return m


@pytest.fixture
def clean(ses):
    ses.kinetics_manual.clear()
    yield ses
    ses.kinetics_manual.clear()


def _rng(ses):
    dt = ses.channels["Ca"].processed.frame_interval_ms
    b = ses.beats * dt
    return float(b[3] - 50), float(b[8] + 50)


def _durs(p, role):
    return p.cad if role == "Ca" else p.apd


@pytest.mark.parametrize("role", ["Ca", "Vm"])
def test_roi_results_report_the_tab_numbers(clean, roi, role):
    t0, t1 = _rng(clean)
    _, _, tab, _ = pipeline.kinetics(clean, role, roi, t0, t1)
    res = pipeline.roi_analysis(clean, roi, ranges={role: (t0, t1)},
                                levels=(50, 80, 90))[role]
    for lv in (50, 80, 90):
        assert _durs(res.waveform, role)[lv] == _durs(tab, role)[lv]
    row = [r for r in pipeline.roi_summary_rows({role: res})][0]
    lab = "CaTD" if role == "Ca" else "APD"
    assert row[f"waveform_{lab}80_ms"] == pytest.approx(
        _durs(tab, role)[80], abs=0.006)


def test_kinetics_is_the_tab_function(clean, roi):
    t0, t1 = _rng(clean)
    _, _, a, _ = pipeline.kinetics(clean, "Ca", roi, t0, t1)
    _, _, b, _ = pipeline.calcium_transient(clean, "Ca", roi_mask=roi,
                                            t_start_ms=t0, t_end_ms=t1)
    assert a.cad == b.cad and a.ttp_ms == b.ttp_ms
    assert not a.baseline_manual and a.baseline == a.baseline_auto


@pytest.mark.parametrize("role", ["Ca", "Vm"])
def test_manual_baseline_reaches_every_page(clean, roi, role):
    t0, t1 = _rng(clean)
    _, _, auto, _ = pipeline.kinetics(clean, role, roi, t0, t1)
    hand = auto.baseline_auto + 0.08 * (auto.peak_value - auto.baseline_auto)
    pipeline.set_manual_kinetics(clean, role, roi, t0, t1, baseline=hand,
                                 params=auto)
    assert pipeline.baseline_offset(clean, role) == pytest.approx(0.08)

    _, _, tab, _ = pipeline.kinetics(clean, role, roi, t0, t1)
    assert tab.baseline_manual and tab.baseline == pytest.approx(hand)
    # a higher baseline lowers every threshold's distance: shorter durations
    assert _durs(tab, role)[80] < _durs(auto, role)[80]

    res_m = pipeline.roi_analysis(clean, roi, ranges={role: (t0, t1)},
                                  levels=(50, 80, 90))[role]
    for lv in (50, 80, 90):
        assert _durs(res_m.waveform, role)[lv] == _durs(tab, role)[lv]

    # the per-pixel maps follow by the same fraction of each pixel's amplitude
    clean.kinetics_manual.clear()
    res_a = pipeline.roi_analysis(clean, roi, ranges={role: (t0, t1)},
                                  levels=(50, 80, 90))[role]
    lab = "CaTD" if role == "Ca" else "APD"
    m_a = np.nanmean(res_a.raw[f"{lab}80"])
    m_m = np.nanmean(res_m.raw[f"{lab}80"])
    assert m_m < m_a
    # and by about as much as the waveform moved
    d_tab = _durs(auto, role)[80] - _durs(tab, role)[80]
    assert (m_a - m_m) == pytest.approx(d_tab, rel=0.35)


def test_adjustment_is_tied_to_its_roi_and_range(clean, roi):
    t0, t1 = _rng(clean)
    _, _, auto, _ = pipeline.kinetics(clean, "Ca", roi, t0, t1)
    pipeline.set_manual_kinetics(clean, "Ca", roi, t0, t1,
                                 baseline=auto.baseline + 0.05,
                                 marks={"CaD80": auto.t0_ms + 100.0},
                                 params=auto)
    assert pipeline.manual_kinetics(clean, "Ca", roi, t0, t1)[0] is not None
    # another range or ROI is another waveform: automatic again
    assert pipeline.manual_kinetics(clean, "Ca", roi, t0, t1 + 30) == \
        (None, None)
    assert pipeline.manual_kinetics(clean, "Ca", ~roi, t0, t1) == (None, None)
    _, _, other, _ = pipeline.kinetics(clean, "Ca", roi, t0, t1 + 30)
    assert not other.baseline_manual and not other.manual
    # clearing every adjustment removes the entry
    pipeline.set_manual_kinetics(clean, "Ca", roi, t0, t1)
    assert "Ca" not in clean.kinetics_manual


def test_maps_baseline_is_each_pixels_diastolic_level(ses):
    """compute_maps' per-pixel baseline = diastolic_level of that pixel."""
    proc = ses.channels["Ca"].processed
    b = int(ses.beats[5])
    cl = ses.cycle_length_ms
    mr = analysis.compute_maps(proc, b, post_ms=cl * 0.95,
                               post_search_ms=cl * 0.98, cycle_length_ms=cl,
                               duration_start="t0")
    y, x = 4, 4
    pre = int(round(40.0 * proc.fps / 1000.0))
    lo = b - pre - 40
    seg = proc.dff[lo:b + int(cl * 0.5), y, x].astype(float)
    pk = int(np.argmax(seg[: pre + 40 + 10]))
    level = analysis.diastolic_level(seg, pk, proc.frame_interval_ms)[0]
    peak = float(seg[pk])
    assert mr.amplitude[y, x] == pytest.approx(peak - level, rel=0.02)


def test_manual_marks_also_reach_the_roi_results(clean, roi):
    t0, t1 = _rng(clean)
    _, _, auto, _ = pipeline.kinetics(clean, "Ca", roi, t0, t1)
    mark = float(auto.t0_ms + auto.cad[80] + 6.0)
    pipeline.set_manual_kinetics(clean, "Ca", roi, t0, t1,
                                 marks={"CaD80": mark}, params=auto)
    assert pipeline.baseline_offset(clean, "Ca") == 0.0   # maps unchanged
    _, _, tab, _ = pipeline.kinetics(clean, "Ca", roi, t0, t1)
    res = pipeline.roi_analysis(clean, roi, ranges={"Ca": (t0, t1)})["Ca"]
    assert res.waveform.cad[80] == tab.cad[80]
    assert tab.cad[80] == pytest.approx(auto.cad[80] + 6.0, abs=1.0)
    row = pipeline.roi_summary_rows({"Ca": res})[0]
    assert "CaD80" in row["waveform_manual_marks"]


def test_tab_export_holds_every_pixel(clean, roi, tmp_path, monkeypatch):
    """The Calcium / APD tab's Excel export: the tab's table first, then one
    row per pixel per beat -- none dropped, even past the sheet row limit."""
    openpyxl = pytest.importorskip("openpyxl")
    t0, t1 = _rng(clean)
    for role in ("Ca", "Vm"):
        _, _, p, _ = pipeline.kinetics(clean, role, roi, t0, t1)
        res = pipeline.kinetics_pixel_results(clean, role, roi, t0, t1,
                                              params=p)
        n_px = int(roi.sum())
        total = n_px * res.n_beats
        # a tiny row limit forces the points onto several sheets
        monkeypatch.setattr(pipeline, "MAX_POINT_ROWS", total // 3 + 1)
        path = str(tmp_path / f"{role}.xlsx")
        pipeline.export_kinetics_full(clean, role, p, path, roi_mask=roi,
                                      t_start_ms=t0, t_end_ms=t1)
        wb = openpyxl.load_workbook(path, read_only=True)
        names = wb.sheetnames
        assert names[0] in ("Calcium kinetics", "AP kinetics")
        pts = [n for n in names if n.startswith("All_points")]
        assert len(pts) == 3, names
        rows = 0
        lab = "CaTD" if role == "Ca" else "APD"
        for n in pts:
            data = list(wb[n].iter_rows(values_only=True))
            head = data[2]
            assert f"{lab}80" in head and "y" in head and "x" in head
            rows += sum(1 for r in data[3:] if r and isinstance(r[0], int))
        assert rows == total
        # the tab's own value is on the first sheet
        first = {r[0]: r[1] for r in wb[names[0]].iter_rows(values_only=True)
                 if r and r[0]}
        key = "CaD80" if role == "Ca" else "APD80"
        dur = p.cad if role == "Ca" else p.apd
        assert first[key] == pytest.approx(dur[80], abs=0.01)
        assert f"{lab}80 pixel mean (every pixel x beat)" in first
        wb.close()
