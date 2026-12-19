"""
Smoke test of the V5 automated mode: experiment log -> files -> ROI ->
batch -> summary workbook, on a synthetic paced recording (no .rsd needed).

Run:  QT_QPA_PLATFORM=offscreen python -m pytest tests/test_automation_gui.py
      or  python tests/test_automation_gui.py <experiment-log.xlsx> [HFD.xlsx]
"""
import os
import shutil
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omap import automation as au, pipeline                     # noqa: E402
from omap.preprocess import Processed                           # noqa: E402
from omap.rsd_io import Recording                               # noqa: E402

H, W, T = 40, 64, 3000


def _ap(t, tau_up=1.0, apd=30.0):
    y = np.where(t < 0, 0.0, 1 - np.exp(-np.maximum(t, 0) / tau_up))
    return y * np.where(t < apd * 0.4, 1.0, np.exp(-(t - apd * 0.4) / (apd * 0.45)))


def synthetic_session(pcl, seed=0, paced_until=2000.0, delay_ms=15.0):
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=float)
    beats = list(np.arange(60.0, paced_until, pcl)) if pcl else \
        list(np.arange(60.0, T, 180.0))
    b = beats[-1] + 230
    while b < T - 30:                    # spontaneous, slower, after pacing
        beats.append(b)
        b += 230
    yy, xx = np.mgrid[0:H, 0:W]
    delay = (xx / W) * 4.0               # activation spreads left -> right
    sess = pipeline.Session()
    base = pcl or 180.0                  # restitution: shorter at faster pacing
    for role, apd, lag in (("Vm", 18.0 + 0.1 * base, 0.0),
                           ("Ca", 40.0 + 0.15 * base, delay_ms)):
        trace = np.zeros(T)
        for bt in beats:
            trace += _ap(t - bt - lag, 1.0 if role == "Vm" else 8.0, apd)
        dff = np.empty((T, H, W), np.float32)
        for k in range(0, W):
            shift = int(round(delay[0, k]))
            dff[:, :, k] = np.roll(trace, shift)[:, None]
        dff += rng.normal(0, 0.02, dff.shape).astype(np.float32)
        mask = np.ones((H, W), bool)
        mask[:, :4] = False
        proc = Processed(dff=dff, mask=mask, fps=1000.0, frame_interval_ms=1.0,
                         amplitude=np.ones((H, W)), inverted=False,
                         rest_level=np.zeros((H, W), np.float32))
        rec = Recording(base="x", name=f"SYN-{role}", header={}, width=W,
                        height=H, frame_interval_ms=1.0,
                        data=(dff * 100 + 1000).astype(np.float32),
                        reference=None, channel_letter="A" if role == "Ca" else "B",
                        metadata_cols=4)
        sess.channels[role] = pipeline.ChannelResult(role=role, recording=rec,
                                                     processed=proc,
                                                     trace=dff[:, mask].mean(1))
    return sess


def _patch(log):
    pcl_of = {e.file_no: e.pcl for e in log.entries}
    au.find_recording = lambda folder, no: f"/fake/MC-{no}A.rsh" \
        if no in pcl_of else None

    def load(path, settings, opts=None, progress=None):
        no = os.path.basename(path).split("-")[1][:3]
        pcl = pcl_of.get(no)
        if pcl == 20:                    # the atrium follows only 2:1
            return synthetic_session(40.0, seed=int(no))
        return synthetic_session(pcl, seed=int(no))
    au.load_session = load


def _wait(app, cond, timeout=120):
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.time() - t0 > timeout:
            raise TimeoutError
    app.processEvents()


def run(log_path, hfd_path=None):
    from PySide6 import QtWidgets
    from omap import auto_gui
    from omap.traceutils import ellipse_mask
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # modal message boxes would block an unattended run
    QtWidgets.QMessageBox.information = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: None)
    QtWidgets.QMessageBox.question = staticmethod(
        lambda *a, **k: QtWidgets.QMessageBox.Yes)
    tmp = tempfile.mkdtemp()
    lp = os.path.join(tmp, "20200808-3.xlsx")
    shutil.copy(log_path, lp)
    log0 = au.read_experiment_log(lp)
    _patch(log0)

    home = auto_gui.HomeWindow(lambda: None, lambda: None)
    home.show()
    warnings = []
    auto_gui.AutoWindow._warn_restitution = lambda self, p: warnings.append(p)
    win = auto_gui.AutoWindow()
    win.ed_summary.setText("")
    win.show()
    win._load_log(lp)
    assert win.log is not None and win.btn_next.isEnabled()
    win._next()                                    # -> files
    assert win.stack.currentIndex() == 1
    # also analyse one 2:1 file (PCL 20) to see it rejected
    for r, e in enumerate(win.log.entries):
        if e.file_no in ("012",):
            win.tbl_files.item(r, 0).setCheckState(auto_gui.QtCore.Qt.Checked)
        if e.file_no not in ("001", "002", "004", "012", "017"):
            win.tbl_files.item(r, 0).setCheckState(auto_gui.QtCore.Qt.Unchecked)
    win.param_checks["APD90"].setChecked(True)
    win._next()                                    # -> ROI (loads reference)
    _wait(app, lambda: win.ref_session is not None)
    assert win.stack.currentIndex() == 2
    win.lst_roi.setCurrentRow(0)
    win._set_roi(("ellipse", (20, 20, 8, 8)), ellipse_mask((H, W), 20, 20, 8, 8))
    win.lst_roi.setCurrentRow(1)
    win._set_roi(("ellipse", (20, 48, 8, 8)), ellipse_mask((H, W), 20, 48, 8, 8))
    app.processEvents()
    assert win.btn_next.isEnabled(), "ROIs drawn but cannot start"
    assert "197 px" in win.lbl_prev.text(), win.lbl_prev.text()
    # cursors: dragging one redraws its waveform
    assert all(c is not None for c in win.cursors)
    class Ev:                                      # a minimal mouse event
        def __init__(self, ax, x, y, button=1, px=None):
            self.inaxes, self.xdata, self.ydata, self.button = ax, x, y, button
            self.x = px
    ax = win._img_axes["Vm"]
    before = win._cursor_lines[("Vm", 0)].get_ydata().copy()
    win._on_img_press(Ev(ax, 22, 20))
    win._on_img_motion(Ev(ax, 50, 12))
    _wait(app, lambda: not win._live_timer.isActive())   # live update
    assert (12, 50) in win.cursors, win.cursors
    moved = [k for k, ln in win._cursor_lines.items()]
    win._on_img_release(Ev(ax, 50, 12))
    assert len(win.prev_fig.axes) == 2              # Vm and Ca, no beat panel
    i = win.cursors.index((12, 50))
    assert not np.allclose(before, win._cursor_lines[("Vm", 0)].get_ydata()) \
        or i == 1
    win._next()                                    # -> batch
    _wait(app, lambda: not win._busy() and len(win.results) == 5)
    status = {(no, roi): rr.pick.status for no, fr in win.results.items()
              for roi, rr in fr.rois.items()}
    print(status)
    assert status[("001", "R")] == "OK"
    assert status[("012", "R")] == "PCL mismatch"
    apd = np.nanmean(win.results["001"].rois["R"].values["APD"])
    print("APD80 R 001:", apd)
    assert 15 < apd < 45
    # restitution: APD80 does not lengthen as the PCL shortens
    for roi in ("R", "L"):
        seq = [float(np.nanmean(win.results[n].rois[roi].values["APD"]))
               for n in ("001", "002", "004")]
        print("restitution", roi, [round(x, 1) for x in seq])
        assert seq[0] + 1 >= seq[1] and seq[1] + 1 >= seq[2], seq
    # results page: overview of every PCL + start / end editor
    win.tbl_res.selectRow(0)
    app.processEvents()
    assert win._sel == ("001", "R"), win._sel
    assert len(win.grid_fig.axes) == 2 * 5
    fr = win.results["001"]
    rr = fr.rois["R"]
    ca0, ca1 = rr.windows[0]["Ca"]
    cai0 = float(np.nanmean(rr.values["Cai"]))
    # type a shorter Ca window: the CaTD changes, the APD does not
    apd0 = float(np.nanmean(rr.values["APD"]))
    sp0, sp1 = win.win_spins["Ca"]
    sp1.setValue(ca0 + 0.55 * (ca1 - ca0))
    app.processEvents()
    assert rr.custom_windows[0]["Ca"][1] == round(ca0 + 0.55 * (ca1 - ca0))
    assert float(np.nanmean(rr.values["APD"])) == apd0
    print("Cai auto", round(cai0, 1), "-> edited", round(float(np.nanmean(rr.values["Cai"])), 1))
    # drag the Vm start line
    ax_vm = [a for a, v in win._edit_axes.items() if v[0] == "Vm"][0]
    l0 = win._edit_axes[ax_vm][1]
    x0 = l0.get_xdata()[0]
    px = ax_vm.transData.transform((x0, 0))[0]
    win._on_edit_press(Ev(ax_vm, x0, 0.5, px=px))
    assert win._edit_drag == ("Vm", "start")
    win._on_edit_motion(Ev(ax_vm, x0 + 6, 0.5, px=px + 10))
    win._on_edit_release(Ev(ax_vm, x0 + 6, 0.5, px=px + 10))
    assert abs(rr.custom_windows[0]["Vm"][0] - round(x0 + 6)) <= 1
    win._reset_window("Vm")
    win._reset_window("Ca")
    assert not rr.custom_windows
    assert abs(float(np.nanmean(rr.values["Cai"])) - cai0) < 1e-9
    # step to the next paced beat
    old = list(rr.pick.chosen)
    win._step_beat(+1)
    rr = win.results["001"].rois["R"]
    assert rr.pick.status == "manual" and rr.pick.chosen != old
    # round trip: fine-tune in the manual window, then back
    from omap import gui
    manual = gui.MainWindow()
    manual.show()
    calls = {}

    def manual_for_auto(path, mask, shape, ranges, beat_ms, label, on_return):
        calls["ranges"] = ranges
        if manual.session is None:            # the synthetic recording
            manual.rsh_path = path
            manual._after_load(au.load_session(path, win.settings))
        manual.open_for_auto(path, mask, shape, ranges, beat_ms, label, on_return)
    win._open_manual_for = manual_for_auto
    win._select("001", "R")
    app.processEvents()
    rr = win.results["001"].rois["R"]
    win._to_manual()
    _wait(app, lambda: manual.time_ranges)
    assert manual.roi_mask is not None and manual.roi_mask.sum() == rr.n_pixels
    v0, v1 = manual.time_ranges["Vm"]
    assert (v0, v1) == tuple(calls["ranges"]["Vm"])
    assert not manual._auto_banner.isHidden()
    manual.time_ranges["Vm"] = (v0 + 2, v1 - 3)       # the user's adjustment
    manual._finish_auto_link(True)
    rr = win.results["001"].rois["R"]
    assert rr.windows[0]["Vm"] == (v0 + 2, v1 - 3), rr.windows[0]
    assert manual._auto_banner.isHidden()
    # landmarks moved on the manual Calcium tab come back as hand-set values
    win.param_checks["CaTTP"].setChecked(True)
    win._to_manual()
    _wait(app, lambda: manual._auto_link and not manual._auto_link["pending"])
    manual._analyse_calcium()
    t, tr, p = manual._ca_result
    ttp0 = p.ttp_ms
    manual._marks_manual["Ca"] = {"peak": p.peak_ms + 6.0}   # drag the peak
    manual._recompute_kinetics("Ca")
    ttp1 = manual._ca_result[2].ttp_ms
    assert abs(ttp1 - ttp0) > 1, (ttp0, ttp1)
    manual._finish_auto_link(True)
    rr = win.results["001"].rois["R"]
    assert abs(rr.overrides["CaTTP"] - ttp1) < 1e-9, rr.overrides
    assert abs(float(rr.values["CaTTP"][0]) - ttp1) < 1e-9
    print("landmark round trip: CaTTP", round(ttp0, 1), "->", round(ttp1, 1),
          "overrides", {k: round(v, 1) for k, v in rr.overrides.items()})
    win._reset_window("Ca")                           # 恢復自動 clears it
    assert "CaTTP" not in win.results["001"].rois["R"].overrides
    win._to_manual()
    _wait(app, lambda: manual._auto_link and not manual._auto_link["pending"])
    manual._finish_auto_link(False)                   # back without applying
    print("manual round trip OK", (v0, v1), "->", (v0 + 2, v1 - 3))
    _wait(app, lambda: not manual._workers)
    manual.close()

    import openpyxl
    out_qc = os.path.join(tmp, "qc.xlsx")
    sp1.setValue(rr.windows[0]["Ca"][0] + 40)
    au.write_summary(out_qc, win.log, win.results, ["R", "L"], win._selected_params())
    qc = openpyxl.load_workbook(out_qc)["QC"]
    assert any("量測窗手動調整" in str(r[13]) for r in qc.iter_rows(min_row=2, values_only=True))

    out = os.path.join(tmp, "summary.xlsx")
    win.ed_summary.setText(out)
    win._write()
    _wait(app, lambda: win._written)
    import openpyxl
    wb = openpyxl.load_workbook(out)
    print(wb.sheetnames)
    assert wb.sheetnames[0] == "ALL" and wb.sheetnames[-1] == "QC"
    hdr = [c.value for c in wb["ALL"][1]]
    print(hdr[:12])
    assert "R150AT" in hdr and "L130APD" in hdr and "R150Caia" in hdr
    assert "After apamin" in hdr

    if hfd_path:                              # append into an existing workbook
        dst = os.path.join(tmp, "HFD.xlsx")
        shutil.copy(hfd_path, dst)
        before = openpyxl.load_workbook(dst).sheetnames
        info = au.write_summary(dst, win.log, win.results,
                                ["R", "L"], win._selected_params())
        wb = openpyxl.load_workbook(dst)
        print("appended:", info, wb.sheetnames)
        assert all(s in wb.sheetnames for s in before)
        ws = wb["ALL"]
        ids = [ws.cell(row=r, column=2).value for r in range(2, ws.max_row + 1)]
        assert "20200808-3" in ids, ids
        row = ids.index("20200808-3") + 2
        hdr = [c.value for c in ws[1]]
        print("R150APD ->", ws.cell(row=row, column=hdr.index("R150APD") + 1).value)
        # writing twice replaces, never duplicates
        au.write_summary(dst, win.log, win.results, ["R", "L"],
                         win._selected_params())
        ws = openpyxl.load_workbook(dst)["ALL"]
        ids2 = [ws.cell(row=r, column=2).value for r in range(2, ws.max_row + 1)]
        assert ids2.count("20200808-3") == 1
    # a second mouse into the same workbook, then the statistics template
    log2 = au.read_experiment_log(lp)
    log2.mouse_id = "20200809-2"
    log2.mouse_info = dict(log2.mouse_info or {}, Mice="hfd-1", Gender="F")
    for e in log2.entries:
        e.selected = e.file_no in ("001", "002", "004", "017")
    results2 = {k: v for k, v in win.results.items() if k != "012"}
    au.write_summary(out, log2, results2, ["R", "L"], win._selected_params(),
                     group="hfd-1")
    from omap import template_export as te
    summary = te.read_summary(out)
    assert {m.mouse_id for m in summary.mice} == {"20200808-3", "20200809-2"}
    assert summary.rois == ["R", "L"], summary.rois
    assert set(summary.phases) == {"", "a"}
    dlg = auto_gui.TemplateDialog(summary, win, out_path=os.path.join(tmp, "t.xlsx"))
    app.processEvents()
    mp = dlg.mapping()
    assert mp.diet == {"20200808-3": "CTL", "20200809-2": "HFD"}, mp.diet
    assert mp.region == {"R": "RA", "L": "LA"}
    assert mp.treatment == {"": "Baseline", "a": "Apamin"}, mp.treatment
    assert mp.sex["20200809-2"] == "F" and mp.date["20200808-3"] == "2020-08-08"
    tpl = "/mnt/user-data/uploads/bcdbf392-OMAP_input_template.xlsx"
    tpl_out = os.path.join(tmp, "template_out.xlsx")
    rep = te.export(out, tpl_out, mp, template_path=tpl if os.path.exists(tpl)
                    else None, summary=summary)
    print("template export:", rep["sheets"], "added", rep["added_columns"])
    import zipfile
    if rep["template"]:
        with zipfile.ZipFile(tpl_out) as z:          # drop-downs survive
            assert b"x14:dataValidation" in z.read("xl/worksheets/sheet3.xml")
    wb = openpyxl.load_workbook(tpl_out, data_only=True)
    assert "說明" in wb.sheetnames and "qPCR" in wb.sheetnames
    ws = wb["Data"]
    head = [c.value for c in ws[2]]
    rows = [{h: v for h, v in zip(head, r) if v is not None}
            for r in ws.iter_rows(min_row=3, values_only=True) if r[0] is not None]
    assert len(rows) == 4, len(rows)                  # 2 mice x 2 regions
    assert {r["Region"] for r in rows} == {"RA", "LA"}
    assert {r["Diet"] for r in rows} == {"CTL", "HFD"}
    r0 = next(r for r in rows if r["Animal_ID"] == "20200808-3"
              and r["Region"] == "RA")
    all_ws = openpyxl.load_workbook(out)["ALL"]
    ah = [c.value for c in all_ws[1]]
    arow = next(r for r in all_ws.iter_rows(min_row=2, values_only=True)
                if r[1] == "20200808-3")
    assert abs(r0["APD80_Baseline_150"]
               - arow[ah.index("R150APD")]) < 0.01     # same ROI mean
    assert abs(r0["CaTD80_Apamin_150"] - arow[ah.index("R150Caia")]) < 0.01
    het = wb["APD_Heterogeneity"]
    hh = [c.value for c in het[2]]
    hrows = [{h: v for h, v in zip(hh, r) if v is not None}
             for r in het.iter_rows(min_row=3, values_only=True) if r[0]]
    assert len(hrows) == 4
    msheet = openpyxl.load_workbook(out)["20200808-3"]
    mh = [c.value for c in msheet[1]]
    ci = mh.index("R150APD") + 1
    px = [c[0].value for c in msheet.iter_rows(min_row=2, min_col=ci, max_col=ci)]
    px = [v for v in px if isinstance(v, (int, float))]
    h0 = next(r for r in hrows if r["Animal_ID"] == "20200808-3"
              and r["Region"] == "RA")
    assert h0["APD80MaxMin_Baseline_150"] == round(max(px) - min(px), 2), (
        h0["APD80MaxMin_Baseline_150"], max(px) - min(px))
    print("heterogeneity:", {k: v for k, v in list(h0.items())[:6]})
    # appending a second export does not overwrite the first
    rep2 = te.export(out, tpl_out, mp, template_path=tpl_out, summary=summary)
    ws = openpyxl.load_workbook(tpl_out)["Data"]
    n = sum(1 for r in ws.iter_rows(min_row=3, values_only=True) if r[0])
    assert n == 8, n
    print("append ->", n, "rows,", rep2["sheets"]["Data"])
    win.close()
    home.close()
    return out


def test_automation_gui():
    here = os.path.dirname(os.path.abspath(__file__))
    log = os.path.join(here, "data", "20200808-3.xlsx")
    if not os.path.exists(log):
        import pytest
        pytest.skip("no experiment log in tests/data")
    run(log)


if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None))
