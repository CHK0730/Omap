"""
auto_gui.py -- the V5 home screen and the automated-analysis window.

Home: choose **手動分析** (the V4 interface, unchanged) or **自動化分析**.

Automated analysis, one mouse at a time, in four steps:

1. 實驗紀錄 -- open the mouse's experiment-log workbook (Mice + dOMAP sheets);
   the recordings folder is found next to it.
2. 檔案與參數 -- tick the files to analyse (each titled by its PCL, editable),
   the phase suffixes, and the parameters (OMAP2014 set by default).
3. 圈選 ROI -- draw one or more named ROIs (default R and L) on a reference
   recording; every file of the mouse is analysed with the same ROIs.
4. 結果與匯出 -- every file is analysed in the background; the beat used in
   each file is checked against its PCL and shown for review (a different
   beat can be chosen by clicking the trace), then the mouse is written to
   the summary workbook.  "下一隻小鼠" starts again at step 1 and appends to
   the same workbook.
"""

from __future__ import annotations

import os
import re
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Polygon
from matplotlib.widgets import EllipseSelector, LassoSelector

from . import automation as au
from . import appearance
from . import template_export as te
from .traceutils import ellipse_mask, polygon_mask, image_alignment

def _add_cjk_fonts():
    """Chinese text inside the plots (titles, labels) needs a font that has
    the glyphs; matplotlib falls back along this list glyph by glyph."""
    import matplotlib
    cjk = ["PingFang TC", "PingFang SC", "Heiti TC", "Hiragino Sans",
           "Arial Unicode MS", "Microsoft JhengHei", "Noto Sans CJK TC",
           "Noto Sans CJK JP"]
    cur = list(matplotlib.rcParams.get("font.sans-serif", []))
    matplotlib.rcParams["font.sans-serif"] = cur + [f for f in cjk if f not in cur]
    matplotlib.rcParams["axes.unicode_minus"] = False


_add_cjk_fonts()

SETTINGS_ORG = "OMap-Mac"
SETTINGS_APP = "OMap-Mac-V5"
ROI_COLORS = ["#00ff88", "#ff4fd8", "#33b5ff", "#ffb000", "#ff5c5c",
              "#b388ff", "#7CFC00", "#00e5ff"]
STATUS_COLORS = {"OK": "#34C759", "manual": "#007AFF", "no PCL": "#FF9F0A",
                 "PCL mismatch": "#FF3B30", "no beats": "#FF3B30",
                 "error": "#FF3B30", "missing": "#8E8E93",
                 "not analysed": "#8E8E93"}
VM_COLOR = "#ffd400"
CA_COLOR = "#e8e8e8"


def _settings():
    return QtCore.QSettings(SETTINGS_ORG, SETTINGS_APP)


def _primary(btn: QtWidgets.QPushButton):
    """Filled blue pill (the stylesheet's :default look)."""
    btn.setDefault(True)
    btn.setAutoDefault(False)
    return btn


def _fit_rows(table: QtWidgets.QTableWidget, cap=6):
    """Make a small table tall enough to show its rows (up to ``cap``)."""
    n = max(1, min(table.rowCount(), cap))
    table.setMinimumHeight(0)
    h = table.horizontalHeader().height() + 2 * table.frameWidth() + 6
    for r in range(n):
        h += table.rowHeight(r) or 24
    if table.rowCount() <= cap:
        table.setFixedHeight(h + 4)
    else:
        table.setMinimumHeight(h)


def _hint(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setWordWrap(True)
    lab.setStyleSheet("color: palette(mid); font-size: 12px;")
    pal = appearance.palette()
    if pal.get("text2"):
        lab.setStyleSheet(f"color:{pal['text2']};font-size:12px;")
    return lab


def _tight(fig):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        try:
            _tight(fig)
        except Exception:
            pass


def o2014_marks(win, dt, foot=40.0, end=80.0):
    """Offsets (ms) of the 40 % rise and the 80 % recovery of one trace
    inside a window, normalised to the window's min/max (OMAP2014 rule)."""
    w = np.asarray(win, float)
    rng = np.ptp(w)
    if rng <= 0:
        return []
    nrm = (w - w.min()) / rng
    pk = int(np.argmax(nrm))
    up = np.where(nrm[:pk + 1] >= foot / 100.0)[0]
    dn = np.where(nrm[pk:] <= 1 - end / 100.0)[0]
    out = []
    if up.size:
        out.append(up[0] * dt)
    out.append(((pk + dn[0]) if dn.size else len(w) - 1) * dt)
    return out


LOG_HELP = (
    "讀取方式：第一個分頁 Mice 為小鼠資料；錄製紀錄分頁（預設 dOMAP）每列為一個"
    "檔案：檔案編號、誘發模式、PCL、Note。\n\n"
    "檔案之間沒有編號的列（例如 “apamin … injection”）會把後面的檔案歸到下一個"
    "實驗階段（欄名加上字尾，例如 a）。\n\n"
    "Note 中同一階段第一個 “no 1:1” 視為沒有 AV 1:1（心房仍可分析），"
    "第二個起視為心房無法跟上 pacing，預設不勾選。")


def _help_button(text, parent=None):
    """A small round "?" that shows ``text`` on hover and on click."""
    b = QtWidgets.QToolButton()
    b.setText("?")
    b.setFixedSize(22, 22)
    b.setToolTip(text.replace("\n\n", "\n"))
    b.setCursor(QtCore.Qt.PointingHandCursor)
    pal = appearance.palette()
    b.setStyleSheet(
        "QToolButton{border-radius:11px;font-weight:700;font-size:12px;"
        f"color:{pal.get('text2', '#8E8E93')};"
        f"border:1.5px solid {pal.get('text2', '#8E8E93')};background:transparent;}}"
        f"QToolButton:hover{{color:{pal.get('accent', '#007AFF')};"
        f"border-color:{pal.get('accent', '#007AFF')};}}")
    b.clicked.connect(lambda: QtWidgets.QMessageBox.information(
        parent, "說明", text))
    return b


def _dark_axes(ax):
    ax.set_facecolor("#111111")
    for s in ax.spines.values():
        s.set_color("#555555")
    ax.tick_params(labelsize=8)


# --------------------------------------------------------------------------- #
class _Job(QtCore.QThread):
    """Run ``fn(report)`` off the UI thread."""
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(int, str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    def _report(self, frac, msg=""):
        self.progress.emit(int(max(0.0, min(1.0, float(frac))) * 100), str(msg))
        QtCore.QThread.msleep(1)

    def run(self):
        try:
            self.done.emit(self._fn(self._report))
        except Exception:                               # pragma: no cover
            self.failed.emit(traceback.format_exc())


class _Batch(QtCore.QThread):
    """Analyse the selected files: (1) load each file, find and score its
    paced beats and keep the ROI pixels; (2) choose the beats of all files
    together (restitution); (3) measure every parameter."""
    progress = QtCore.Signal(int, str)
    file_done = QtCore.Signal(str, object)
    finished_all = QtCore.Signal(object)          # restitution problems

    def __init__(self, jobs, rois, params, settings, data_folder, log,
                 ref=None, forced=None):
        super().__init__()
        self.jobs = jobs                    # [(file_no, pcl)]
        self.rois = rois
        self.params = params
        self.settings = settings
        self.folder = data_folder
        self.log = log
        self.ref = ref                      # (file_no, session) already loaded
        self.forced = forced or {}          # file_no -> {roi: frame}
        self.results = {}
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        n = len(self.jobs)
        for i, (fno, pcl) in enumerate(self.jobs):
            if self._stop:
                break
            base = 0.85 * i / max(1, n)

            def rep(frac, msg, base=base, fno=fno):
                self.progress.emit(int(100 * (base + 0.85 * frac / max(1, n))),
                                   f"{fno}: {msg}")
                QtCore.QThread.msleep(1)

            path = au.find_recording(self.folder, fno)
            fr = au.FileResult(file_no=fno, rsh_path=path or "", pcl=pcl)
            if not path:
                fr.error = "missing"
            else:
                try:
                    if self.ref is not None and self.ref[0] == fno \
                            and self.ref[1] is not None:
                        session = self.ref[1]
                    else:
                        session = au.load_session(
                            path, self.settings,
                            progress=lambda f, m: rep(0.85 * f, f"loading · {m}"))
                    fr = au.prepare_file(session, self.rois, pcl, self.settings,
                                         forced=self.forced.get(fno),
                                         progress=lambda f, m: rep(0.85 + 0.15 * f, m))
                    fr.file_no, fr.rsh_path = fno, path
                    del session
                except Exception:
                    fr.error = traceback.format_exc(limit=3).strip().splitlines()[-1]
            self.results[fno] = fr
            self.file_done.emit(fno, fr)
        problems = []
        names = list(self.rois)
        if not self._stop and self.settings.restitution:
            self.progress.emit(86, "restitution：依 PCL 挑選所有檔案的心跳")
            problems = au.choose_restitution(self.log, self.results, names,
                                             tol_ms=self.settings.restitution_tol_ms)
        for i, (fno, fr) in enumerate(self.results.items()):
            if self._stop:
                break
            self.progress.emit(int(88 + 12 * i / max(1, len(self.results))),
                               f"{fno}: measuring")
            if not fr.error:
                try:
                    au.measure_file(fr, self.params)
                except Exception:
                    fr.error = traceback.format_exc(limit=3).strip().splitlines()[-1]
            self.file_done.emit(fno, fr)
        self.progress.emit(100, "done")
        self.finished_all.emit(problems)


class TemplateDialog(QtWidgets.QDialog):
    """Export the summary workbook into the statistics input template.

    Everything the template needs but the analysis cannot know -- which
    animal is CTL or HFD, which region a ROI is, what each phase is called
    -- is shown here, filled in with a guess, and can be corrected."""

    def __init__(self, summary: te.Summary, parent=None, template_path="",
                 out_path=""):
        super().__init__(parent)
        self.setWindowTitle("匯出統計分析範本")
        self.setMinimumSize(880, 560)
        self.summary = summary
        self.mp = te.default_mapping(summary)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        page = QtWidgets.QWidget()
        scroll.setWidget(page)
        outer.addWidget(scroll, stretch=1)
        lay = QtWidgets.QVBoxLayout(page)
        lay.setSpacing(10)

        top = QtWidgets.QGridLayout()
        self.ed_tpl = QtWidgets.QLineEdit(template_path)
        self.ed_tpl.setPlaceholderText(
            "範本檔 OMAP_input_template.xlsx（留空則自行建立相同格式的檔案）")
        b1 = QtWidgets.QPushButton("選擇…")
        b1.clicked.connect(self._choose_tpl)
        self.ed_out = QtWidgets.QLineEdit(out_path)
        b2 = QtWidgets.QPushButton("選擇…")
        b2.clicked.connect(self._choose_out)
        self.chk_append = QtWidgets.QCheckBox("接在範本既有資料的後面（不覆蓋）")
        self.chk_append.setChecked(True)
        self.chk_het = QtWidgets.QCheckBox(
            "一併填寫 APD_Heterogeneity（由 ROI 各像素的 APD80 計算 Max−Min、SD、COV）")
        self.chk_het.setChecked(True)
        self.chk_het.setToolTip("Max−Min 只取 ROI 內最大與最小的那一個像素，"
                                "對雜訊像素較敏感；SD 與 COV 用全部像素。")
        top.addWidget(QtWidgets.QLabel("範本"), 0, 0)
        top.addWidget(self.ed_tpl, 0, 1)
        top.addWidget(b1, 0, 2)
        top.addWidget(QtWidgets.QLabel("輸出"), 1, 0)
        top.addWidget(self.ed_out, 1, 1)
        top.addWidget(b2, 1, 2)
        top.addWidget(self.chk_append, 2, 1)
        top.addWidget(self.chk_het, 3, 1)
        top.setColumnStretch(1, 1)
        lay.addLayout(top)

        mbox = QtWidgets.QGroupBox("小鼠（一列 = 一隻；取消勾選即不匯出）")
        mv = QtWidgets.QVBoxLayout(mbox)
        self.MCOLS = ["匯出", "整理檔 ID", "Animal_ID", "Diet", "Date", "Sex",
                      "Age_wk", "Group"]
        self.tbl_mice = QtWidgets.QTableWidget(len(summary.mice), len(self.MCOLS))
        self.tbl_mice.setHorizontalHeaderLabels(self.MCOLS)
        self.tbl_mice.verticalHeader().setVisible(False)
        for r, m in enumerate(summary.mice):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Checked)
            self.tbl_mice.setItem(r, 0, chk)
            it = QtWidgets.QTableWidgetItem(m.mouse_id)
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            self.tbl_mice.setItem(r, 1, it)
            self.tbl_mice.setItem(r, 2, QtWidgets.QTableWidgetItem(
                self.mp.animal_id.get(m.mouse_id, m.mouse_id)))
            cb = QtWidgets.QComboBox()
            cb.addItems([""] + te.DIETS)
            cb.setCurrentText(self.mp.diet.get(m.mouse_id, ""))
            self.tbl_mice.setCellWidget(r, 3, cb)
            self.tbl_mice.setItem(r, 4, QtWidgets.QTableWidgetItem(
                self.mp.date.get(m.mouse_id, "")))
            cs = QtWidgets.QComboBox()
            cs.addItems([""] + te.SEXES)
            cs.setCurrentText(self.mp.sex.get(m.mouse_id, ""))
            self.tbl_mice.setCellWidget(r, 5, cs)
            self.tbl_mice.setItem(r, 6, QtWidgets.QTableWidgetItem(
                self.mp.age.get(m.mouse_id, "")))
            g = QtWidgets.QTableWidgetItem(m.group)
            g.setFlags(g.flags() & ~QtCore.Qt.ItemIsEditable)
            self.tbl_mice.setItem(r, 7, g)
        self.tbl_mice.resizeColumnsToContents()
        _fit_rows(self.tbl_mice, 6)
        mv.addWidget(self.tbl_mice)
        lay.addWidget(mbox)

        row = QtWidgets.QWidget()
        rl = QtWidgets.QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rbox = QtWidgets.QGroupBox("ROI → Region")
        rv = QtWidgets.QVBoxLayout(rbox)
        self.tbl_roi = QtWidgets.QTableWidget(len(summary.rois), 3)
        self.tbl_roi.setHorizontalHeaderLabels(["匯出", "ROI", "Region"])
        self.tbl_roi.verticalHeader().setVisible(False)
        for r, roi in enumerate(summary.rois):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Checked)
            self.tbl_roi.setItem(r, 0, chk)
            it = QtWidgets.QTableWidgetItem(roi)
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            self.tbl_roi.setItem(r, 1, it)
            cb = QtWidgets.QComboBox()
            cb.setEditable(True)
            cb.addItems(te.REGIONS)
            cb.setCurrentText(self.mp.region.get(roi, ""))
            self.tbl_roi.setCellWidget(r, 2, cb)
        self.tbl_roi.resizeColumnsToContents()
        _fit_rows(self.tbl_roi)
        rv.addWidget(self.tbl_roi)
        rv.addStretch(1)
        rl.addWidget(rbox)

        pbox = QtWidgets.QGroupBox("實驗階段 → 處理名稱（欄名 <指標>_<處理>_<PCL>）")
        pv = QtWidgets.QVBoxLayout(pbox)
        self.tbl_phase = QtWidgets.QTableWidget(len(summary.phases), 2)
        self.tbl_phase.setHorizontalHeaderLabels(["階段", "處理名稱"])
        self.tbl_phase.verticalHeader().setVisible(False)
        self._sufs = sorted(summary.phases, key=lambda x: (x != "", x))
        for r, suf in enumerate(self._sufs):
            lab = summary.phases.get(suf) or ("Baseline" if not suf else suf)
            it = QtWidgets.QTableWidgetItem(f"{lab}（欄名字尾 {suf or '—'}）")
            it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
            self.tbl_phase.setItem(r, 0, it)
            self.tbl_phase.setItem(r, 1, QtWidgets.QTableWidgetItem(
                self.mp.treatment.get(suf, te.treatment_name(suf, lab))))
        self.tbl_phase.resizeColumnsToContents()
        self.tbl_phase.horizontalHeader().setStretchLastSection(True)
        _fit_rows(self.tbl_phase)
        pv.addWidget(self.tbl_phase)
        cbox = QtWidgets.QGroupBox("PCL")
        cv = QtWidgets.QHBoxLayout(cbox)
        self.pcl_checks = {}
        for p in summary.pcls:
            cb = QtWidgets.QCheckBox(au.fmt_num(p))
            cb.setChecked(p in self.mp.pcls)
            self.pcl_checks[p] = cb
            cv.addWidget(cb)
        cv.addStretch(1)
        pv.addWidget(cbox)
        rl.addWidget(pbox)
        lay.addWidget(row)
        lay.addStretch(1)

        note = _hint(
            "只會填寫 Data 與 APD_Heterogeneity：APD80／CaTD80 取自整理檔的 ROI 平均值。"
            "AF、Alternans_CV、AA_Induction、PatchClamp_IV、qPCR 這些分頁不屬於光學"
            "映射的自動分析，請自行填寫。")
        lay.addWidget(note)
        bb = QtWidgets.QDialogButtonBox()
        self.btn_ok = bb.addButton("匯出", QtWidgets.QDialogButtonBox.AcceptRole)
        _primary(self.btn_ok)
        bb.addButton("取消", QtWidgets.QDialogButtonBox.RejectRole)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        bar = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bar)
        bl.setContentsMargins(12, 6, 12, 10)
        bl.addWidget(bb)
        outer.addWidget(bar)

    def _choose_tpl(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "選擇範本檔", os.path.dirname(self.ed_tpl.text()),
            "Excel (*.xlsx *.xlsm)")
        if path:
            self.ed_tpl.setText(path)

    def _choose_out(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "輸出檔", self.ed_out.text(), "Excel (*.xlsx)",
            options=QtWidgets.QFileDialog.DontConfirmOverwrite)
        if path:
            self.ed_out.setText(path if path.lower().endswith(".xlsx")
                                else path + ".xlsx")

    def mapping(self) -> te.Mapping:
        mp = self.mp
        mp.mice, mp.rois = [], []
        for r, m in enumerate(self.summary.mice):
            if self.tbl_mice.item(r, 0).checkState() != QtCore.Qt.Checked:
                continue
            mp.mice.append(m.mouse_id)
            mp.animal_id[m.mouse_id] = (self.tbl_mice.item(r, 2).text().strip()
                                        or m.mouse_id)
            mp.diet[m.mouse_id] = self.tbl_mice.cellWidget(r, 3).currentText()
            mp.date[m.mouse_id] = self.tbl_mice.item(r, 4).text().strip()
            mp.sex[m.mouse_id] = self.tbl_mice.cellWidget(r, 5).currentText()
            mp.age[m.mouse_id] = self.tbl_mice.item(r, 6).text().strip()
        for r, roi in enumerate(self.summary.rois):
            if self.tbl_roi.item(r, 0).checkState() == QtCore.Qt.Checked:
                mp.rois.append(roi)
                mp.region[roi] = self.tbl_roi.cellWidget(r, 2).currentText().strip()
        for r, suf in enumerate(self._sufs):
            mp.treatment[suf] = self.tbl_phase.item(r, 1).text().strip() \
                or te.treatment_name(suf, self.summary.phases.get(suf, ""))
        mp.pcls = [p for p, cb in self.pcl_checks.items() if cb.isChecked()]
        mp.heterogeneity = self.chk_het.isChecked()
        mp.append = self.chk_append.isChecked()
        return mp

    def _accept(self):
        mp = self.mapping()
        bad = [t for t in set(mp.treatment.values())
               if not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", t)]
        msg = ""
        if not mp.mice or not mp.rois or not mp.pcls:
            msg = "請至少選擇一隻小鼠、一個 ROI 與一個 PCL。"
        elif bad:
            msg = ("處理名稱只能用英文字母與數字，且必須以字母開頭（不可有底線或"
                   "空格）：" + "、".join(bad))
        elif not self.ed_out.text().strip():
            msg = "請選擇輸出檔。"
        elif len({mp.region.get(r) for r in mp.rois}) < len(mp.rois):
            msg = "每個 ROI 的 Region 必須不同（同一隻小鼠的同一個 Region 只能有一列）。"
        elif any(not mp.region.get(r) for r in mp.rois):
            msg = "請為每個 ROI 指定 Region。"
        if msg:
            QtWidgets.QMessageBox.warning(self, "請先修正", msg)
            return
        self.accept()


# --------------------------------------------------------------------------- #
class HomeWindow(QtWidgets.QMainWindow):
    """Start screen: manual or automated analysis."""

    def __init__(self, open_manual, open_auto):
        super().__init__()
        self.setWindowTitle("OMap V5")
        self.resize(760, 460)
        central = QtWidgets.QWidget()
        central.setObjectName("AppCanvas")
        self.setCentralWidget(central)
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(48, 36, 48, 36)
        lay.setSpacing(18)
        t = QtWidgets.QLabel("OMap V5")
        t.setObjectName("AppTitle")
        t.setFont(appearance.title_font(t.font(), 28)
                  if appearance.qt_is_real() else t.font())
        s = QtWidgets.QLabel("Optical Mapping Analyzer — 選擇分析模式")
        s.setObjectName("AppSubtitle")
        lay.addWidget(t)
        lay.addWidget(s)
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(20)
        self.btn_manual = self._card(
            "手動分析", "Manual analysis",
            "原本的 V4 介面：開啟單一錄製檔，自行圈選 ROI、框選波形、"
            "檢視 Maps / Calcium / APD 分頁並匯出。", open_manual)
        self.btn_manual = self.btn_manual
        self.btn_auto = self._card(
            "自動化分析", "Automated analysis",
            "讀入實驗紀錄 Excel（Mice + dOMAP），選擇檔案與參數，"
            "圈選 ROI 後自動分析每個檔案（確認波形符合 PCL），"
            "整理成每隻小鼠一個分頁的整理檔。", open_auto, primary=True)
        row.addWidget(self.btn_manual)
        row.addWidget(self.btn_auto)
        lay.addLayout(row, stretch=1)
        lay.addWidget(_hint("兩種模式可隨時從選單「OMap ▸ 回首頁」(⌘⇧H) 切換，"
                            "各自的進度會保留。"))

    @staticmethod
    def _icon(kind, size=72):
        """A small drawn icon: manual = an action potential under a
        crosshair; automated = three stacked traces and a play mark."""
        dpr = 2.0
        pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QtCore.Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#2C2C2E"))
        p.drawRoundedRect(QtCore.QRectF(0, 0, size, size), 16, 16)

        def ap(x0, y0, w, h, color, width=2.4):
            path = QtGui.QPainterPath()
            path.moveTo(x0, y0)
            path.lineTo(x0 + 0.18 * w, y0)
            path.lineTo(x0 + 0.26 * w, y0 - h)
            path.cubicTo(x0 + 0.40 * w, y0 - h, x0 + 0.50 * w, y0 - 0.15 * h,
                         x0 + 0.75 * w, y0)
            path.lineTo(x0 + w, y0)
            pen = QtGui.QPen(QtGui.QColor(color), width)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            pen.setJoinStyle(QtCore.Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawPath(path)

        if kind == "manual":
            ap(10, 52, size - 20, 30, "#FFD400", 3.0)
            pen = QtGui.QPen(QtGui.QColor("#FFFFFF"), 2.4)
            pen.setCapStyle(QtCore.Qt.RoundCap)
            p.setPen(pen)
            cx, cy = 0.62 * size, 0.38 * size
            p.drawLine(QtCore.QPointF(cx - 9, cy), QtCore.QPointF(cx + 9, cy))
            p.drawLine(QtCore.QPointF(cx, cy - 9), QtCore.QPointF(cx, cy + 9))
        else:
            for i, col in enumerate(("#FFD400", "#FFD400", "#E8E8E8")):
                ap(9, 24 + i * 15, size - 34, 11, col, 2.2)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor("#007AFF"))
            tri = QtGui.QPolygonF([QtCore.QPointF(size - 22, 0.34 * size),
                                   QtCore.QPointF(size - 22, 0.66 * size),
                                   QtCore.QPointF(size - 8, 0.50 * size)])
            p.drawPolygon(tri)
        p.end()
        lab = QtWidgets.QLabel()
        lab.setPixmap(pm)
        lab.setFixedSize(size, size)
        lab.setStyleSheet("background: transparent;")
        return lab

    @classmethod
    def _card(cls, title, sub, text, slot, primary=False):
        """A rounded card: icon, title, and an open button."""
        pal = appearance.palette()
        card = QtWidgets.QFrame()
        card.setObjectName("HomeCard")
        card.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        card.setStyleSheet(
            "QFrame#HomeCard{background:%s;border-radius:20px;"
            "border:1px solid %s;}" % (pal.get("card", pal.get("card_bg", "#FFFFFF")),
                                        pal.get("separator", "#E5E5EA")))
        card.setMinimumSize(260, 220)
        card.setToolTip(text)
        lay = QtWidgets.QVBoxLayout(card)
        lay.setContentsMargins(24, 24, 24, 20)
        lay.setSpacing(8)
        lay.addWidget(cls._icon("manual" if not primary else "auto"))
        a = QtWidgets.QLabel(title)
        a.setStyleSheet("font-size:26px;font-weight:700;background:transparent;")
        c = QtWidgets.QLabel(sub)
        c.setStyleSheet(f"color:{pal.get('text2', '#6E6E73')};font-size:13px;"
                        "background:transparent;")
        lay.addWidget(a)
        lay.addWidget(c)
        lay.addStretch(1)
        btn = QtWidgets.QPushButton("開啟 ›")
        if primary:
            _primary(btn)
        btn.clicked.connect(slot)
        lay.addWidget(btn, alignment=QtCore.Qt.AlignRight)
        card.button = btn
        return card


# --------------------------------------------------------------------------- #
class AutoWindow(QtWidgets.QMainWindow):
    STEPS = ["1  實驗紀錄", "2  檔案與參數", "3  圈選 ROI", "4  結果與匯出"]

    def __init__(self, go_home=None, open_manual_for=None):
        super().__init__()
        self._go_home = go_home
        self._open_manual_for = open_manual_for
        self.setWindowTitle("OMap V5 — 自動化分析")
        self.setMinimumSize(900, 560)
        self._size_to_screen(1440, 900)
        self.log: au.ExperimentLog | None = None
        self.data_folder = ""
        self.settings = au.AutoSettings()
        self.ref_session = None
        self.ref_file = None
        self.rois = []              # [{"name", "shape", "mask"}]
        self.results = {}           # file_no -> FileResult
        self.forced = {}            # file_no -> {roi: frame}
        self._jobs = []
        self._batch = None
        self._written = False
        self._img_axes = {}
        self._roi_selectors = []
        self._review_pick = None
        self._build()
        self._restore_settings()
        self._goto(0)

    # ------------------------------------------------------------ chrome --
    def _size_to_screen(self, w, h):
        try:
            av = QtWidgets.QApplication.primaryScreen().availableGeometry()
            w, h = min(w, av.width() - 40), min(h, av.height() - 60)
            self.resize(w, h)
            self.move(av.x() + (av.width() - w) // 2,
                      av.y() + (av.height() - h) // 2)
        except Exception:
            self.resize(w, h)

    def _build(self):
        central = QtWidgets.QWidget()
        central.setObjectName("AppCanvas")
        self.setCentralWidget(central)
        page = QtWidgets.QVBoxLayout(central)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)

        nav = QtWidgets.QWidget()
        nav.setObjectName("NavBar")
        nav.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        nl = QtWidgets.QHBoxLayout(nav)
        nl.setContentsMargins(20, 10, 20, 10)
        self.btn_home = QtWidgets.QPushButton("⌂ 首頁")
        self.btn_home.clicked.connect(self._home)
        nl.addWidget(self.btn_home)
        tbox = QtWidgets.QVBoxLayout()
        tbox.setSpacing(0)
        t = QtWidgets.QLabel("自動化分析")
        t.setObjectName("AppTitle")
        self.lbl_mouse = QtWidgets.QLabel("尚未載入實驗紀錄")
        self.lbl_mouse.setObjectName("AppSubtitle")
        tbox.addWidget(t)
        tbox.addWidget(self.lbl_mouse)
        nl.addSpacing(12)
        nl.addLayout(tbox)
        nl.addStretch(1)
        self.step_labels = []
        for s in self.STEPS:
            lab = QtWidgets.QLabel(s)
            lab.setContentsMargins(10, 4, 10, 4)
            self.step_labels.append(lab)
            nl.addWidget(lab)
        page.addWidget(nav)

        self.stack = QtWidgets.QStackedWidget()
        page.addWidget(self.stack, stretch=1)
        # each page scrolls rather than forcing the window taller than a
        # laptop screen (the stack is as tall as its tallest page)
        for build in (self._build_page_log, self._build_page_files):
            sc = QtWidgets.QScrollArea()
            sc.setWidgetResizable(True)
            sc.setFrameShape(QtWidgets.QFrame.NoFrame)
            sc.setWidget(build())
            self.stack.addWidget(sc)
        # the ROI and results pages fit a 13-inch screen; their plots shrink
        # with the window instead of scrolling
        self.stack.addWidget(self._build_page_roi())
        self.stack.addWidget(self._build_page_results())

        bottom = QtWidgets.QWidget()
        bl = QtWidgets.QHBoxLayout(bottom)
        bl.setContentsMargins(20, 8, 20, 12)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setFixedWidth(260)
        self.progress.setVisible(False)
        self.lbl_busy = QtWidgets.QLabel("")
        self.btn_back = QtWidgets.QPushButton("‹ 上一步")
        self.btn_next = _primary(QtWidgets.QPushButton("下一步 ›"))
        self.btn_back.clicked.connect(lambda: self._goto(self.stack.currentIndex() - 1))
        self.btn_next.clicked.connect(self._next)
        bl.addWidget(self.progress)
        bl.addWidget(self.lbl_busy, stretch=1)
        bl.addWidget(self.btn_back)
        bl.addWidget(self.btn_next)
        page.addWidget(bottom)

        menu = self.menuBar().addMenu("OMap")
        act = QtGui.QAction("回首頁", self)
        act.setShortcut(QtGui.QKeySequence("Ctrl+Shift+H"))
        act.triggered.connect(self._home)
        menu.addAction(act)
        self.statusBar().showMessage("Ready.")

    def _home(self):
        if self._go_home:
            self._go_home()

    def _goto(self, idx):
        idx = max(0, min(self.stack.count() - 1, idx))
        if idx == 2 and not self._enter_roi_page():
            return
        self.stack.setCurrentIndex(idx)
        if idx in (2, 3):
            QtCore.QTimer.singleShot(0, lambda i=idx: self._default_sizes(i))
        pal = appearance.palette()
        acc = pal.get("accent", "#007AFF")
        for i, lab in enumerate(self.step_labels):
            if i == idx:
                lab.setStyleSheet(f"background:{acc};color:white;border-radius:10px;"
                                  "font-weight:600;")
            else:
                lab.setStyleSheet(f"color:{pal.get('text2', '#888')};")
        self.btn_back.setEnabled(idx > 0 and not self._busy())
        self.btn_next.setVisible(idx < 3)
        self.btn_next.setText("開始分析 ›" if idx == 2 else "下一步 ›")
        self._update_next()

    def _busy(self):
        return self._batch is not None and self._batch.isRunning()

    def _default_sizes(self, idx):
        """Default proportions: ROI page images / waveforms about 45 / 55;
        results page table about 31 % of the width, the per-PCL overview
        about 20 % of the height above the editor."""
        if idx == 2 and not getattr(self, "_roi_layout_done", False):
            h = max(1, self._roi_split.height())
            self._roi_split.setSizes([int(h * 0.42), int(h * 0.58)])
            self._roi_layout_done = True
        if idx == 3:
            if not self._res_layout_done:
                h = max(1, self._res_vsplit.height())
                self._res_vsplit.setSizes([int(h * 0.22), int(h * 0.78)])
                self._res_layout_done = True
            self._fit_table_width()

    def _fit_table_width(self):
        """Left column exactly as wide as the results table needs, so every
        column is visible at once without scrolling sideways."""
        t = self.tbl_res
        if t.columnCount() == 0:
            return
        t.resizeColumnsToContents()
        need = sum(t.columnWidth(c) for c in range(t.columnCount()))
        need += 2 * t.frameWidth() + 10
        sb = t.verticalScrollBar()
        if t.rowCount() and sb.maximum() > 0 or t.rowCount() > 12:
            need += sb.sizeHint().width()
        lay = t.parentWidget().layout()
        if lay is not None:
            m = lay.contentsMargins()
            need += m.left() + m.right()
        total = self._res_hsplit.width()
        if total <= 0:
            return
        left = min(need, max(200, total - 520))   # keep room for the plots
        self._res_hsplit.setSizes([left, total - left - self._res_hsplit.handleWidth()])

    def _update_next(self):
        idx = self.stack.currentIndex()
        ok = True
        if idx == 0:
            ok = self.log is not None and any(
                au.find_recording(self.data_folder, e.file_no)
                for e in self.log.entries)
        elif idx == 1:
            ok = self.log is not None and any(e.selected for e in self.log.entries) \
                and bool(self._selected_params())
        elif idx == 2:
            ok = self.ref_session is not None and any(
                r.get("mask") is not None and r["mask"].any() for r in self.rois)
        self.btn_next.setEnabled(ok and not self._busy())

    def _next(self):
        idx = self.stack.currentIndex()
        if idx == 1:
            self._commit_file_table()
        if idx == 2:
            self._start_batch()
            return
        self._goto(idx + 1)

    def _set_busy(self, on, msg=""):
        self.progress.setVisible(on)
        if on:
            self.progress.setValue(0)
        self.lbl_busy.setText(msg)
        self.btn_back.setEnabled(not on and self.stack.currentIndex() > 0)
        self._update_next()

    def _run(self, fn, done, msg):
        self._set_busy(True, msg)
        job = _Job(fn)
        self._jobs.append(job)

        def fin(cb, arg):
            if job in self._jobs:
                self._jobs.remove(job)
            self._set_busy(False, "")
            cb(arg)

        job.progress.connect(lambda p, m: (self.progress.setValue(p),
                                           self.lbl_busy.setText(f"{msg} — {m}")))
        job.done.connect(lambda r: fin(done, r))
        job.failed.connect(lambda tb: fin(self._error, tb))
        job.start()

    def _error(self, tb):
        QtWidgets.QMessageBox.critical(self, "Error", tb)

    # ------------------------------------------------------ remembered ----
    def _restore_settings(self):
        s = _settings()
        self.summary_path = s.value("auto/summary", "", type=str)
        self.ed_summary.setText(self.summary_path)
        params = s.value("auto/params", "", type=str)
        keys = [k for k in params.split(",") if k in au.PARAM_BY_KEY] \
            if params else au.DEFAULT_PARAMS
        for k, cb in self.param_checks.items():
            cb.setChecked(k in keys)
        names = s.value("auto/rois", "R,L", type=str) or "R,L"
        self.rois = [{"name": n, "shape": None, "mask": None}
                     for n in names.split(",") if n]
        self.sp_tol.setValue(float(s.value("auto/tol", 10.0)))
        self.sp_tail.setValue(float(s.value("auto/tail", 1000.0)))
        self.sp_nbeats.setValue(int(s.value("auto/nbeats", 1)))
        self.cmb_vm.setCurrentIndex(int(s.value("auto/vm", 0)))
        self.chk_rest.setChecked(s.value("auto/restitution", True, type=bool))
        self.sp_rest_tol.setValue(float(s.value("auto/rest_tol", 1.0)))
        self.cmb_window.setCurrentIndex(int(s.value("auto/window", 0)))
        self._refresh_roi_list()

    def _save_settings(self):
        s = _settings()
        s.setValue("auto/summary", self.ed_summary.text().strip())
        s.setValue("auto/params", ",".join(self._selected_params()))
        s.setValue("auto/rois", ",".join(r["name"] for r in self.rois))
        s.setValue("auto/tol", self.sp_tol.value())
        s.setValue("auto/tail", self.sp_tail.value())
        s.setValue("auto/nbeats", self.sp_nbeats.value())
        s.setValue("auto/vm", self.cmb_vm.currentIndex())
        s.setValue("auto/restitution", self.chk_rest.isChecked())
        s.setValue("auto/rest_tol", self.sp_rest_tol.value())
        s.setValue("auto/window", self.cmb_window.currentIndex())

    def closeEvent(self, ev):                               # noqa: N802
        self._save_settings()
        if self._busy():
            self._batch.stop()
            self._batch.wait(3000)
        super().closeEvent(ev)

    # ================================================== page 1: the log ==
    def _build_page_log(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(24, 18, 24, 12)
        lay.setSpacing(12)
        box = QtWidgets.QGroupBox("實驗紀錄 Excel")
        g = QtWidgets.QGridLayout(box)
        self.btn_log = _primary(QtWidgets.QPushButton("選擇實驗紀錄…"))
        self.btn_log.clicked.connect(self._choose_log)
        self.lbl_log = QtWidgets.QLabel("—")
        self.lbl_log.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.cmb_sheet = QtWidgets.QComboBox()
        self.cmb_sheet.currentTextChanged.connect(self._sheet_changed)
        g.addWidget(self.btn_log, 0, 0)
        g.addWidget(self.lbl_log, 0, 1, 1, 3)
        g.addWidget(_help_button(LOG_HELP, self), 0, 4)
        g.addWidget(QtWidgets.QLabel("錄製紀錄分頁"), 1, 0)
        g.addWidget(self.cmb_sheet, 1, 1)
        g.setColumnStretch(3, 1)
        lay.addWidget(box)

        box2 = QtWidgets.QGroupBox("錄製檔資料夾 (.rsh / .rsd)")
        g2 = QtWidgets.QGridLayout(box2)
        self.lbl_folder = QtWidgets.QLabel("—")
        self.lbl_folder.setWordWrap(True)
        self.btn_folder = QtWidgets.QPushButton("變更…")
        self.btn_folder.clicked.connect(self._choose_folder)
        self.lbl_found = QtWidgets.QLabel("")
        g2.addWidget(self.lbl_folder, 0, 0)
        g2.addWidget(self.btn_folder, 0, 1)
        g2.addWidget(self.lbl_found, 1, 0, 1, 2)
        g2.setColumnStretch(0, 1)
        lay.addWidget(box2)

        box3 = QtWidgets.QGroupBox("小鼠資料（Mice 分頁）")
        v3 = QtWidgets.QVBoxLayout(box3)
        self.tbl_mouse = QtWidgets.QTableWidget(0, 0)
        self.tbl_mouse.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl_mouse.setMaximumHeight(90)
        self.tbl_mouse.verticalHeader().setVisible(False)
        v3.addWidget(self.tbl_mouse)
        lay.addWidget(box3)
        lay.addStretch(1)
        return w

    def _choose_log(self):
        start = _settings().value("auto/logdir", "", type=str)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "選擇實驗紀錄 Excel", start, "Excel (*.xlsx *.xlsm)")
        if not path:
            return
        _settings().setValue("auto/logdir", os.path.dirname(path))
        self._load_log(path)

    def _load_log(self, path, sheet=None):
        try:
            cands = au.log_sheet_candidates(path)
            log = au.read_experiment_log(path, sheet)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "無法讀取實驗紀錄", str(exc))
            return
        self._reset_mouse()
        self.log = log
        self.lbl_log.setText(path)
        self.cmb_sheet.blockSignals(True)
        self.cmb_sheet.clear()
        self.cmb_sheet.addItems(cands)
        self.cmb_sheet.setCurrentText(log.sheet)
        self.cmb_sheet.blockSignals(False)
        if path != getattr(self, "_log_path", None):
            # a new mouse: its recordings are next to its own log
            self.data_folder = au.guess_data_folder(path)
        self._log_path = path
        self._refresh_folder()
        info = log.mouse_info
        keys = [k for k in info if k]
        self.tbl_mouse.setColumnCount(len(keys))
        self.tbl_mouse.setRowCount(1)
        self.tbl_mouse.setHorizontalHeaderLabels(keys)
        for c, k in enumerate(keys):
            self.tbl_mouse.setItem(0, c, QtWidgets.QTableWidgetItem(str(info[k])))
        self.tbl_mouse.resizeColumnsToContents()
        n_sel = sum(e.selected for e in log.entries)
        self.lbl_mouse.setText(
            f"{log.mouse_id}  ·  {log.group or '—'}  ·  {len(log.entries)} 個檔案"
            f"（預設勾選 {n_sel}）  ·  {len(log.phases)} 個階段")
        self.ed_group.setText(log.group)
        self._fill_file_table()
        self._update_next()

    def _sheet_changed(self, name):
        if self.log and name and name != self.log.sheet:
            self._load_log(self.log.path, name)

    def _choose_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "選擇錄製檔資料夾", self.data_folder or "")
        if path:
            self.data_folder = path
            self._refresh_folder()
            self._fill_file_table()

    def _refresh_folder(self):
        self.lbl_folder.setText(self.data_folder or "—")
        if self.log:
            n = sum(1 for e in self.log.entries
                    if au.find_recording(self.data_folder, e.file_no))
            self.lbl_found.setText(
                f"找到 {n} / {len(self.log.entries)} 個紀錄中的錄製檔")
        self._update_next()

    def _reset_mouse(self):
        """Forget everything that belongs to the previous mouse."""
        self.results = {}
        self.forced = {}
        self.ref_session = None
        self.ref_file = None
        for r in self.rois:
            r["shape"], r["mask"] = None, None
        self._written = False
        self.tbl_res.setRowCount(0) if hasattr(self, "tbl_res") else None

    # ======================================== page 2: files + parameters ==
    FILE_COLS = ["分析", "檔案", "階段", "誘發模式", "PCL (ms)", "標題 (欄名)",
                 "Note", "錄製檔"]

    def _build_page_files(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(24, 18, 24, 12)
        lay.setSpacing(16)
        left = QtWidgets.QVBoxLayout()
        bar = QtWidgets.QHBoxLayout()
        for text, fn in (("勾選 S1S1", self._sel_s1s1), ("全選", self._sel_all),
                         ("全不選", self._sel_none),
                         ("標題重設為 PCL", self._reset_titles)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            bar.addWidget(b)
        bar.addStretch(1)
        left.addLayout(bar)
        self.tbl_files = QtWidgets.QTableWidget(0, len(self.FILE_COLS))
        self.tbl_files.setHorizontalHeaderLabels(self.FILE_COLS)
        self.tbl_files.verticalHeader().setVisible(False)
        self.tbl_files.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tbl_files.itemChanged.connect(lambda *_: self._update_next())
        left.addWidget(self.tbl_files, stretch=1)
        left.addWidget(_hint(
            "標題預設為 PCL，欄名 = ROI + 標題 + 參數 (+ 階段字尾)，例如 R150AT、L130APD、"
            "R100Caia。同一階段重複的 PCL 會自動編為 40、40-2、40-3，可直接修改。"))
        self.tbl_phases = QtWidgets.QTableWidget(0, 3)
        self.tbl_phases.setHorizontalHeaderLabels(["實驗階段", "欄名字尾", "ALL 分隔欄"])
        self.tbl_phases.verticalHeader().setVisible(False)
        self.tbl_phases.setMaximumHeight(120)
        self.tbl_phases.horizontalHeader().setStretchLastSection(True)
        left.addWidget(self.tbl_phases)
        lay.addLayout(left, stretch=3)

        right = QtWidgets.QVBoxLayout()
        pbox = QtWidgets.QGroupBox("分析參數")
        pv = QtWidgets.QVBoxLayout(pbox)
        pv.addWidget(_hint("預設為 OMAP2014 整理檔的參數（AT、APD80、CaTD80），"
                           "其他參數可另外勾選。"))
        self.param_checks = {}
        pg = QtWidgets.QGridLayout()
        pg.setHorizontalSpacing(10)
        pg.setVerticalSpacing(2)
        for i, p in enumerate(au.PARAMS):
            short = p.label.split(" – ")[0] if " – " in p.label else p.label
            cb = QtWidgets.QCheckBox(short if i >= 3 else p.label)
            cb.setToolTip(p.label)
            cb.setChecked(p.default)
            cb.toggled.connect(lambda *_: self._update_next())
            self.param_checks[p.key] = cb
            if i < 3:                     # the 2014 set, full width
                pg.addWidget(cb, i, 0, 1, 2)
            else:
                k = i - 3
                pg.addWidget(cb, 3 + k // 2, k % 2)
        pv.addLayout(pg)
        b = QtWidgets.QPushButton("恢復 2014 預設")
        b.clicked.connect(lambda: [cb.setChecked(k in au.DEFAULT_PARAMS)
                                   for k, cb in self.param_checks.items()])
        pv.addWidget(b)
        right.addWidget(pbox)

        sbox = QtWidgets.QGroupBox("波形選擇")
        sf = QtWidgets.QFormLayout(sbox)
        self.sp_tol = QtWidgets.QDoubleSpinBox()
        self.sp_tol.setRange(2, 30)
        self.sp_tol.setSuffix(" %")
        self.sp_tol.setValue(10)
        self.sp_tail = QtWidgets.QDoubleSpinBox()
        self.sp_tail.setRange(0, 3000)
        self.sp_tail.setSingleStep(100)
        self.sp_tail.setSuffix(" ms")
        self.sp_tail.setValue(1000)
        self.sp_nbeats = QtWidgets.QSpinBox()
        self.sp_nbeats.setRange(1, 10)
        self.cmb_vm = QtWidgets.QComboBox()
        self.cmb_vm.addItems(["Auto", "A", "B"])
        self.chk_rest = QtWidgets.QCheckBox("依 restitution 挑選（PCL 越短，APD/CaTD 不可變長）")
        self.chk_rest.setChecked(True)
        self.sp_rest_tol = QtWidgets.QDoubleSpinBox()
        self.sp_rest_tol.setRange(0, 10)
        self.sp_rest_tol.setSingleStep(0.5)
        self.sp_rest_tol.setSuffix(" ms")
        self.sp_rest_tol.setValue(1.0)
        self.cmb_window = QtWidgets.QComboBox()
        self.cmb_window.addItems(["緊貼波形（建議）", "foot → 下一個 foot（V4）"])
        self.cmb_window.setToolTip(
            "緊貼波形：起點 = 上升前回到舒張基線（振幅 10%）再往前 5 ms；"
            "終點 = ROI 平均回復到 10% 後 10 ms，且至少到 99% 像素都過了 80% 回復點後 3 ms。\n"
            "foot → 下一個 foot：起點 = 上升前的最低點、終點 = 下一拍上升前的最低點"
            "（舊方法，舒張期平坦時範圍會很長）。\n"
            "OMAP2014 規則以窗內最小/最大值正規化，窗的範圍會影響 APD/CaTD；"
            "要與舊資料比較時請用同一種。")
        sf.addRow("量測窗", self.cmb_window)
        sf.addRow(self.chk_rest)
        sf.addRow("restitution 容許", self.sp_rest_tol)
        sf.addRow("PCL 容許誤差", self.sp_tol)
        sf.addRow("排除結尾（無 pacing）", self.sp_tail)
        sf.addRow("每檔分析心跳數", self.sp_nbeats)
        sf.addRow("Vm 相機", self.cmb_vm)
        sf.addRow(_hint("挑選的心跳與前、後一拍的間隔都必須等於 PCL（±容許誤差），"
                        "且不在最後 1 秒的無 pacing 區段。restitution：同一階段、同一 ROI "
                        "的所有檔案一起挑選，使 APD80 與 CaTD80 隨 PCL 縮短而縮短"
                        "（可容許的增加量預設 1 ms＝1 幀），其餘條件相同時取波形最典型的一拍。"
                        "做不到時會建議重新圈選 ROI。"))
        right.addWidget(sbox)
        right.addStretch(1)
        lay.addLayout(right, stretch=2)
        return w

    def _fill_file_table(self):
        if not hasattr(self, "tbl_files"):
            return
        t = self.tbl_files
        t.blockSignals(True)
        t.setRowCount(0)
        log = self.log
        if log is None:
            t.blockSignals(False)
            return
        phase_of = {p.index: p for p in log.phases}
        t.setRowCount(len(log.entries))
        for r, e in enumerate(log.entries):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsEnabled)
            chk.setCheckState(QtCore.Qt.Checked if e.selected else QtCore.Qt.Unchecked)
            t.setItem(r, 0, chk)
            path = au.find_recording(self.data_folder, e.file_no)
            ph = phase_of.get(e.phase)
            vals = [e.file_no, ph.label if ph else "", e.action,
                    au.fmt_num(e.pcl) if e.pcl else "—", e.title,
                    "; ".join(x for x in [e.note, ", ".join(e.flags)] if x),
                    os.path.basename(path) if path else "找不到"]
            for c, v in enumerate(vals, start=1):
                it = QtWidgets.QTableWidgetItem(v)
                if c != 5:
                    it.setFlags(it.flags() & ~QtCore.Qt.ItemIsEditable)
                if c == 7 and not path:
                    it.setForeground(QtGui.QColor("#FF3B30"))
                if c == 6 and "A not 1:1" in e.flags:
                    it.setForeground(QtGui.QColor("#FF9F0A"))
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        t.setColumnWidth(2, min(t.columnWidth(2), 180))
        t.blockSignals(False)
        tp = self.tbl_phases
        tp.setRowCount(len(log.phases))
        for r, p in enumerate(log.phases):
            a = QtWidgets.QTableWidgetItem(p.label)
            a.setFlags(a.flags() & ~QtCore.Qt.ItemIsEditable)
            tp.setItem(r, 0, a)
            tp.setItem(r, 1, QtWidgets.QTableWidgetItem(p.suffix))
            tp.setItem(r, 2, QtWidgets.QTableWidgetItem(p.header))
        tp.resizeColumnsToContents()
        self._update_next()

    def _commit_file_table(self):
        if not self.log:
            return
        for r, e in enumerate(self.log.entries):
            e.selected = self.tbl_files.item(r, 0).checkState() == QtCore.Qt.Checked
            e.title = (self.tbl_files.item(r, 5).text() or e.title).strip()
        for r, p in enumerate(self.log.phases):
            p.suffix = (self.tbl_phases.item(r, 1).text() or "").strip()
            p.header = (self.tbl_phases.item(r, 2).text() or "").strip()
        self.settings = self._current_settings()
        dup = {}
        for e in self.log.entries:
            if e.selected:
                key = (self.log.phases[e.phase].suffix, e.title)
                dup.setdefault(key, []).append(e.file_no)
        clash = {k: v for k, v in dup.items() if len(v) > 1}
        if clash:
            txt = "\n".join(f"標題 {k[1]}{k[0]}: 檔案 {', '.join(v)}"
                            for k, v in clash.items())
            QtWidgets.QMessageBox.warning(
                self, "標題重複", "下列檔案的欄名會重複，請修改標題：\n" + txt)
        self._save_settings()

    def _set_checks(self, pred):
        if not self.log:
            return
        for r, e in enumerate(self.log.entries):
            self.tbl_files.item(r, 0).setCheckState(
                QtCore.Qt.Checked if pred(e) else QtCore.Qt.Unchecked)

    def _sel_s1s1(self):
        self._set_checks(lambda e: au.is_s1s1(e.action) and e.pcl
                         and "A not 1:1" not in e.flags)

    def _sel_all(self):
        self._set_checks(lambda e: True)

    def _sel_none(self):
        self._set_checks(lambda e: False)

    def _reset_titles(self):
        if not self.log:
            return
        au.assign_default_titles(self.log)
        for r, e in enumerate(self.log.entries):
            self.tbl_files.item(r, 5).setText(e.title)

    def _selected_params(self):
        return [k for k, cb in getattr(self, "param_checks", {}).items()
                if cb.isChecked()]

    # ================================================== page 3: the ROI ==
    def _build_page_roi(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QHBoxLayout(w)
        lay.setContentsMargins(24, 14, 24, 8)
        lay.setSpacing(14)
        side = QtWidgets.QVBoxLayout()
        box = QtWidgets.QGroupBox("參考檔案")
        bf = QtWidgets.QVBoxLayout(box)
        self.cmb_ref = QtWidgets.QComboBox()
        self.cmb_ref.activated.connect(lambda *_: self._load_ref())
        bf.addWidget(self.cmb_ref)
        self.cmb_img = QtWidgets.QComboBox()
        self.cmb_img.addItems(["平均影像 (Raw)", "訊號振幅 (ΔF/F)"])
        self.cmb_img.currentIndexChanged.connect(lambda *_: self._draw_images())
        bf.addWidget(self.cmb_img)
        side.addWidget(box)

        rbox = QtWidgets.QGroupBox("ROI")
        rv = QtWidgets.QVBoxLayout(rbox)
        self.lst_roi = QtWidgets.QListWidget()
        self.lst_roi.currentRowChanged.connect(lambda *_: self._roi_label())
        roi_panel = appearance.glass_list(self.lst_roi, flat=True)
        roi_panel.setFixedHeight(4 * appearance.GlassListDelegate.ROW_H + 16)
        rv.addWidget(roi_panel)
        rv.addSpacing(12)
        g = QtWidgets.QGridLayout()
        self.btn_ell = QtWidgets.QPushButton("◯ 橢圓")
        self.btn_free = QtWidgets.QPushButton("✎ 自由描繪")
        for b in (self.btn_ell, self.btn_free):
            b.setCheckable(True)
        self.btn_ell.clicked.connect(lambda on: self._arm_tool("ellipse" if on else None))
        self.btn_free.clicked.connect(lambda on: self._arm_tool("lasso" if on else None))
        b_add = QtWidgets.QPushButton("＋ 新增")
        b_add.clicked.connect(self._add_roi)
        b_ren = QtWidgets.QPushButton("重新命名")
        b_ren.clicked.connect(self._rename_roi)
        b_clr = QtWidgets.QPushButton("清除圈選")
        b_clr.clicked.connect(self._clear_roi)
        b_del = QtWidgets.QPushButton("刪除")
        b_del.clicked.connect(self._delete_roi)
        g.addWidget(self.btn_ell, 0, 0)
        g.addWidget(self.btn_free, 0, 1)
        g.addWidget(b_add, 1, 0)
        g.addWidget(b_ren, 1, 1)
        g.addWidget(b_clr, 2, 0)
        g.addWidget(b_del, 2, 1)
        rv.addLayout(g)
        rbox.setToolTip("選 ROI → 按「橢圓」或「自由描繪」→ 在影像上拖曳。"
                        "沒選工具時拖曳十字游標，下方即時顯示波形。"
                        "ROI 名稱就是欄名開頭（R、L…），所有檔案使用同一組 ROI。")
        side.addWidget(rbox)
        side.addStretch(1)
        sidew = QtWidgets.QWidget()
        sidew.setLayout(side)
        sidew.setFixedWidth(260)
        lay.addWidget(sidew)

        right = QtWidgets.QVBoxLayout()
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        self.img_fig = Figure(figsize=(8, 2.0))
        self.img_canvas = FigureCanvas(self.img_fig)
        self.img_canvas.setMinimumHeight(150)
        self.img_canvas.mpl_connect("button_press_event", self._on_img_press)
        self.img_canvas.mpl_connect("motion_notify_event", self._on_img_motion)
        self.img_canvas.mpl_connect("button_release_event", self._on_img_release)
        split.addWidget(self.img_canvas)
        pv = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(pv)
        pl.setContentsMargins(0, 0, 0, 0)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("顯示範圍"))
        self.cmb_span = QtWidgets.QComboBox()
        self.cmb_span.addItems(["全部", "2000 ms", "1000 ms", "500 ms"])
        self.cmb_span.currentIndexChanged.connect(lambda *_: self._apply_span())
        bar.addWidget(self.cmb_span)
        self.sl_pos = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.sl_pos.setRange(0, 1000)
        self.sl_pos.setValue(500)
        self.sl_pos.setEnabled(False)
        self.sl_pos.valueChanged.connect(lambda *_: self._apply_span())
        bar.addWidget(self.sl_pos, stretch=1)
        self.lbl_cursors = QtWidgets.QLabel("")
        bar.addWidget(self.lbl_cursors)
        pl.addLayout(bar)
        self.prev_fig = Figure(figsize=(8, 1.8))
        self.prev_canvas = FigureCanvas(self.prev_fig)
        self.prev_canvas.setMinimumHeight(140)
        pl.addWidget(self.prev_canvas, stretch=1)
        self.lbl_prev = QtWidgets.QLabel("")
        self.lbl_prev.setWordWrap(True)
        pl.addWidget(self.lbl_prev)
        split.addWidget(pv)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        self._roi_split = split
        right.addWidget(split)
        lay.addLayout(right, stretch=1)
        self.cursors = [None, None]
        self._drag = None
        self._cursor_lines = {}
        self._live_timer = QtCore.QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(25)
        self._live_timer.timeout.connect(self._update_cursor_traces)
        return w

    def _enter_roi_page(self) -> bool:
        if not self.log:
            return False
        sel = [e for e in self.log.entries if e.selected
               and au.find_recording(self.data_folder, e.file_no)]
        if not sel:
            QtWidgets.QMessageBox.information(self, "沒有檔案",
                                              "請至少勾選一個找得到錄製檔的檔案。")
            return False
        # the ROI is drawn on the shortest PCL of this mouse: that is where
        # the transients are smallest and the tissue least likely to follow
        # the pacing, so a ROI that has a clean signal there has one in
        # every slower file too (the same ROI is used for all of them)
        paced = [e for e in sel if e.pcl]
        # a file whose note says the atrium could not follow the pacing is a
        # poor reference even when it has the shortest PCL
        cands = [e for e in paced if "A not 1:1" not in e.flags] or paced
        ref = min(cands, key=lambda e: (e.pcl, e.file_no)) if cands else sel[0]
        self.cmb_ref.blockSignals(True)
        cur = self.ref_file
        self.cmb_ref.clear()
        for e in sel:
            self.cmb_ref.addItem(
                f"{e.file_no}  ·  {e.action}  ·  PCL "
                f"{au.fmt_num(e.pcl) if e.pcl else '—'}"
                + ("　（最小 PCL）" if e is ref else ""), e.file_no)
        idx = self.cmb_ref.findData(cur) if cur else -1
        if idx < 0:
            idx = max(0, self.cmb_ref.findData(ref.file_no))
        self.cmb_ref.setCurrentIndex(idx)
        self.cmb_ref.setToolTip(
            "圈選 ROI 用的檔案，預設是這隻小鼠 PCL 最小的檔案："
            "該檔的波形最小、組織最不容易跟上 pacing，在這裡訊號清楚的 ROI，"
            "在 PCL 較長的檔案也會清楚（所有檔案共用同一組 ROI）。可自行改選。")
        self.cmb_ref.blockSignals(False)
        if self.ref_session is None or self.ref_file != self.cmb_ref.currentData():
            QtCore.QTimer.singleShot(0, self._load_ref)
        else:
            self._draw_images()
        self._refresh_roi_list()
        return True

    def _load_ref(self):
        fno = self.cmb_ref.currentData()
        if not fno:
            return
        path = au.find_recording(self.data_folder, fno)
        settings = self.settings

        def job(report):
            return au.load_session(path, settings, progress=report)

        def done(session):
            self.ref_session = session
            self.ref_file = fno
            shp = session.channels["Vm"].processed.dff.shape[1:]
            for r in self.rois:            # a different frame size drops ROIs
                if r["mask"] is not None and r["mask"].shape != shp:
                    r["shape"], r["mask"] = None, None
            self._mirror = self._detect_mirror(session)
            self._draw_images()
            self._update_next()

        self.ref_session = None
        self._run(job, done, f"載入 {os.path.basename(path)}")

    @staticmethod
    def _meta_cols(ch):
        rec = ch.recording
        w = ch.processed.dff.shape[2]
        return int(rec.metadata_cols * (w / rec.width if rec.width else 1.0))

    def _detect_mirror(self, session):
        roles = [r for r in ("Vm", "Ca") if r in session.channels]
        if len(roles) < 2:
            return False
        a = session.channels[roles[0]]
        b = session.channels[roles[1]]
        mc = a.recording.metadata_cols
        ia = a.recording.data.mean(0)[:, mc:]
        ib = b.recording.data.mean(0)[:, mc:]
        s, m = image_alignment(ia, ib)
        return bool(m > s)

    def _draw_images(self):
        fig = self.img_fig
        fig.clear()
        self._img_axes = {}
        s = self.ref_session
        if s is None:
            self.img_canvas.draw_idle()
            return
        roles = [r for r in ("Vm", "Ca") if r in s.channels]
        for i, role in enumerate(roles):
            ch = s.channels[role]
            ax = fig.add_subplot(1, len(roles), i + 1)
            mc = self._meta_cols(ch)
            if self.cmb_img.currentIndex() == 0:
                img = ch.recording.data.mean(0)
                if img.shape != ch.processed.dff.shape[1:]:
                    img = ch.processed.dff.std(0)
            else:
                img = np.asarray(ch.processed.amplitude, float)
            img = np.asarray(img, float)[:, mc:]
            lo, hi = np.nanpercentile(img, (1, 99))
            h, w = ch.processed.dff.shape[1:]
            left, right = mc - 0.5, w - 0.5
            if getattr(self, "_mirror", False) and i == len(roles) - 1:
                left, right = right, left
            ax.imshow(img, cmap="gray", vmin=lo, vmax=hi if hi > lo else lo + 1,
                      interpolation="nearest", extent=(left, right, h - 0.5, -0.5))
            ax.set_title(f"{role} ({ch.recording.name})", fontsize=9, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            self._img_axes[role] = ax
        fig.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.01,
                            wspace=0.04)
        self._fit_cursors()
        self._draw_cursor_markers()
        self._draw_roi_patches()
        self._arm_tool(self._tool if hasattr(self, "_tool") else None)
        self._draw_preview()

    def _draw_roi_patches(self):
        for ax in self._img_axes.values():
            for p in list(ax.patches):
                p.remove()
            for t in list(ax.texts):
                t.remove()
        for i, r in enumerate(self.rois):
            if r["shape"] is None:
                continue
            col = ROI_COLORS[i % len(ROI_COLORS)]
            kind, par = r["shape"]
            for ax in self._img_axes.values():
                if kind == "ellipse":
                    cy, cx, ry, rx = par
                    patch = Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False,
                                    edgecolor=col, lw=1.8)
                    tx, ty = cx, cy
                else:
                    v = np.asarray(par)
                    patch = Polygon(v, closed=True, fill=False, edgecolor=col, lw=1.8)
                    tx, ty = v[:, 0].mean(), v[:, 1].mean()
                ax.add_patch(patch)
                ax.text(tx, ty, r["name"], color=col, fontsize=11,
                        fontweight="bold", ha="center", va="center")
        self.img_canvas.draw_idle()

    def _refresh_roi_list(self):
        if not hasattr(self, "lst_roi"):
            return
        row = max(0, self.lst_roi.currentRow())
        self.lst_roi.blockSignals(True)
        self.lst_roi.clear()
        for i, r in enumerate(self.rois):
            n = int(r["mask"].sum()) if r["mask"] is not None else 0
            it = QtWidgets.QListWidgetItem(r["name"])
            it.setData(QtCore.Qt.UserRole,
                       (r["name"], f"{n} px" if n else "尚未圈選",
                        ROI_COLORS[i % len(ROI_COLORS)]))
            self.lst_roi.addItem(it)
        self.lst_roi.setCurrentRow(min(row, len(self.rois) - 1))
        self.lst_roi.blockSignals(False)
        self._update_next()

    def _current_roi(self):
        i = self.lst_roi.currentRow()
        return self.rois[i] if 0 <= i < len(self.rois) else None

    def _add_roi(self):
        used = {r["name"] for r in self.rois}
        sug = next(n for n in ["R", "L", "RA", "LA", "PV", "V"] +
                   [f"ROI{k}" for k in range(1, 99)] if n not in used)
        name, ok = QtWidgets.QInputDialog.getText(self, "新增 ROI", "名稱（欄名開頭）：",
                                                  text=sug)
        name = (name or "").strip()
        if ok and name:
            if name in used:
                QtWidgets.QMessageBox.warning(self, "名稱重複", f"已經有 {name}")
                return
            self.rois.append({"name": name, "shape": None, "mask": None})
            self._refresh_roi_list()
            self.lst_roi.setCurrentRow(len(self.rois) - 1)

    def _rename_roi(self):
        r = self._current_roi()
        if r is None:
            return
        name, ok = QtWidgets.QInputDialog.getText(self, "重新命名 ROI", "名稱：",
                                                  text=r["name"])
        name = (name or "").strip()
        if ok and name and name not in {x["name"] for x in self.rois if x is not r}:
            r["name"] = name
            self._refresh_roi_list()
            self._draw_roi_patches()

    def _clear_roi(self):
        r = self._current_roi()
        if r is not None:
            r["shape"], r["mask"] = None, None
            self._refresh_roi_list()
            self._draw_roi_patches()
            self._roi_label()

    def _delete_roi(self):
        i = self.lst_roi.currentRow()
        if 0 <= i < len(self.rois):
            del self.rois[i]
            self._refresh_roi_list()
            self._draw_roi_patches()

    def _arm_tool(self, tool):
        self._tool = tool
        self.btn_ell.setChecked(tool == "ellipse")
        self.btn_free.setChecked(tool == "lasso")
        for sel in self._roi_selectors:
            try:
                sel.set_active(False)
                sel.disconnect_events()
            except Exception:
                pass
        self._roi_selectors = []
        if tool is None or not self._img_axes:
            return
        if self._current_roi() is None:
            if self.rois:
                self.lst_roi.setCurrentRow(0)
            else:
                self._tool = None
                return
        for ax in self._img_axes.values():
            if tool == "ellipse":
                sel = EllipseSelector(ax, self._on_ellipse, useblit=False,
                                      button=[1], interactive=False,
                                      props=dict(facecolor="none",
                                                 edgecolor="#00ff88", lw=1.5))
            else:
                sel = LassoSelector(ax, self._on_lasso, button=[1], useblit=False,
                                    props=dict(color="#00ff88", linewidth=1.5))
            self._roi_selectors.append(sel)

    def _mask_shape(self):
        return self.ref_session.channels["Vm"].processed.dff.shape[1:]

    def _on_ellipse(self, a, b):
        if a.xdata is None or b.xdata is None:
            return
        x0, x1 = sorted((a.xdata, b.xdata))
        y0, y1 = sorted((a.ydata, b.ydata))
        cy, cx, ry, rx = (y0 + y1) / 2, (x0 + x1) / 2, (y1 - y0) / 2, (x1 - x0) / 2
        if rx < 0.5 or ry < 0.5:
            return
        self._set_roi(("ellipse", (cy, cx, ry, rx)),
                      ellipse_mask(self._mask_shape(), cy, cx, ry, rx))

    def _on_lasso(self, verts):
        if len(verts) < 3:
            return
        self._set_roi(("poly", [tuple(v) for v in verts]),
                      polygon_mask(self._mask_shape(), verts))

    def _set_roi(self, shape, mask):
        r = self._current_roi()
        if r is None:
            return
        r["shape"], r["mask"] = shape, mask
        QtCore.QTimer.singleShot(0, lambda: self._arm_tool(None))
        self._refresh_roi_list()
        self._draw_roi_patches()
        self._roi_label()

    def _ref_pcl(self):
        e = self.log.entry(self.ref_file) if self.log and self.ref_file else None
        return e.pcl if e else None

    # ---- cursors --------------------------------------------------------
    CURSOR_COLORS = ["#ffffff", "#ffd400"]

    def _fit_cursors(self):
        s = self.ref_session
        if s is None:
            return
        ch = s.channels["Vm"]
        h, w = ch.processed.dff.shape[1:]
        mc = self._meta_cols(ch)
        ok = all(c is not None and 0 <= c[0] < h and mc <= c[1] < w
                 for c in self.cursors)
        if not ok:
            self.cursors = [(h // 2, mc + int((w - mc) * 0.40)),
                            (h // 3, mc + int((w - mc) * 0.70))]

    def _draw_cursor_markers(self):
        self._cursor_artists = []
        for ax in self._img_axes.values():
            for ln in list(ax.lines):
                ln.remove()
            for i, c in enumerate(self.cursors):
                if c is None:
                    continue
                halo, = ax.plot(c[1], c[0], "+", color="#000000", ms=17,
                                mew=4.5, alpha=0.75)
                main, = ax.plot(c[1], c[0], "+", color=self.CURSOR_COLORS[i],
                                ms=14, mew=2)
                self._cursor_artists.append((i, halo, main))
        self.img_canvas.draw_idle()

    def _move_cursor_markers(self):
        for i, halo, main in getattr(self, "_cursor_artists", []):
            y, x = self.cursors[i]
            halo.set_data([x], [y])
            main.set_data([x], [y])
        self.img_canvas.draw_idle()

    def _img_pixel(self, ev):
        if ev.inaxes is None or ev.xdata is None or self.ref_session is None:
            return None
        if not any(ev.inaxes is ax for ax in self._img_axes.values()):
            return None
        h, w = self.ref_session.channels["Vm"].processed.dff.shape[1:]
        y = int(np.clip(round(ev.ydata), 0, h - 1))
        x = int(np.clip(round(ev.xdata), 0, w - 1))
        return y, x

    def _on_img_press(self, ev):
        if getattr(self, "_tool", None) or ev.button != 1:
            return
        px = self._img_pixel(ev)
        if px is None:
            return
        d = [np.hypot(px[0] - c[0], px[1] - c[1]) if c else np.inf
             for c in self.cursors]
        self._drag = int(np.argmin(d))
        self.cursors[self._drag] = px
        self._move_cursor_markers()

    def _on_img_motion(self, ev):
        if self._drag is None:
            return
        px = self._img_pixel(ev)
        if px is not None and px != self.cursors[self._drag]:
            self.cursors[self._drag] = px
            self._move_cursor_markers()
            if not self._live_timer.isActive():   # live, at most ~40 / s
                self._live_timer.start()

    def _on_img_release(self, ev):
        if self._drag is None:
            return
        self._drag = None
        self._update_cursor_traces()

    # ---- cursor waveforms under the images ----------------------------
    def _draw_preview(self):
        """Vm and Ca under each cursor (cursor 1 white above, cursor 2
        yellow below), as on the manual Raw & Waveform page."""
        fig = self.prev_fig
        fig.clear()
        self._prev_axes = []
        self._cursor_lines = {}
        s = self.ref_session
        if s is None:
            self.prev_canvas.draw_idle()
            return
        dt = s.channels["Vm"].processed.frame_interval_ms
        n = s.channels["Vm"].processed.dff.shape[0]
        t = np.arange(n) * dt
        axes = fig.subplots(2, 1, sharex=True)
        for ax, role in zip(axes, ("Vm", "Ca")):
            _dark_axes(ax)
            ax.set_yticks([])
            ax.set_ylim(-0.2, 2.3)
            ax.set_ylabel(role, fontsize=9)
            ch = s.channels.get(role)
            if ch is None:
                continue
            for i, c in enumerate(self.cursors):
                if c is None:
                    continue
                y = self._norm(ch.processed.dff[:, c[0], c[1]])
                ln, = ax.plot(t, y + (1.15 if i == 0 else 0.0),
                              color=self.CURSOR_COLORS[i], lw=0.7)
                self._cursor_lines[(role, i)] = ln
        axes[-1].set_xlabel("ms", fontsize=8)
        self._prev_axes = list(axes)
        _tight(fig)
        self._apply_span(draw=False)
        self.prev_canvas.draw_idle()
        self._cursor_label()
        self._roi_label()

    def _update_cursor_traces(self):
        s = self.ref_session
        if s is None:
            return
        if not self._cursor_lines:
            self._draw_preview()
            return
        for (role, i), ln in self._cursor_lines.items():
            c = self.cursors[i]
            ch = s.channels.get(role)
            if c is None or ch is None:
                continue
            ln.set_ydata(self._norm(ch.processed.dff[:, c[0], c[1]])
                         + (1.15 if i == 0 else 0.0))
        self.prev_canvas.draw_idle()
        self._cursor_label()

    def _cursor_label(self):
        self.lbl_cursors.setText("   ".join(
            f"游標{i + 1} (y {c[0]}, x {c[1]})"
            for i, c in enumerate(self.cursors) if c))

    def _roi_label(self):
        r = self._current_roi() if hasattr(self, "lst_roi") else None
        if self.ref_session is None:
            self.lbl_prev.setText("")
        elif r is None or r["mask"] is None or not r["mask"].any():
            self.lbl_prev.setText("請圈選 ROI。")
        else:
            m = r["mask"] & self.ref_session.channels["Vm"].processed.mask
            self.lbl_prev.setText(
                f"ROI {r['name']}：{int(r['mask'].sum())} px（{int(m.sum())} 在組織上）· "
                f"參考檔 {self.ref_file}。APD 用 Vm、CaTD 用 Ca 各自的起點與終點；"
                "分析後可在結果頁逐一檢查並微調。")

    def _apply_span(self, draw=True):
        axes = getattr(self, "_prev_axes", [])
        s = self.ref_session
        if not axes or s is None:
            return
        dt = s.channels["Vm"].processed.frame_interval_ms
        total = s.channels["Vm"].processed.dff.shape[0] * dt
        span = {0: None, 1: 2000.0, 2: 1000.0, 3: 500.0}[self.cmb_span.currentIndex()]
        self.sl_pos.setEnabled(span is not None)
        if span is None or span >= total:
            axes[0].set_xlim(0, total)
        else:
            lo = (total - span) * self.sl_pos.value() / 1000.0
            axes[0].set_xlim(lo, lo + span)
        if draw:
            self.prev_canvas.draw_idle()

    def _current_settings(self):
        return au.AutoSettings(tol_frac=self.sp_tol.value() / 100.0,
                               tail_ms=self.sp_tail.value(),
                               n_beats=self.sp_nbeats.value(),
                               vm_letter={1: "A", 2: "B"}.get(
                                   self.cmb_vm.currentIndex()),
                               restitution=self.chk_rest.isChecked(),
                               restitution_tol_ms=self.sp_rest_tol.value(),
                               window_mode=("foot" if self.cmb_window.currentIndex() == 1
                                            else "tight"))

    @staticmethod
    def _norm(x):
        x = np.asarray(x, float)
        lo, hi = np.nanpercentile(x, (1, 99.5))
        return (x - lo) / (hi - lo) if hi > lo else x * 0

    LEGEND = "▼灰 = 偵測到的心跳　▼綠 = 符合 PCL　▼紅 = 採用　橘／藍底 = Vm／Ca 量測窗　灰底 = 排除的結尾"

    def _plot_pick(self, ax, vm, ca, fps, pick, pcl, windows=None, title=True):
        _dark_axes(ax)
        dt = 1000.0 / fps
        t = np.arange(len(vm)) * dt
        if ca is not None:
            ax.plot(t, self._norm(ca) - 1.15, color=CA_COLOR, lw=0.7)
        ax.plot(t, self._norm(vm), color=VM_COLOR, lw=0.8)
        if np.isfinite(pick.tail_from_ms):
            ax.axvspan(pick.tail_from_ms, t[-1], color="#555555", alpha=0.35, lw=0)
        nv = self._norm(vm)
        if len(pick.peaks):
            ax.plot(pick.peaks * dt, nv[pick.peaks] + 0.06, "v", color="#888888",
                    ms=4, ls="none")
        if len(pick.candidates):
            ax.plot(pick.candidates * dt, nv[pick.candidates] + 0.06, "v",
                    color="#34C759", ms=5, ls="none")
        for i, c in enumerate(pick.chosen):
            ax.plot([c * dt], [nv[c] + 0.12], "v", color="#FF3B30", ms=9)
            if windows and i < len(windows):
                w = windows[i]
                if "Vm" in w:
                    ax.axvspan(*w["Vm"], ymin=0.5, ymax=1.0, color="#FF9F0A",
                               alpha=0.3, lw=0)
                if "Ca" in w:
                    ax.axvspan(*w["Ca"], ymin=0.0, ymax=0.5, color="#33b5ff",
                               alpha=0.3, lw=0)
        ax.set_ylim(-1.3, 1.35)
        ax.set_yticks([])
        ax.set_xlabel("ms", fontsize=8)
        if title:
            ax.set_title((f"PCL {au.fmt_num(pcl)} ms" if pcl else "no PCL")
                         + "　　" + self.LEGEND, fontsize=8, pad=3)

    # ============================================ page 4: run + results ==
    RES_COLS = ["檔案", "標題", "階段", "PCL", "ROI", "狀態", "Paced CL", "Beat (ms)"]

    def _build_page_results(self):
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.setContentsMargins(24, 12, 24, 8)
        lay.setSpacing(8)
        hs = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.tbl_res = QtWidgets.QTableWidget(0, len(self.RES_COLS))
        self.tbl_res.verticalHeader().setVisible(False)
        self.tbl_res.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.tbl_res.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.tbl_res.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.tbl_res.itemSelectionChanged.connect(self._on_row_selected)
        self.tbl_res.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        self.tbl_res.setWordWrap(False)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.addWidget(self.tbl_res, stretch=1)
        hs.addWidget(left)

        right = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        top = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(top)
        rl.setContentsMargins(8, 0, 0, 0)
        rl.setSpacing(4)
        b1 = QtWidgets.QHBoxLayout()
        b1.addWidget(QtWidgets.QLabel("每個 PCL 採用的波形　ROI"))
        self.cmb_grid_roi = QtWidgets.QComboBox()
        self.cmb_grid_roi.currentIndexChanged.connect(lambda *_: self._draw_grid())
        b1.addWidget(self.cmb_grid_roi)
        gh = _hint("標題 APD80/CaTD80 (ms)；點一格微調")
        gh.setToolTip("✗ = 無數值；紅字 = restitution 不符；橘框 = 量測窗已手動調整。"
                      "黃 = Vm、白 = Ca。")
        b1.addWidget(gh, stretch=1)
        rl.addLayout(b1)
        self.grid_fig = Figure(figsize=(8, 1.6))
        self.grid_canvas = FigureCanvas(self.grid_fig)
        self.grid_canvas.mpl_connect("button_press_event", self._on_grid_click)
        self.grid_scroll = QtWidgets.QScrollArea()
        self.grid_scroll.setWidgetResizable(True)
        self.grid_scroll.setWidget(self.grid_canvas)
        self.grid_scroll.setMinimumHeight(130)
        self.grid_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAsNeeded)
        rl.addWidget(self.grid_scroll, stretch=1)
        right.addWidget(top)
        bottom = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(bottom)
        rl.setContentsMargins(8, 4, 0, 0)
        rl.setSpacing(4)

        self.lbl_edit = QtWidgets.QLabel("選一列（或點上方一格）以檢查並微調量測窗。")
        self.lbl_edit.setWordWrap(True)
        rl.addWidget(self.lbl_edit)
        self.edit_fig = Figure(figsize=(8, 2.0))
        self.edit_canvas = FigureCanvas(self.edit_fig)
        self.edit_canvas.setMinimumHeight(190)
        self.edit_canvas.mpl_connect("button_press_event", self._on_edit_press)
        self.edit_canvas.mpl_connect("motion_notify_event", self._on_edit_motion)
        self.edit_canvas.mpl_connect("button_release_event", self._on_edit_release)
        rl.addWidget(self.edit_canvas, stretch=3)

        g = QtWidgets.QGridLayout()
        g.setHorizontalSpacing(6)
        g.setVerticalSpacing(4)
        self.btn_prev_beat = QtWidgets.QPushButton("‹ 前一拍")
        self.btn_next_beat = QtWidgets.QPushButton("下一拍 ›")
        self.btn_prev_beat.clicked.connect(lambda: self._step_beat(-1))
        self.btn_next_beat.clicked.connect(lambda: self._step_beat(+1))
        self.btn_auto_pick = QtWidgets.QPushButton("恢復自動挑選")
        self.btn_auto_pick.clicked.connect(self._undo_force)
        self.btn_rechoose = QtWidgets.QPushButton("全部重選")
        self.btn_rechoose.setToolTip("依 restitution 重新自動挑選所有檔案的心跳"
                                     "（保留手動指定的心跳）")
        self.btn_rechoose.clicked.connect(self._rechoose_all)
        self.btn_manual = QtWidgets.QPushButton("手動微調 ›")
        self.btn_manual.setToolTip(
            "在手動分析畫面開啟這個檔案：ROI 與這一拍的 Vm / Ca 量測窗會帶過去當作"
            "取樣範圍；調整後按右上角「✓ 套用」，新的起點與終點會套用到這裡。")
        self.btn_manual.clicked.connect(self._to_manual)
        g.addWidget(QtWidgets.QLabel("心跳"), 0, 0)
        g.addWidget(self.btn_prev_beat, 0, 1)
        g.addWidget(self.btn_next_beat, 0, 2)
        g.addWidget(self.btn_auto_pick, 0, 3)
        g.addWidget(self.btn_rechoose, 0, 4)
        g.addWidget(self.btn_manual, 0, 5)
        self.win_spins = {}
        for row, (role, lab) in enumerate((("Vm", "Vm (APD)"), ("Ca", "Ca (CaTD)")),
                                          start=1):
            g.addWidget(QtWidgets.QLabel(lab), row, 0)
            sp0, sp1 = QtWidgets.QDoubleSpinBox(), QtWidgets.QDoubleSpinBox()
            for sp, txt in ((sp0, "起點 "), (sp1, "終點 ")):
                sp.setDecimals(0)
                sp.setRange(0, 100000)
                sp.setSuffix(" ms")
                sp.setPrefix(txt)
                sp.setKeyboardTracking(False)
                sp.setMinimumWidth(110)
                sp.valueChanged.connect(lambda *_a, r=role: self._on_win_spin(r))
            g.addWidget(sp0, row, 1, 1, 2)
            g.addWidget(sp1, row, 3, 1, 2)
            rst = QtWidgets.QPushButton("恢復自動")
            rst.clicked.connect(lambda *_a, r=role: self._reset_window(r))
            g.addWidget(rst, row, 5)
            self.win_spins[role] = (sp0, sp1)
        self.lbl_vals = QtWidgets.QLabel("")
        self.lbl_vals.setWordWrap(True)
        g.addWidget(self.lbl_vals, 3, 0, 1, 6)
        for c in range(1, 6):
            g.setColumnStretch(c, 1)
        rl.addLayout(g)
        right.addWidget(bottom)
        right.setStretchFactor(0, 1)
        right.setStretchFactor(1, 4)
        hs.addWidget(right)
        hs.setStretchFactor(0, 0)
        hs.setStretchFactor(1, 1)
        self._res_hsplit, self._res_vsplit = hs, right
        self._res_layout_done = False
        lay.addWidget(hs, stretch=1)

        ex = QtWidgets.QGroupBox("整理檔")
        g = QtWidgets.QGridLayout(ex)
        self.ed_summary = QtWidgets.QLineEdit()
        self.ed_summary.setPlaceholderText("選擇或新建整理檔 (.xlsx)；之後的小鼠會加入同一個檔案")
        b = QtWidgets.QPushButton("選擇…")
        b.clicked.connect(self._choose_summary)
        self.ed_group = QtWidgets.QLineEdit()
        self.ed_cond = QtWidgets.QLineEdit()
        self.btn_write = _primary(QtWidgets.QPushButton("寫入整理檔"))
        self.btn_write.clicked.connect(self._write)
        self.btn_open_sum = QtWidgets.QPushButton("開啟整理檔")
        self.btn_open_sum.clicked.connect(self._open_summary)
        self.btn_nextmouse = QtWidgets.QPushButton("分析下一隻小鼠 ›")
        self.btn_nextmouse.clicked.connect(self._next_mouse)
        self.btn_template = QtWidgets.QPushButton("匯出統計範本…")
        self.btn_template.setToolTip(
            "把整理檔中所有小鼠的 APD80 / CaTD80 轉成統計分析範本"
            "（OMAP_input_template.xlsx）的 Data 與 APD_Heterogeneity 分頁。")
        self.btn_template.clicked.connect(self._export_template)
        g.setVerticalSpacing(4)
        g.addWidget(QtWidgets.QLabel("檔案"), 0, 0)
        g.addWidget(self.ed_summary, 0, 1, 1, 3)
        g.addWidget(b, 0, 4)
        g.addWidget(QtWidgets.QLabel("Group"), 1, 0)
        g.addWidget(self.ed_group, 1, 1)
        g.addWidget(QtWidgets.QLabel("Condition"), 1, 2)
        g.addWidget(self.ed_cond, 1, 3, 1, 2)
        hb = QtWidgets.QHBoxLayout()
        hb.addWidget(self.btn_open_sum)
        hb.addWidget(self.btn_template)
        hb.addWidget(self.btn_write)
        hb.addWidget(self.btn_nextmouse)
        g.addLayout(hb, 2, 0, 1, 5)
        g.setColumnStretch(1, 1)
        g.setColumnStretch(3, 1)
        ll.addWidget(ex)
        self._sel = None
        self._edit_drag = None
        self._edit_axes = {}
        self._grid_map = {}
        self._set_editor_enabled(False)
        return w

    def _start_batch(self):
        if self._busy() or not self.log:
            return
        self._commit_rois()
        sel = [e for e in self.log.entries if e.selected]
        jobs = [(e.file_no, e.pcl) for e in sel]
        rois = {r["name"]: r["mask"] for r in self.rois
                if r["mask"] is not None and r["mask"].any()}
        params = self._selected_params()
        self.results = {}
        self._written = False
        self._sel = None
        self.cmb_grid_roi.blockSignals(True)
        self.cmb_grid_roi.clear()
        self.cmb_grid_roi.addItems(self._roi_names)
        self.cmb_grid_roi.blockSignals(False)
        self._goto(3)
        self._fill_results()
        self._refresh_views()
        self._batch = _Batch(jobs, rois, params, self.settings, self.data_folder,
                             self.log, ref=(self.ref_file, self.ref_session),
                             forced=self.forced)
        self._batch.progress.connect(lambda p, m: (self.progress.setValue(p),
                                                   self.lbl_busy.setText(m)))
        self._batch.file_done.connect(self._on_file_done)
        self._batch.finished_all.connect(self._on_batch_done)
        self._set_busy(True, "分析中…")
        self.btn_write.setEnabled(False)
        self._batch.start()

    def _commit_rois(self):
        self._roi_names = [r["name"] for r in self.rois
                           if r["mask"] is not None and r["mask"].any()]

    def _on_file_done(self, fno, fr):
        self.results[fno] = fr
        self._fill_results(keep=fno)

    def _on_batch_done(self, problems):
        self._set_busy(False, "")
        self.btn_write.setEnabled(True)
        # the reference recording was consumed by the batch: drop it to free
        # memory (it is reloaded if the ROI page is opened again)
        self.ref_session = None
        n_ok = sum(1 for fr in self.results.values() for rr in fr.rois.values()
                   if rr.ok)
        n_all = sum(max(1, len(fr.rois)) for fr in self.results.values())
        self.statusBar().showMessage(f"完成：{n_ok} / {n_all} 個 (檔案 × ROI) 有數值。"
                                     "請檢查紅色、橘色列，再寫入整理檔。", 15000)
        self._fill_results()
        if self.tbl_res.rowCount() and self._sel is None:
            self.tbl_res.selectRow(0)
        else:
            self._refresh_views()
        if problems:
            QtCore.QTimer.singleShot(0, lambda: self._warn_restitution(problems))

    def _warn_restitution(self, problems):
        lines = []
        for p in problems:
            lines.append(f"ROI {p['roi']}（{p['phase']}）")
            for e1, e2, lab, a, b in p["pairs"]:
                lines.append(f"   {lab}80：PCL {au.fmt_num(e1.pcl)} → {au.fmt_num(e2.pcl)} ms"
                             f"   {a:.1f} → {b:.1f} ms（沒有縮短）")
        box = QtWidgets.QMessageBox(self)
        box.setIcon(QtWidgets.QMessageBox.Warning)
        box.setWindowTitle("APD / CaTD 沒有隨 PCL 縮短")
        box.setText("在所有符合 PCL 的心跳中，找不到能讓 APD80 與 CaTD80 隨 PCL "
                    "縮短而縮短的組合：\n\n" + "\n".join(lines) +
                    "\n\n建議重新圈選 ROI（例如避開組織邊緣、血管或另一個心房的像素）。"
                    "目前的結果是違反最少的組合，可以在表格中檢查或手動改拍。")
        redo = box.addButton("回到圈選 ROI", QtWidgets.QMessageBox.AcceptRole)
        box.addButton("保留結果", QtWidgets.QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is redo:
            self._goto(2)

    def _result_rows(self):
        rows = []
        if not self.log:
            return rows
        phase_of = {p.index: p for p in self.log.phases}
        names = getattr(self, "_roi_names", [r["name"] for r in self.rois])
        for e in self.log.entries:
            if not e.selected:
                continue
            fr = self.results.get(e.file_no)
            for roi in names:
                rows.append((e, phase_of.get(e.phase), fr,
                             fr.rois.get(roi) if fr else None, roi))
        return rows

    def _fill_results(self, keep=None):
        params = self._selected_params()
        cols = self.RES_COLS + params
        t = self.tbl_res
        cur = t.currentRow()
        t.blockSignals(True)
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        rows = self._result_rows()
        t.setRowCount(len(rows))
        for r, (e, ph, fr, rr, roi) in enumerate(rows):
            if fr is None:
                status, msg = ("等待中…" if self._busy() else "not analysed"), ""
            elif fr.error:
                status = "missing" if fr.error == "missing" else "error"
                msg = "找不到錄製檔" if fr.error == "missing" else fr.error
            elif rr is None:
                status, msg = "not analysed", ""
            else:
                status = rr.pick.status if rr.ok else ("error" if rr.error
                                                       else rr.pick.status)
                msg = rr.error or rr.pick.message
            dt = 1000.0 / fr.fps if fr else 1.0
            vals = [e.file_no, e.title, (ph.suffix or "baseline") if ph else "",
                    au.fmt_num(e.pcl) if e.pcl else "—", roi, status,
                    (f"{rr.pick.detected_cl_ms:.1f}" if rr and
                     np.isfinite(rr.pick.detected_cl_ms) else ""),
                    ", ".join(f"{c * dt:.0f}" for c in rr.pick.chosen) if rr else ""]
            for k in params:
                v = rr.values.get(k) if rr and rr.ok else None
                if v is not None and np.isfinite(v).any():
                    vals.append(f"{np.nanmean(v):.{max(1, au.PARAM_BY_KEY[k].digits)}f}")
                else:
                    vals.append("")
            tip = "; ".join(x for x in [", ".join(e.flags), msg] if x)
            alt = bool(rr is not None and rr.ok and rr.pick.alternans)
            bad_rest = bool(rr is not None and rr.restitution == "violation")
            if alt:
                vals[5] = f"{status} · alternans"
            if bad_rest:
                vals[5] = f"{vals[5]} · restitution ✗"
            if rr is not None and rr.restitution_msg:
                tip = "; ".join(x for x in [tip, rr.restitution_msg] if x)
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(v))
                if tip:
                    it.setToolTip(tip)
                if c == 5:
                    col = ("#FF3B30" if bad_rest else "#FF9F0A" if alt
                           else STATUS_COLORS.get(status))
                    if col:
                        it.setForeground(QtGui.QColor(col))
                        f = it.font()
                        f.setBold(True)
                        it.setFont(f)
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        t.blockSignals(False)
        if self.stack.currentIndex() == 3:
            QtCore.QTimer.singleShot(0, self._fit_table_width)
        if 0 <= cur < t.rowCount():
            t.blockSignals(True)
            t.selectRow(cur)
            t.blockSignals(False)

    def _selected_result(self):
        r = self.tbl_res.currentRow()
        rows = self._result_rows()
        return rows[r] if 0 <= r < len(rows) else None

    # ---- selection ------------------------------------------------------
    def _on_row_selected(self):
        sel = self._selected_result()
        if not sel:
            return
        e, ph, fr, rr, roi = sel
        self._sel = (e.file_no, roi)
        i = self.cmb_grid_roi.findText(roi)
        if i >= 0 and i != self.cmb_grid_roi.currentIndex():
            self.cmb_grid_roi.blockSignals(True)
            self.cmb_grid_roi.setCurrentIndex(i)
            self.cmb_grid_roi.blockSignals(False)
        self._draw_grid()
        self._draw_editor()

    def _select(self, fno, roi):
        for r, row in enumerate(self._result_rows()):
            if row[0].file_no == fno and row[4] == roi:
                self.tbl_res.selectRow(r)
                return

    def _sel_objects(self):
        if not self._sel or not self.log:
            return None
        fno, roi = self._sel
        fr = self.results.get(fno)
        rr = fr.rois.get(roi) if fr else None
        if rr is None:
            return None
        return self.log.entry(fno), fr, rr, roi

    def _refresh_views(self):
        self._draw_grid()
        self._draw_editor()

    # ---- overview: the chosen beat of every PCL --------------------------
    def _grid_entries(self):
        if not self.log:
            return []
        out = [e for e in self.log.entries if e.selected and e.file_no in self.results]
        return sorted(out, key=lambda e: (e.phase, -(e.pcl or -1e9) if e.pcl else 1e9,
                                          e.file_no))

    def _draw_grid(self):
        fig = self.grid_fig
        fig.clear()
        self._grid_map = {}
        roi = self.cmb_grid_roi.currentText()
        ents = self._grid_entries()
        n = len(ents)
        self.grid_canvas.setMinimumWidth(max(500, 130 * n))
        if not n or not roi:
            self.grid_canvas.draw_idle()
            return
        axes = fig.subplots(2, n, squeeze=False)
        phase_of = {p.index: p for p in self.log.phases}
        for j, e in enumerate(ents):
            fr = self.results[e.file_no]
            rr = fr.rois.get(roi)
            av, ac = axes[0][j], axes[1][j]
            for ax in (av, ac):
                _dark_axes(ax)
                ax.set_xticks([])
                ax.set_yticks([])
                self._grid_map[ax] = e.file_no
            ph = phase_of.get(e.phase)
            head = f"{e.title}{ph.suffix if ph else ''}"
            if rr is None or not rr.windows:
                av.text(0.04, 0.95, f"{head} ✗", transform=av.transAxes,
                        va="top", fontsize=7, color="#FF3B30")
                continue
            dt = 1000.0 / fr.fps
            wv, wc = rr.windows[0]["Vm"], rr.windows[0].get("Ca", rr.windows[0]["Vm"])
            lo = max(0.0, min(wv[0], wc[0]) - 8)
            hi = max(wv[1], wc[1]) + 8
            a, b = int(lo / dt), int(hi / dt) + 1
            t = np.arange(a, min(b, len(rr.vm_trace))) * dt
            for ax, tr, w, col, shade in ((av, rr.vm_trace, wv, VM_COLOR, "#FF9F0A"),
                                          (ac, rr.ca_trace, wc, CA_COLOR, "#33b5ff")):
                if tr is None:
                    continue
                seg = np.asarray(tr[a:a + len(t)], float)
                rng = np.ptp(seg) or 1.0
                ax.plot(t, (seg - seg.min()) / rng, color=col, lw=0.8)
                ax.axvspan(w[0], w[1], color=shade, alpha=0.3, lw=0)
                ax.set_xlim(t[0], t[-1])
                ax.set_ylim(-0.1, 1.45 if ax is av else 1.15)
            u = au._unit_of(rr)
            txt = f"{head}  {u.apd:.0f}/{u.catd:.0f}"
            av.text(0.04, 0.95, txt, transform=av.transAxes, va="top",
                    fontsize=7, fontweight="bold",
                    color="#FF3B30" if rr.restitution == "violation" else "#ffffff",
                    bbox=dict(facecolor="#000000", alpha=0.55, lw=0, pad=1.5))
            if self._sel == (e.file_no, roi):
                for ax in (av, ac):
                    for sp in ax.spines.values():
                        sp.set_color("#007AFF")
                        sp.set_linewidth(2.5)
            elif rr.custom_windows:
                for ax in (av, ac):
                    for sp in ax.spines.values():
                        sp.set_color("#FF9F0A")
        fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.03,
                            wspace=0.08, hspace=0.06)
        self.grid_canvas.draw_idle()

    def _on_grid_click(self, ev):
        fno = self._grid_map.get(ev.inaxes)
        roi = self.cmb_grid_roi.currentText()
        if fno and roi:
            self._select(fno, roi)

    # ---- detail editor: start / end of each channel's window -----------
    def _set_editor_enabled(self, on):
        for w in (self.btn_prev_beat, self.btn_next_beat, self.btn_auto_pick):
            w.setEnabled(on)
        self.btn_manual.setEnabled(on and self._open_manual_for is not None)
        for sp0, sp1 in self.win_spins.values():
            sp0.setEnabled(on)
            sp1.setEnabled(on)

    def _draw_editor(self):
        fig = self.edit_fig
        fig.clear()
        self._edit_axes = {}
        self._edit_overview = None
        obj = self._sel_objects()
        busy = self._busy()
        if obj is None:
            self._set_editor_enabled(False)
            self.edit_canvas.draw_idle()
            return
        e, fr, rr, roi = obj
        ok = rr.ok and bool(rr.windows) and fr.lite is not None and not busy
        self._set_editor_enabled(ok)
        dt = 1000.0 / fr.fps
        pcl = e.pcl or rr.pick.detected_cl_ms or 150.0
        if not rr.windows:
            self.lbl_edit.setText(f"{e.file_no} · ROI {roi}：{rr.pick.status} — "
                                  f"{rr.error or rr.pick.message}")
            self.edit_canvas.draw_idle()
            return
        w = rr.windows[0]
        lo = max(0.0, min(w["Vm"][0], w.get("Ca", w["Vm"])[0]) - 0.5 * pcl)
        hi = max(w["Vm"][1], w.get("Ca", w["Vm"])[1]) + 0.5 * pcl
        n = len(rr.vm_trace)
        a, b = int(lo / dt), min(n, int(hi / dt) + 1)
        t = np.arange(a, b) * dt
        gs = fig.add_gridspec(3, 1, height_ratios=[0.8, 1, 1], hspace=0.35)
        ov = fig.add_subplot(gs[0])
        self._plot_pick(ov, rr.vm_trace, rr.ca_trace, fr.fps, rr.pick, e.pcl,
                        windows=rr.windows, title=False)
        ov.axvspan(lo, hi, color="#007AFF", alpha=0.12, lw=0)
        ov.set_xlabel("")
        ov.tick_params(labelbottom=False)
        ov.set_title("Whole recording (click a beat to use it)", fontsize=7, pad=2,
                     loc="left")
        self._edit_overview = ov
        av = fig.add_subplot(gs[1])
        axes = [av, fig.add_subplot(gs[2], sharex=av)]
        for ax, role, tr, col, wc in ((axes[0], "Vm", rr.vm_trace, VM_COLOR, "#FF9F0A"),
                                      (axes[1], "Ca", rr.ca_trace, CA_COLOR, "#33b5ff")):
            _dark_axes(ax)
            ax.set_yticks([])
            if tr is None or role not in w:
                continue
            seg = np.asarray(tr[a:b], float)
            ax.plot(t, (seg - seg.min()) / (np.ptp(seg) or 1.0), color=col, lw=1.0)
            t0, t1 = w[role]
            span = ax.axvspan(t0, t1, color=wc, alpha=0.22, lw=0)
            l0 = ax.axvline(t0, color=wc, lw=2)
            l1 = ax.axvline(t1, color=wc, lw=2, ls="--")
            # how the ROI-mean trace is measured inside this window
            ia, ib = int(round(t0 / dt)), int(round(t1 / dt))
            if ib - ia >= 3:
                win = np.asarray(tr[ia:ib + 1], float)
                d = o2014_marks(win, dt)
                if d:
                    for x in d:
                        ax.axvline(t0 + x, color="#ffffff", lw=0.8, ls=":")
            self._edit_axes[ax] = (role, l0, l1, span)
            lab = "APD80" if role == "Vm" else "CaTD80"
            u = au._unit_of(rr)
            v = u.apd if role == "Vm" else u.catd
            edited = rr.custom_windows.get(0, {}).get(role) is not None
            ax.set_ylabel(role, fontsize=9)
            ax.set_title(f"{lab} {v:.1f} ms" + ("  (edited)" if edited else ""),
                         fontsize=7, pad=2, loc="left")
            ax.set_xlim(t[0], t[-1])
            ax.set_ylim(-0.1, 1.15)
        axes[0].tick_params(labelbottom=False)
        axes[-1].set_xlabel("ms", fontsize=8)
        _tight(fig)
        self.edit_canvas.draw_idle()
        for role, (sp0, sp1) in self.win_spins.items():
            for sp in (sp0, sp1):
                sp.blockSignals(True)
                sp.setSingleStep(dt)
            if role in w:
                sp0.setValue(w[role][0])
                sp1.setValue(w[role][1])
            for sp in (sp0, sp1):
                sp.blockSignals(False)
        ph = {p.index: p for p in self.log.phases}.get(e.phase)
        rest = f"　⚠ {rr.restitution_msg}" if rr.restitution_msg else ""
        self.lbl_edit.setText(
            f"{e.file_no} · {e.title}{ph.suffix if ph else ''} · PCL "
            f"{au.fmt_num(e.pcl) if e.pcl else '—'} ms · ROI {roi} · "
            f"{rr.pick.status}：{rr.pick.message}{rest}")
        self.lbl_edit.setToolTip(
            "拖曳實線＝起點、虛線＝終點；Vm（APD）與 Ca（CaTD）各自獨立。"
            "白點線＝ROI 平均波形在窗內的 40% 起點與 80% 回復點。▼綠＝符合 PCL、▼紅＝採用。")
        vals = []
        for k in self._selected_params():
            v = rr.values.get(k)
            if v is not None and np.isfinite(v).any():
                star = "✎" if k in rr.overrides else ""
                vals.append(f"{k} {np.nanmean(v):.1f}{star}")
        txt = "　".join(vals)
        if rr.overrides:
            txt += ("　　✎ = 在手動模式 Calcium / APD 分頁以 landmark 設定"
                    "（ROI 平均波形）；按該通道的「恢復自動」取消")
        self.lbl_vals.setText(txt)

    def _edit_hit(self, ev):
        """(role, 'start'|'end') of a window edge within 8 px of the pointer."""
        info = self._edit_axes.get(ev.inaxes)
        if info is None or ev.x is None:
            return None
        role, l0, l1, _ = info
        best = None
        for which, ln in (("start", l0), ("end", l1)):
            x = ln.get_xdata()[0]
            px = ev.inaxes.transData.transform((x, 0))[0]
            d = abs(px - ev.x)
            if d <= 8 and (best is None or d < best[0]):
                best = (d, which)
        return (role, best[1]) if best else None

    def _on_edit_press(self, ev):
        if ev.button != 1 or self._busy():
            return
        if ev.inaxes is not None and ev.inaxes is getattr(self, "_edit_overview", None) \
                and ev.xdata is not None:
            self._pick_beat_at(ev.xdata)
            return
        hit = self._edit_hit(ev)
        if hit:
            self._edit_drag = hit

    def _on_edit_motion(self, ev):
        if self._edit_drag is None:
            hit = self._edit_hit(ev) if ev.inaxes in self._edit_axes else None
            self.edit_canvas.setCursor(QtCore.Qt.SizeHorCursor if hit
                                       else QtCore.Qt.ArrowCursor)
            return
        if ev.xdata is None:
            return
        role, which = self._edit_drag
        for ax, (r, l0, l1, span) in self._edit_axes.items():
            if r == role:
                (l0 if which == "start" else l1).set_xdata([ev.xdata, ev.xdata])
                x0, x1 = l0.get_xdata()[0], l1.get_xdata()[0]
                span.set_x(min(x0, x1))
                span.set_width(abs(x1 - x0))
        self.edit_canvas.draw_idle()

    def _on_edit_release(self, ev):
        if self._edit_drag is None:
            return
        role, _ = self._edit_drag
        self._edit_drag = None
        for ax, (r, l0, l1, _s) in self._edit_axes.items():
            if r == role:
                self._apply_window(role, l0.get_xdata()[0], l1.get_xdata()[0])
                return

    def _on_win_spin(self, role):
        sp0, sp1 = self.win_spins[role]
        self._apply_window(role, sp0.value(), sp1.value())

    def _apply_window(self, role, t0, t1):
        obj = self._sel_objects()
        if obj is None:
            return
        e, fr, rr, roi = obj
        if fr.lite is None or not rr.windows:
            return
        dt = 1000.0 / fr.fps
        if abs(t1 - t0) < 4 * dt:
            self._draw_editor()
            return
        au.set_window(fr, roi, role, t0, t1)
        self._remeasure(fr, roi)

    def _reset_window(self, role):
        obj = self._sel_objects()
        if obj is None:
            return
        e, fr, rr, roi = obj
        au.set_window(fr, roi, role, None, None)
        au.set_overrides(fr, roi, role, {})
        self._remeasure(fr, roi)

    def _remeasure(self, fr, roi):
        au.measure_file(fr, self._selected_params(), [roi])
        self._recheck()
        self._written = False
        self._fill_results()
        self._refresh_views()

    # ---- round trip through the manual window -------------------------
    def _to_manual(self):
        obj = self._sel_objects()
        if obj is None or self._open_manual_for is None:
            return
        e, fr, rr, roi = obj
        if not fr.rsh_path or not rr.windows:
            return
        r = next((x for x in self.rois if x["name"] == roi), None)
        if r is None or r["mask"] is None:
            QtWidgets.QMessageBox.information(
                self, "ROI 已變更", f"找不到 ROI {roi} 的圈選，請重新分析。")
            return
        dt = 1000.0 / fr.fps
        ph = {p.index: p for p in self.log.phases}.get(e.phase)
        label = f"{e.file_no} · {e.title}{ph.suffix if ph else ''} · ROI {roi}"
        fno = e.file_no
        self._open_manual_for(fr.rsh_path, r["mask"], r["shape"],
                              dict(rr.windows[0]), rr.pick.chosen[0] * dt, label,
                              lambda res, kin=None, f=fno, ro=roi:
                              self._from_manual(f, ro, res, kin))

    def _from_manual(self, fno, roi, ranges, kinetics=None):
        """Back from the manual window: its Vm / Ca ranges become this file's
        windows, and parameters changed by landmarks moved on its Calcium /
        APD tabs become hand-set values for this file and ROI."""
        if ranges is None:
            self.statusBar().showMessage("由手動模式返回：未套用。", 6000)
            return
        fr = self.results.get(fno)
        if fr is None or fr.lite is None or roi not in fr.rois:
            return
        rr = fr.rois[roi]
        dt = 1000.0 / fr.fps
        e = self.log.entry(fno)
        # a range drawn around another beat picks that beat
        if "Vm" in ranges and len(rr.pick.peaks):
            t0, t1 = sorted(ranges["Vm"])
            inside = [int(p) for p in rr.pick.peaks if t0 <= p * dt <= t1]
            if inside and rr.pick.chosen and rr.pick.chosen[0] not in inside:
                self.forced.setdefault(fno, {})[roi] = inside[0]
                au.set_manual_beat(fr, roi, inside[0], e.pcl if e else fr.pcl,
                                   self.settings)
        for role, (t0, t1) in ranges.items():
            if role in ("Vm", "Ca"):
                au.set_window(fr, roi, role, t0, t1)
        changed = {}
        for role, k in (kinetics or {}).items():
            vals = au.kinetics_overrides(role, k["params"], k["touched"])
            au.set_overrides(fr, roi, role, vals)
            changed.update(vals)
        self._remeasure(fr, roi)
        self._select(fno, roi)
        msg = (f"已套用手動模式：檔案 {fno} · ROI {roi}　"
               + "　".join(f"{r} {a:.0f}–{b:.0f} ms" for r, (a, b) in ranges.items()))
        if changed:
            msg += "　· landmark：" + "、".join(f"{k} {v:.1f}" for k, v in changed.items())
            sel = [k for k in changed if k not in self._selected_params()]
            if sel:
                msg += f"（{', '.join(sel)} 未在第 2 步勾選，不會寫入整理檔）"
        self.statusBar().showMessage(msg, 15000)

    def _pick_beat_at(self, x_ms):
        obj = self._sel_objects()
        if obj is None:
            return
        e, fr, rr, roi = obj
        if fr.lite is None or not len(rr.pick.peaks):
            return
        frame = int(round(x_ms * fr.fps / 1000.0))
        pk = np.asarray(rr.pick.peaks, int)
        target = int(pk[np.argmin(np.abs(pk - frame))])
        self.forced.setdefault(e.file_no, {})[roi] = target
        au.set_manual_beat(fr, roi, target, e.pcl if e else fr.pcl, self.settings)
        self._remeasure(fr, roi)

    def _step_beat(self, step):
        obj = self._sel_objects()
        if obj is None:
            return
        e, fr, rr, roi = obj
        cand = [int(c) for c in rr.pick.candidates]
        if not cand or not rr.pick.chosen:
            return
        cur = rr.pick.chosen[0]
        if step > 0:
            nxt = [c for c in cand if c > cur]
            target = nxt[0] if nxt else None
        else:
            prv = [c for c in cand if c < cur]
            target = prv[-1] if prv else None
        if target is None:
            return
        self.forced.setdefault(e.file_no, {})[roi] = target
        au.set_manual_beat(fr, roi, target, e.pcl if e else fr.pcl, self.settings)
        self._remeasure(fr, roi)

    def _recheck(self):
        if self.settings.restitution:
            au.check_restitution(self.log, self.results, self._roi_names,
                                 tol_ms=self.settings.restitution_tol_ms)

    def _undo_force(self):
        sel = self._selected_result()
        if not sel:
            return
        e, roi = sel[0], sel[4]
        fr = self.results.get(e.file_no)
        if fr is None or fr.lite is None or roi not in fr.rois:
            return
        self.forced.get(e.file_no, {}).pop(roi, None)
        au.reset_auto_beat(fr, roi, self.settings)
        self._rechoose_all()

    def _rechoose_all(self):
        """Choose every beat again (restitution, hand choices kept) and
        re-measure -- on the ROI pixels kept in memory, no reloading."""
        log, results, names = self.log, self.results, self._roi_names
        params, st, forced = self._selected_params(), self.settings, self.forced

        def job(report):
            for fno, rois in forced.items():
                fr = results.get(fno)
                for roi, frame in rois.items():
                    if fr is not None and fr.lite is not None and roi in fr.rois:
                        e = log.entry(fno)
                        au.set_manual_beat(fr, roi, frame, e.pcl if e else fr.pcl, st)
            probs = []
            if st.restitution:
                probs = au.choose_restitution(log, results, names,
                                              tol_ms=st.restitution_tol_ms)
            for i, fr in enumerate(results.values()):
                report(i / max(1, len(results)), f"{fr.file_no}: measuring")
                if not fr.error and fr.lite is not None:
                    au.measure_file(fr, params)
            return probs

        def done(probs):
            self._written = False
            self._fill_results()
            self._refresh_views()
            if probs:
                self._warn_restitution(probs)

        self._run(job, done, "重新挑選心跳")

    def _choose_summary(self):
        cur = self.ed_summary.text().strip()
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "整理檔（選擇現有檔案以加入，或輸入新檔名）", cur or "",
            "Excel (*.xlsx)", options=QtWidgets.QFileDialog.DontConfirmOverwrite)
        if path:
            if not path.lower().endswith(".xlsx"):
                path += ".xlsx"
            self.ed_summary.setText(path)
            self._save_settings()

    def _write(self):
        path = self.ed_summary.text().strip()
        if not path:
            self._choose_summary()
            path = self.ed_summary.text().strip()
            if not path:
                return
        if not self.results:
            return
        names = getattr(self, "_roi_names", [r["name"] for r in self.rois])
        exists = os.path.exists(path)
        if exists:
            try:
                import openpyxl
                wb = openpyxl.load_workbook(path, read_only=True)
                has = self.log.mouse_id[:31] in wb.sheetnames
                wb.close()
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "無法開啟整理檔", str(exc))
                return
            if has and QtWidgets.QMessageBox.question(
                    self, "已有這隻小鼠",
                    f"整理檔中已經有 {self.log.mouse_id}。要以這次的結果取代嗎？") \
                    != QtWidgets.QMessageBox.Yes:
                return
        log, results, params = self.log, dict(self.results), self._selected_params()
        group, cond = self.ed_group.text().strip(), self.ed_cond.text().strip()

        def job(report):
            report(0.2, "writing")
            return au.write_summary(path, log, results, names, params,
                                    condition=cond, group=group)

        def done(info):
            self._written = True
            self._save_settings()
            QtWidgets.QMessageBox.information(
                self, "已寫入整理檔",
                f"{os.path.basename(path)}\n\n"
                f"分頁 ALL：{log.mouse_id} 的平均值\n"
                f"分頁 {info['sheet']}：{info['columns']} 欄 × 最多 {info['pixels']} 個像素\n"
                f"分頁 QC：{info['qc_ok']} / {info['qc_total']} 個 (檔案 × ROI) 有數值")

        self._run(job, done, "寫入整理檔")

    def _export_template(self):
        """Summary workbook -> the lab's statistics input template."""
        path = self.ed_summary.text().strip()
        if not path or not os.path.exists(path):
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "選擇整理檔", os.path.dirname(path) if path else "",
                "Excel (*.xlsx)")
            if not path:
                return
        try:
            summary = te.read_summary(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, "無法讀取整理檔", str(exc))
            return
        if not summary.mice:
            QtWidgets.QMessageBox.information(
                self, "整理檔沒有資料",
                "這個整理檔裡找不到任何小鼠分頁。請先分析並寫入整理檔。")
            return
        s = _settings()
        tpl = s.value("auto/template", "", type=str)
        out = os.path.splitext(path)[0] + "_template.xlsx"
        dlg = TemplateDialog(summary, self, template_path=tpl, out_path=out)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        mp = dlg.mapping()
        tpl, out = dlg.ed_tpl.text().strip(), dlg.ed_out.text().strip()
        s.setValue("auto/template", tpl)

        def job(report):
            report(0.3, "writing")
            return te.export(path, out, mp, template_path=tpl, summary=summary)

        def done(rep):
            extra = ""
            if rep.get("added_columns"):
                extra = ("\n範本原本沒有、已新增的欄位："
                         + "、".join(rep["added_columns"][:12])
                         + ("…" if len(rep["added_columns"]) > 12 else ""))
            if not rep.get("template"):
                extra += "\n（沒有指定範本檔，已自行建立相同格式的檔案）"
            sheets = "；".join(f"{k}：{v.get('rows', 0)} 列（第 {v.get('first_row')} 列起）"
                               for k, v in rep["sheets"].items() if "rows" in v)
            QtWidgets.QMessageBox.information(
                self, "已匯出統計範本",
                f"{os.path.basename(out)}\n\n{rep['mice']} 隻小鼠 · {sheets}{extra}")
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(out))

        self._run(job, done, "匯出統計範本")

    def _open_summary(self):
        path = self.ed_summary.text().strip()
        if path and os.path.exists(path):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))

    def _next_mouse(self):
        if self.results and not self._written and QtWidgets.QMessageBox.question(
                self, "尚未寫入", "這隻小鼠的結果還沒寫入整理檔，確定要開始下一隻嗎？") \
                != QtWidgets.QMessageBox.Yes:
            return
        self._reset_mouse()
        self.log = None
        self.lbl_log.setText("—")
        self.lbl_mouse.setText("尚未載入實驗紀錄")
        self.ed_cond.clear()
        self.tbl_files.setRowCount(0)
        self.tbl_mouse.setRowCount(0)
        self._refresh_roi_list()
        self._goto(0)
        self._choose_log()
