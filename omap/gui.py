"""
gui.py -- PySide6 desktop application for OMap-Mac.

Two working views, modelled on the OMAP2014 front panel:

* **Raw & Waveform** -- the voltage and calcium raw images side by side with
  a draggable frame slider and PLAY animation.  Two crosshair cursors can be
  placed on the images; the optical traces under each cursor are drawn below,
  with Vm in yellow and Ca in white and a live time marker that follows the
  slider.
* **Maps** -- activation / APD / CaTD / tau maps, per-pixel trace inspection
  and the summary table.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

from PySide6 import QtCore, QtWidgets, QtGui
import matplotlib
# Long optical traces are thousands of points; aggressive path simplification
# cuts render time (noticeably so on Retina displays, where the canvas is
# rasterised at twice the logical resolution).
matplotlib.rcParams["path.simplify"] = True
matplotlib.rcParams["path.simplify_threshold"] = 1.0
matplotlib.rcParams["agg.path.chunksize"] = 10000

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Polygon
from matplotlib.ticker import MultipleLocator
from matplotlib.widgets import EllipseSelector, LassoSelector, SpanSelector

from . import analysis, pipeline, calcium, apd
from . import uiload
from . import appearance
from . import omap2014 as o2014
from .preprocess import PreprocessOptions, equivalent_sigma

MAP_TYPES = ["Activation", "APD/CaTD 50", "APD/CaTD 80", "APD/CaTD 90",
             "Amplitude", "Tau (decay)", "Time-to-peak"]
CMAPS = {"Activation": "jet", "APD/CaTD 50": "turbo", "APD/CaTD 80": "turbo",
         "APD/CaTD 90": "turbo", "Amplitude": "hot", "Tau (decay)": "viridis",
         "Time-to-peak": "plasma"}

CURSOR_COLORS = ["#ffffff", "#ffd400"]      # cursor 1 white, cursor 2 yellow
ROI_COLOR = "#00ff88"                       # ROI outline and ROI-mean trace
VM_COLOR = "#ffd400"                        # yellow, as in OMAP2014
CA_COLOR = "#ffffff"                        # white
CV_COLOR = "#ff4fd8"                        # CV line: magenta, absent from jet
MARK_COLOR = "#ff5c7a"                      # automatic kinetics landmarks


def _badge(fg_key, bg_key):
    """A pill-shaped status badge in the active palette."""
    pal = appearance.palette()
    return (f"QLabel{{background:{pal[bg_key]};color:{pal[fg_key]};"
            "border:none;border-radius:11px;padding:3px 11px;"
            "font-size:11px;font-weight:600;}")


# status badges: ROI green, sampling range orange (recomputed by main() once
# the light / dark appearance is known)
BADGE_ROI = _badge("green", "green_tint")
BADGE_RANGE = _badge("orange", "orange_tint")
BASELINE_HANDLE = "__baseline__"            # drag target name of the baseline
REF_GRID_MS = 100.0        # spacing of the vertical reference lines
PANEL_WIDTH = 304          # control column, incl. themed padding (80 %
                           # of the former 380, for 14-inch screens)
ROI_COLUMN_WIDTH = 220     # ROI / range controls beside the raw images
CONTENT_MIN_WIDTH = 1080   # below this the central area scrolls horizontally
BUSY_LABEL_WIDTH = 330     # fixed, so the progress bar never shifts

# Blitting caches a background bitmap for the selection rubber-band and
# restores it as the pointer moves.  On a Retina display that cached bitmap is
# offset by the device-pixel ratio, so the outline is drawn away from the
# cursor -- most visible with a trackpad, whose fine movements expose every
# step.  The final ROI is still correct (it is built from the event
# coordinates, not the drawing), but the preview must sit under the pointer to
# be usable, so blitting is off.  A one-shot ROI drag redraws cheaply.
USE_BLIT = False

# How close (screen pixels) the pointer must be to a drawn range's start or
# end line to grab that edge alone instead of drawing a new range.
RANGE_EDGE_GRAB_PX = 6


class _RangeSpan(SpanSelector):
    """SpanSelector that ignores events ``blocked(event)`` claims -- used to
    let a press on an existing range edge move that edge instead of starting
    a new range."""

    def __init__(self, *args, blocked=None, **kwargs):
        self._blocked = blocked
        super().__init__(*args, **kwargs)

    def ignore(self, event):
        if self._blocked is not None:
            try:
                if self._blocked(event):
                    return True
            except Exception:
                pass
        return super().ignore(event)

# --------------------------------------------------------------------------- #
# Palette for the figures and for the few labels coloured in code.
#
# The Qt stylesheet cannot reach inside the matplotlib canvases, and any
# per-widget setStyleSheet() overrides it, so the colours are also needed
# here.  They come from omap/appearance.py (Apple light / dark palettes, the
# same source the stylesheet is filled from); main() switches this dict to the
# dark values in place when macOS is in dark mode, before the window is built.
# --------------------------------------------------------------------------- #
THEME = dict(appearance.CODE_THEME["light"])


class FlowLayout(QtWidgets.QLayout):
    """Lays widgets out left to right and wraps onto the next line when the
    row is full (Qt's flow-layout example).

    The toolbars above the waveforms hold more controls than fit on one line
    of a 14-inch laptop screen; in a plain QHBoxLayout Qt then squeezed every
    control below its natural size, cutting off labels such as the ROI size
    and the sampling range.  Wrapping keeps every control at its natural
    size.
    """

    def __init__(self, parent=None, hspacing=8, vspacing=4):
        super().__init__(parent)
        self._items = []
        self._hs, self._vs = hspacing, vspacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):                       # noqa: N802 (Qt API)
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):                           # noqa: N802
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):                           # noqa: N802
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):                 # noqa: N802
        return QtCore.Qt.Orientations(0)

    # No height-for-width: Qt would then size the whole tab for the height
    # the toolbar needs at its *narrowest* (every control on its own line),
    # which made the tab taller than the screen.  Instead the toolbar's
    # minimum height is set to what the current width needs.
    def setGeometry(self, rect):                   # noqa: N802
        super().setGeometry(rect)
        h = self._do_layout(rect, False)
        host = self.parentWidget()
        if host is not None and host.minimumHeight() != h:
            host.setMinimumHeight(h)

    def sizeHint(self):                            # noqa: N802
        return self.minimumSize()

    def minimumSize(self):                         # noqa: N802
        size = QtCore.QSize()
        for it in self._items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(),
                                   m.top() + m.bottom())

    def _do_layout(self, rect, test_only):
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, line_h = r.x(), r.y(), 0
        for it in self._items:
            w = it.widget()
            if w is not None and w.isHidden():
                continue
            hint = it.sizeHint() + QtCore.QSize(4, 0)
            nxt = x + hint.width() + self._hs
            if nxt - self._hs > r.right() + 1 and line_h > 0:
                x = r.x()
                y = y + line_h + self._vs
                nxt = x + hint.width() + self._hs
                line_h = 0
            if not test_only:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x = nxt
            line_h = max(line_h, hint.height())
        return y + line_h - rect.y() + m.bottom()


def _chip(*widgets, spacing=4):
    """Keep a label and its control together when a FlowLayout wraps."""
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for w in widgets:
        lay.addWidget(w)
    return box


def apply_matplotlib_theme():
    """Make the figures match the Qt theme (light or dark).

    Done through rcParams so every axis, tick, title and colour bar picks it
    up, including the ones created later by the Maps tab.
    """
    matplotlib.rcParams.update({
        # figures sit on the white / graphite content card
        "figure.facecolor": THEME["card_bg"],
        "savefig.facecolor": THEME["card_bg"],
        "axes.facecolor": THEME["card_bg"],
        "font.family": "sans-serif",
        "font.sans-serif": ["SF Pro Text", "SF Pro Display", "Helvetica Neue",
                            "Helvetica", "Arial", "DejaVu Sans"],
        "axes.titleweight": "semibold",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.edgecolor": THEME["border_soft"],
        "axes.labelcolor": THEME["text_mid"],
        "axes.titlecolor": THEME["text"],
        "text.color": THEME["text"],
        "xtick.color": THEME["text_dim"],
        "ytick.color": THEME["text_dim"],
        "grid.color": THEME["border"],
        "legend.facecolor": THEME["input_bg"],
        "legend.edgecolor": THEME["border_soft"],
    })


apply_matplotlib_theme()


from . import traceutils
from .traceutils import (normalise_trace as _normalise, nearest_cursor,
                         ellipse_mask, polygon_mask, image_alignment,
                         unsmoothed_pixel_trace)

# --------------------------------------------------------------------------- #
# Timing instrumentation
#
# Set OMAP_PERF=1 to log how long each UI step takes to ~/omap_perf.log.  This
# exists so a report of "the interface is slow" can be traced to the operation
# responsible instead of guessed at.
# --------------------------------------------------------------------------- #
PERF = os.environ.get("OMAP_PERF", "1") not in ("", "0")
PERF_LOG = os.path.expanduser("~/omap_perf.log")
_perf_slowest = ["", 0.0]
_perf_totals = {}


def _perf_note(label, seconds):
    """Record a step, logging only the ones slow enough to be felt."""
    if seconds > _perf_slowest[1]:
        _perf_slowest[:] = [label, seconds]
    n, tot, worst = _perf_totals.get(label, (0, 0.0, 0.0))
    _perf_totals[label] = (n + 1, tot + seconds, max(worst, seconds))
    if seconds < 0.05:            # under 50 ms is imperceptible; don't log
        return
    try:
        with open(PERF_LOG, "a") as fh:
            fh.write(f"{seconds*1000:8.1f} ms  {label}\n")
    except Exception:
        pass


def perf_summary() -> str:
    if not _perf_totals:
        return "No timings recorded yet."
    lines = ["step                       calls   total(s)  worst(ms)",
             "-" * 55]
    for label, (n, tot, worst) in sorted(_perf_totals.items(),
                                         key=lambda kv: -kv[1][1]):
        lines.append(f"{label:26} {n:5d}  {tot:8.2f}  {worst*1000:8.1f}")
    return "\n".join(lines)


def _timed_method(label):
    def deco(fn):
        # Qt passes a signal's arguments (an index, a check state) to the
        # slot.  The wrapper takes *a, so they were forwarded to methods that
        # take only ``self`` and raised TypeError -- the Display selector and
        # the waveform check boxes then did nothing.  Drop the extras.
        import inspect
        try:
            params = inspect.signature(fn).parameters.values()
            n_pos = None if any(p.kind == p.VAR_POSITIONAL for p in params) \
                else sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                         for p in params)
        except (TypeError, ValueError):
            n_pos = None

        def wrapper(*a, **kw):
            if n_pos is not None:
                a = a[:n_pos]
            if not PERF:
                return fn(*a, **kw)
            t0 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                _perf_note(label, time.perf_counter() - t0)
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


class timed:
    """Context manager that records how long a UI step took."""

    def __init__(self, label):
        self.label = label

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        if PERF:
            _perf_note(self.label, dt)
        return False


# --------------------------------------------------------------------------- #
class Worker(QtCore.QThread):
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)
    progress = QtCore.Signal(int, str)          # percent, message

    def __init__(self, fn, wants_progress: bool = False):
        super().__init__()
        self._fn = fn
        self._wants_progress = wants_progress

    def _report(self, frac, msg=""):
        pct = int(max(0.0, min(1.0, float(frac))) * 100)
        self.progress.emit(pct, str(msg))
        # Yield the GIL.  Pure-Python work (openpyxl in particular) holds it
        # almost continuously, which starves the Qt main thread: the window
        # stops repainting and the progress bar never even appears, despite
        # the work running on a background thread.  A short sleep here hands
        # control back often enough to keep the interface alive.
        time.sleep(0.001)

    def run(self):
        try:
            result = (self._fn(self._report) if self._wants_progress
                      else self._fn())
            self.done.emit(result)
        except Exception:                       # pragma: no cover
            self.failed.emit(traceback.format_exc())


# --------------------------------------------------------------------------- #
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("OMap-Mac V5 — 手動分析 (.rsd)")
        # never open wider or taller than the screen: a hardcoded 1500x940 ran
        # off the right edge on smaller / Retina-scaled displays
        self.setMinimumSize(820, 560)
        self._size_to_screen(1500, 940)

        self.session: pipeline.Session | None = None
        self.rsh_path: str | None = None
        self.selected_px = None                 # for the Maps tab
        # two-point conduction velocity: the picked ends and the last result
        self._cv_points = []                    # up to two (y, x)
        self._cv_result = None
        self.cursors = [None, None]             # (y, x) for the raw tab
        self.active_cursor = 0
        self._workers = []
        self._raw_images = {}                   # role -> (AxesImage, Axes)
        self._frame_lines = []                  # time markers on waveforms
        self._cursor_artists = {}               # (role, idx) -> (halo, main)
        self._wave_lines = {}          # (role, cursor_idx) -> (line, offset)
        self._wave_axes = []
        self._dragging = None                   # cursor index being dragged
        self._last_drag_px = None
        # ROI + sampling range
        self.roi_mask = None                    # (H, W) bool or None
        self.roi_shape = None                   # ("ellipse"|"poly", params)
        self.time_ranges = {}          # role -> (t0_ms, t1_ms); per channel
        self._edge_drag = None         # (role, "start"|"end", ax) while dragging
        self._edge_hover = False
        self._range_spins = {}         # role -> (start spin, end spin)
        self._roi_selectors = {}                # role -> selector (keep refs)
        self._roi_patches = []
        self._span_selectors = []
        self._span_patches = []
        self.roi_results = None
        self._roi_busy = False
        self._roi_carried_over = False
        # cursors survive a new recording (see _carry_over_cursors)
        self._cursors_carried_over = False
        # scratch folder for workbooks opened straight in Excel, made on first
        # use; last week's are cleared now rather than on the way out
        self._scratch_dir = None
        self._prune_old_scratch()

        self.play_timer = QtCore.QTimer(self)
        self.play_timer.timeout.connect(self._advance_frame)
        # coalesces waveform redraws while scrubbing / playing
        self._wave_redraw_timer = QtCore.QTimer(self)
        self._wave_redraw_timer.setSingleShot(True)
        self._wave_redraw_timer.timeout.connect(self._flush_wave_redraw)

        self._build_ui()
        self._set_busy(False)

    def _size_to_screen(self, want_w, want_h):
        """Open at the wanted size, clamped to the available screen area."""
        try:
            scr = QtWidgets.QApplication.primaryScreen()
            avail = scr.availableGeometry()
            aw, ah = int(avail.width()), int(avail.height())
            w = max(820, min(want_w, aw - 40))
            h = max(560, min(want_h, ah - 60))
            self.resize(w, h)
            self.move(int(avail.x()) + (aw - w) // 2,
                      int(avail.y()) + (ah - h) // 2)
        except Exception:
            # no usable screen info (e.g. headless / stubbed Qt in tests)
            self.resize(want_w, want_h)

    # ------------------------------------------------------------------ UI --
    def _build_ui(self):
        # The content (fixed-width control column + the plot tabs) has a
        # minimum sensible width.  Wrapping it in a horizontal scroll area
        # means it fills the window when there is room, and when the window is
        # narrower than that minimum a horizontal scrollbar appears instead of
        # the right-hand controls running off the screen edge.
        outer = QtWidgets.QScrollArea()
        outer.setWidgetResizable(True)
        outer.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setCentralWidget(outer)
        central = QtWidgets.QWidget()
        central.setObjectName("AppCanvas")
        central.setMinimumWidth(CONTENT_MIN_WIDTH)
        outer.setWidget(central)
        page = QtWidgets.QVBoxLayout(central)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)

        # Navigation bar: large title on the left, the view switcher (a
        # segmented control standing in for the tab bar) centred.
        self._navbar = QtWidgets.QWidget()
        self._navbar.setObjectName("NavBar")
        self._navbar.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        self._nav = QtWidgets.QGridLayout(self._navbar)
        self._nav.setContentsMargins(24, 12, 24, 12)
        titles = QtWidgets.QVBoxLayout()
        titles.setSpacing(0)
        self.lbl_app_title = QtWidgets.QLabel("OMap")
        self.lbl_app_title.setObjectName("AppTitle")
        self.lbl_app_sub = QtWidgets.QLabel("Optical Mapping Analyzer")
        self.lbl_app_sub.setObjectName("AppSubtitle")
        titles.addWidget(self.lbl_app_title)
        titles.addWidget(self.lbl_app_sub)
        self._nav.addLayout(titles, 0, 0, QtCore.Qt.AlignLeft)
        self._nav.setColumnStretch(0, 1)
        self._nav.setColumnStretch(2, 1)
        page.addWidget(self._navbar)

        self._body = QtWidgets.QWidget()
        self._body.setObjectName("AppCanvas")
        page.addWidget(self._body, stretch=1)
        root = QtWidgets.QHBoxLayout(self._body)
        root.setContentsMargins(8, 14, 20, 18)

        # The control column is taller than a laptop screen, so it must
        # scroll -- without this the bottom group boxes and buttons are simply
        # cut off and unreachable.
        panel_scroll = QtWidgets.QScrollArea()
        panel_scroll.setWidgetResizable(True)
        panel_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        panel_scroll.setHorizontalScrollBarPolicy(
            QtCore.Qt.ScrollBarAlwaysOff)
        panel_scroll.setWidget(self._build_panel())
        # Wide enough for the themed padding plus the scroll bar: the dark
        # theme adds ~10 px of group-box padding on each side, which clipped
        # the widest controls at the previous 340 px.
        panel_scroll.setFixedWidth(PANEL_WIDTH)
        panel_scroll.setViewportMargins(0, 0, 0, 0)
        root.addWidget(panel_scroll)
        root.setSpacing(10)          # keep the scroll bar clear of the tabs

        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(self._build_raw_tab(), "Raw && Waveform")
        self.tabs.addTab(self._build_map_tab(), "Maps")
        self.tabs.addTab(self._build_calcium_tab(), "Calcium signal")
        self.tabs.addTab(self._build_apd_tab(), "APD")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        root.addWidget(self.tabs, stretch=1)
        self._panel_scroll = panel_scroll

        # ---- Edit: undo / redo (Cmd+Z / Cmd+Shift+Z on a Mac) ----
        self._undo_stack, self._redo_stack = [], []
        self._kin_gen = {"Ca": 0, "Vm": 0}
        edit = self.menuBar().addMenu("Edit")
        self.act_undo = QtGui.QAction("Undo", self)
        self.act_undo.setShortcut(QtGui.QKeySequence.Undo)
        self.act_undo.triggered.connect(self._undo)
        edit.addAction(self.act_undo)
        self.act_redo = QtGui.QAction("Redo", self)
        self.act_redo.setShortcut(QtGui.QKeySequence.Redo)
        self.act_redo.triggered.connect(self._redo)
        edit.addAction(self.act_redo)

        # ---- View: hover help.  Off by default -- the grey boxes covered the
        # waveforms while working on them; switch them on to read them.
        view = self.menuBar().addMenu("View")
        self.act_tips = QtGui.QAction("Show hover help (tooltips)", self)
        self.act_tips.setCheckable(True)
        on = self._settings().value("ui/tooltips", False, type=bool)
        self.act_tips.setChecked(bool(on))
        self.act_tips.toggled.connect(self._on_tooltips_toggled)
        view.addAction(self.act_tips)
        self._build_appearance_menu(view)
        self._tooltips_on = bool(on)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

        # a menu path to the timings as well, so they stay reachable whatever
        # the window size
        menu = self.menuBar().addMenu("Tools")
        act = QtGui.QAction("Show timings…", self)
        act.triggered.connect(self._show_perf)
        menu.addAction(act)
        act_log = QtGui.QAction("Reveal timing log…", self)
        act_log.triggered.connect(self._reveal_perf_log)
        menu.addAction(act_log)

        self.statusBar().showMessage("Ready.")
        self._apply_apple_ui()

    # ----------------------------------------------- Apple-style chrome ----
    # Segmented controls, card shadows, page transitions.  All of it only
    # re-presents existing widgets: every combo box, tab widget and button
    # the program reads is still there and still the source of truth.
    SEGMENTED = {
        # combo: (labels shown, equal-width segments)
        "cmb_disp": ({"ΔF/F (activity)": "ΔF/F"}, True),
        "cmb_roi": ({"Off (move cursors)": "Off",
                     "Circle / ellipse": "Ellipse"}, False),
        "cmb_ref": ({}, True),
        "cmb_show_chan": ({}, True),
        "cmb_vm": ({}, True),
        "cmb_pol_vm": ({}, True),
        "cmb_pol_ca": ({}, True),
    }

    def _apply_apple_ui(self):
        if not appearance.qt_is_real():
            return                      # stubbed Qt (construction tests)
        try:
            # tabs → segmented control in the navigation bar
            self.seg_tabs = appearance.segment_tabs(self.tabs, height=32,
                                                    pad=18)
            self._nav.addWidget(self.seg_tabs, 0, 1, QtCore.Qt.AlignCenter)
            self.lbl_app_title.setFont(appearance.title_font(
                self.lbl_app_title.font(), 22))
            # (no cross-fade on page change: an opacity effect re-renders the
            # whole page, plots included, off-screen at 2x on every frame,
            # which made switching to Calcium / APD stutter on Retina.  The
            # page switches instantly, as native macOS tab views do; the
            # segmented thumb carries the motion.)
            # tab pages: generous, even padding inside the content card
            for i in range(self.tabs.count()):
                lay = self.tabs.widget(i).layout()
                if lay is not None:
                    lay.setContentsMargins(20, 18, 20, 18)
                    lay.setSpacing(12)
            # short choice lists → segmented controls
            for name, (labels, equal) in self.SEGMENTED.items():
                combo = getattr(self, name, None)
                if combo is None:
                    continue
                seg = appearance.segment_combo(
                    combo, labels=labels, equal=equal, height=28,
                    font_px=12, pad=12 if equal else 10)
                setattr(self, "seg_" + name[4:], seg)
            # primary actions are filled pills; the stylesheet finds them by
            # name, so name the ones built in code and re-polish them
            for name in ("btn_roi_stats", "btn_ca_analyse", "btn_ap_analyse"):
                b = getattr(self, name)
                b.setObjectName(name)
                b.style().unpolish(b)
                b.style().polish(b)
            self.cmb_window.setFixedWidth(118)
            # the control column: cards with diffuse shadows
            panel = self._panel_scroll.widget()
            if panel.layout() is not None:
                panel.layout().setContentsMargins(14, 0, 14, 24)
                panel.layout().setSpacing(8)
            self._panel_surface = appearance.CardSurface(panel)
            for box in panel.findChildren(QtWidgets.QGroupBox):
                if box.parentWidget() is panel:
                    self._panel_surface.add(box, radius=18, top_inset=28)
            # the content card
            self._body_surface = appearance.CardSurface(self._body)
            self._body_surface.add(self.tabs, radius=22)
        except Exception:                # never let chrome stop the program
            traceback.print_exc()

    # ---- View ▸ Appearance
    def _build_appearance_menu(self, view):
        sub = view.addMenu("Appearance")
        group = QtGui.QActionGroup(self)
        cur = self._settings().value("ui/appearance", "system", type=str)
        for key, text in (("system", "Match System"), ("light", "Light"),
                          ("dark", "Dark")):
            act = QtGui.QAction(text, self, checkable=True)
            act.setChecked(key == cur)
            act.triggered.connect(
                lambda _=False, k=key: self._set_appearance(k))
            group.addAction(act)
            sub.addAction(act)

    def _set_appearance(self, key):
        before = self._settings().value("ui/appearance", "system", type=str)
        self._settings().setValue("ui/appearance", key)
        if appearance.resolve_mode(key) == appearance.mode() or key == before:
            return
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Appearance")
        box.setText("Relaunch OMap to switch appearance?")
        box.setInformativeText(
            "The plots are drawn in the new colours from the next launch. "
            "Analyses in progress are not saved.")
        relaunch = box.addButton("Relaunch", QtWidgets.QMessageBox.AcceptRole)
        box.addButton("Later", QtWidgets.QMessageBox.RejectRole)
        box.setDefaultButton(relaunch)
        box.exec()
        if box.clickedButton() is relaunch:
            QtCore.QProcess.startDetached(sys.executable,
                                          ["-m", "omap"] + sys.argv[1:])
            QtWidgets.QApplication.instance().quit()

    # ---------------------------------------------------- hover help ------
    def _on_tooltips_toggled(self, on):
        self._tooltips_on = bool(on)
        self._settings().setValue("ui/tooltips", bool(on))

    def eventFilter(self, obj, event):                 # noqa: N802 (Qt API)
        """Swallow tooltip events unless hover help is switched on."""
        try:
            if event.type() == QtCore.QEvent.ToolTip and \
                    not getattr(self, "_tooltips_on", False):
                return True
        except Exception:
            pass
        return super().eventFilter(obj, event)

    # ------------------------------------------------------ undo / redo -----
    #
    # One history for the things drawn or placed by hand: the sampling range
    # of each channel, the ROI, and the landmarks / baseline on the Calcium
    # and APD tabs.  Each entry is the state *before* a change; undoing puts
    # the current state on the redo stack and restores it.  A landmark entry
    # belongs to the waveform it was made on -- once that tab has been
    # analysed again it no longer applies and is skipped.
    UNDO_LIMIT = 100

    def _snapshot(self, kind, role=None):
        if kind == "range":
            return ("range", None, dict(self.time_ranges))
        if kind == "roi":
            return ("roi", None,
                    (None if self.roi_mask is None else self.roi_mask.copy(),
                     self.roi_shape))
        return ("marks", role,
                (dict(getattr(self, "_marks_manual", {}).get(role) or {}),
                 getattr(self, "_baseline_manual", {}).get(role),
                 self._kin_gen.get(role, 0)))

    def _push_undo(self, kind, role=None):
        if not hasattr(self, "_undo_stack"):
            return
        self._undo_stack.append(self._snapshot(kind, role))
        del self._undo_stack[:-self.UNDO_LIMIT]
        self._redo_stack.clear()

    def _undo(self):
        self._step_history(self._undo_stack, self._redo_stack, "Undo")

    def _redo(self):
        self._step_history(self._redo_stack, self._undo_stack, "Redo")

    def _step_history(self, src, dst, verb):
        while src:
            kind, role, state = src.pop()
            if kind == "marks" and state[2] != self._kin_gen.get(role, 0):
                continue                  # made on a waveform since replaced
            dst.append(self._snapshot(kind, role))
            self._restore(kind, role, state)
            what = {"range": "sampling range", "roi": "ROI",
                    "marks": f"{'Calcium' if role == 'Ca' else 'APD'} "
                             "landmarks / baseline"}[kind]
            self.statusBar().showMessage(f"{verb}: {what}", 4000)
            return
        self.statusBar().showMessage(f"Nothing to {verb.lower()}", 3000)

    def _restore(self, kind, role, state):
        if kind == "range":
            self.time_ranges = dict(state)
            self._update_range_label()
            self._draw_range_shading()
            self.wave_canvas.draw_idle()
        elif kind == "roi":
            mask, shape = state
            self.roi_mask = None if mask is None else mask.copy()
            self.roi_shape = shape
            self._after_roi_changed()
        else:
            marks, base, _ = state
            self._marks_manual[role] = dict(marks)
            self._baseline_manual[role] = base
            self._recompute_kinetics(role)

    def _reveal_perf_log(self):
        import subprocess
        if os.path.exists(PERF_LOG):
            subprocess.call(["open", "-R", PERF_LOG])
        else:
            QtWidgets.QMessageBox.information(
                self, "Timing log",
                f"No slow steps recorded yet.\nThe log appears at:\n{PERF_LOG}")

    # ---- left control panel (layout lives in omap/ui/control_panel.ui)
    def _build_panel(self):
        """Load the Designer layout and wire the controls up."""
        panel = uiload.load("control_panel.ui")
        uiload.bind(self, panel, uiload.CONTROL_PANEL_WIDGETS,
                    "control_panel.ui")
        # The column is narrow (PANEL_WIDTH): when a label and its control
        # do not fit side by side, put the control under its label rather
        # than clipping both at the column edge.
        try:
            for form in panel.findChildren(QtWidgets.QFormLayout):
                form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        except Exception:
            pass

        self.btn_open.clicked.connect(self.open_dialog)
        self.btn_channels.clicked.connect(self._show_channels_dialog)
        self.btn_reprocess.clicked.connect(self._reprocess)
        self.btn_beats.clicked.connect(self._detect_beats)
        self.btn_roi_csv.clicked.connect(
            lambda: self._export_roi_csv(save_as=False))
        self.btn_roi_csv_save_as.clicked.connect(
            lambda: self._export_roi_csv(save_as=True))
        self.btn_perf.clicked.connect(self._show_perf)

        self.chk_raw_mode.stateChanged.connect(self._on_raw_mode)
        self.sp_beat.valueChanged.connect(self._on_beat_changed)
        self.cmb_map.currentIndexChanged.connect(self._draw_map)
        self.cmb_show_chan.currentIndexChanged.connect(self._draw_map)
        for w in (self.sp_st_kernel, self.sp_st_passes,
                  self.sp_sigma, self.sp_lp):
            w.valueChanged.connect(self._update_st_label)

        # contents that are easier to keep in code than in the layout
        self.cmb_map.addItems(MAP_TYPES)
        self.cmb_show_chan.addItems(["Vm", "Ca"])
        self.sp_beat.setRange(0, 0)

        # the channel settings live in their own layout, shown on demand
        self._chan_panel = uiload.load("channels_panel.ui")
        uiload.bind(self, self._chan_panel, uiload.CHANNELS_PANEL_WIDGETS,
                    "channels_panel.ui")
        self.chk_mirror.stateChanged.connect(self._update_frame)
        self._chan_panel.setParent(self)
        self._chan_panel.hide()

        self._update_st_label()
        return panel

    # ---- channel settings dialog
    def _channel_state(self):
        return (self.cmb_vm.currentIndex(),
                self.cmb_pol_vm.currentIndex(),
                self.cmb_pol_ca.currentIndex())

    def _show_channels_dialog(self):
        """Channel assignment, mirroring and polarity, on demand.

        Changes are applied once, when the dialog closes: reprocessing on
        every control change would reload the recording several times for
        what is usually a single adjustment.
        """
        before = self._channel_state()
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Channels (Vm / Ca)")
        lay = QtWidgets.QVBoxLayout(dlg)

        if self.session:
            parts = "   ".join(f"<b>{r}</b> = {c.recording.name}"
                               for r, c in self.session.channels.items())
            cur = QtWidgets.QLabel(f"Current assignment:  {parts}")
            cur.setTextFormat(QtCore.Qt.RichText)
            cur.setStyleSheet(f"font-size:12px;color:{THEME['text']};")
            lay.addWidget(cur)

        intro = QtWidgets.QLabel(
            "A dual recording holds two cameras (files ending A and B): one "
            "sees the voltage dye, the other calcium. These are detected "
            "automatically — change them only if the automatic choice looks "
            "wrong.")
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color:{THEME['text_dim']};")
        lay.addWidget(intro)

        self._chan_panel.setParent(dlg)
        self._chan_panel.show()
        lay.addWidget(self._chan_panel)

        btns = QtWidgets.QHBoxLayout()
        btns.addStretch(1)
        ok = QtWidgets.QPushButton("Done")
        ok.setDefault(True)
        ok.clicked.connect(dlg.accept)
        btns.addWidget(ok)
        lay.addLayout(btns)
        dlg.exec()

        # keep the controls alive after the dialog is destroyed
        self._chan_panel.setParent(self)
        self._chan_panel.hide()
        if self._channel_state() != before and self.rsh_path:
            self._reprocess()

    def _update_channel_button(self):
        self.btn_channels.setText("Channels")

    # ---- timings
    def _show_perf(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Interface timings")
        dlg.resize(620, 420)
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.addWidget(QtWidgets.QLabel(
            f"Slowest single step: {_perf_slowest[0] or '—'} "
            f"({_perf_slowest[1]*1000:.0f} ms)\n"
            f"Steps over 50 ms are also appended to {PERF_LOG}"))
        box = QtWidgets.QPlainTextEdit(perf_summary())
        box.setReadOnly(True)
        box.setStyleSheet("font-family: Menlo, monospace; font-size: 11px;")
        lay.addWidget(box)
        btn = QtWidgets.QPushButton("Close")
        btn.clicked.connect(dlg.accept)
        lay.addWidget(btn)
        dlg.exec()

    # ---- Raw & waveform tab
    def _build_raw_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        # raw images
        self.raw_fig = Figure(figsize=(9, 3.6), facecolor=THEME["card_bg"])
        self.raw_canvas = FigureCanvas(self.raw_fig)
        self.raw_canvas.mpl_connect("button_press_event", self._on_raw_press)
        self.raw_canvas.mpl_connect("motion_notify_event", self._on_raw_motion)
        self.raw_canvas.mpl_connect("button_release_event",
                                    self._on_raw_release)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(self.raw_canvas, stretch=1)
        # the ROI / sampling-range column sits beside the images it is drawn
        # on; it is built below, with the rest of the controls
        self._roi_col = QtWidgets.QVBoxLayout()
        self._roi_col.setSpacing(6)
        roi_col_w = QtWidgets.QWidget()
        roi_col_w.setLayout(self._roi_col)
        # as wide as its widest control needs (fonts differ between
        # machines), never narrower than ROI_COLUMN_WIDTH
        roi_col_w.setMinimumWidth(ROI_COLUMN_WIDTH)
        roi_col_w.setSizePolicy(QtWidgets.QSizePolicy.Fixed,
                                QtWidgets.QSizePolicy.Preferred)
        top.addWidget(roi_col_w)
        v.addLayout(top, stretch=3)

        # transport controls
        bar = QtWidgets.QHBoxLayout()
        self.btn_play = QtWidgets.QPushButton("▶ PLAY")
        self.btn_play.setObjectName("btn_play")
        self.btn_play.setMinimumWidth(90)
        self.btn_play.clicked.connect(self._toggle_play)
        bar.addWidget(self.btn_play)

        for label, delta in (("◀ 100ms", -100), ("100ms ▶", +100)):
            b = QtWidgets.QPushButton(label)
            b.setMinimumWidth(84)
            b.setToolTip("Step the time cursor by 100 ms")
            b.clicked.connect(lambda _=False, d=delta: self._step_time(d))
            bar.addWidget(b)

        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setTracking(True)
        self.slider.valueChanged.connect(self._on_slider)
        bar.addWidget(self.slider, stretch=1)

        self.sp_frame = QtWidgets.QSpinBox()
        self.sp_frame.setRange(0, 0)
        self.sp_frame.setFixedWidth(80)
        self.sp_frame.valueChanged.connect(self.slider.setValue)
        bar.addWidget(self.sp_frame)
        self.lbl_time = QtWidgets.QLabel("0.0 ms")
        self.lbl_time.setFixedWidth(80)
        bar.addWidget(self.lbl_time)

        bar.addWidget(QtWidgets.QLabel("Display:"))
        self.cmb_disp = QtWidgets.QComboBox()
        self.cmb_disp.addItems(["Raw", "ΔF/F (activity)"])
        self.cmb_disp.setFixedWidth(130)
        self.cmb_disp.currentIndexChanged.connect(self._redraw_raw)
        bar.addWidget(self.cmb_disp)

        bar.addWidget(QtWidgets.QLabel("Speed:"))
        self.sp_speed = QtWidgets.QSpinBox()
        self.sp_speed.setRange(1, 100)
        self.sp_speed.setValue(2)
        self.sp_speed.setFixedWidth(60)
        bar.addWidget(self.sp_speed)
        v.addLayout(bar)

        # waveform display options.  (The Cursor 1 / Cursor 2 selector that
        # used to start this row is gone: the crosshairs are dragged directly
        # on the image, and a click on an empty spot moves the cursor that
        # was used last.)
        cbar_w = QtWidgets.QWidget()
        cbar = QtWidgets.QHBoxLayout(cbar_w)
        cbar.setContentsMargins(0, 0, 0, 0)
        cbar.setSpacing(14)
        # says when the crosshairs came from the previous recording rather
        # than from the default placement, so a carried-over position is never
        # mistaken for one chosen for this file
        self.lbl_cursor_src = QtWidgets.QLabel("")
        self.lbl_cursor_src.setStyleSheet(
            f"color:{THEME['text_dim']};font-size:10px;")
        cbar.addWidget(self.lbl_cursor_src)
        self.chk_norm = QtWidgets.QCheckBox("Normalised")
        self.chk_norm.setChecked(True)
        self.chk_norm.stateChanged.connect(self._draw_waveforms)
        cbar.addWidget(self.chk_norm)
        cbar.addSpacing(6)      # the macOS indicator draws past the hint
        self.chk_offset = QtWidgets.QCheckBox("Stack cursors")
        self.chk_offset.setChecked(True)
        self.chk_offset.setToolTip("Draw the two cursor traces one above the "
                                   "other; uncheck to overlay them on the "
                                   "same baseline for direct comparison")
        self.chk_offset.stateChanged.connect(self._draw_waveforms)
        cbar.addWidget(self.chk_offset)
        cbar.addSpacing(6)      # the macOS indicator draws past the hint

        self.chk_beats = QtWidgets.QCheckBox("Beat marks")
        self.chk_beats.setChecked(False)
        self.chk_beats.setToolTip(
            "Show the detected beat positions as blue lines. Off by default "
            "so the 100 ms reference grid stays easy to read.")
        self.chk_beats.stateChanged.connect(self._draw_waveforms)
        cbar.addWidget(self.chk_beats)
        cbar.addSpacing(6)      # the macOS indicator draws past the hint

        self.chk_raw = QtWidgets.QCheckBox("Raw overlay")
        self.chk_raw.setToolTip(
            "Show the unsmoothed signal behind the filtered one, so the "
            "effect of the spatial/temporal filtering is visible")
        self.chk_raw.stateChanged.connect(self._draw_waveforms)
        cbar.addWidget(self.chk_raw)
        cbar.addSpacing(6)      # the macOS indicator draws past the hint

        lbl_x = QtWidgets.QLabel("X scale:")
        self.cmb_window = QtWidgets.QComboBox()
        self.cmb_window.setEditable(True)
        self.cmb_window.addItems(["100 ms", "200 ms", "500 ms", "1000 ms",
                                  "2000 ms", "5000 ms", "Full"])
        self.cmb_window.setCurrentText("1000 ms")
        self.cmb_window.setFixedWidth(110)
        self.cmb_window.setToolTip("Time span shown on the X axis; "
                                   "type a custom value in ms if needed")
        self.cmb_window.currentTextChanged.connect(self._on_window_changed)
        # compact up/down arrows, stacked like a spin box
        arrows = QtWidgets.QWidget()
        av = QtWidgets.QVBoxLayout(arrows)
        av.setContentsMargins(0, 0, 0, 0)
        av.setSpacing(0)
        for arrow, delta in ((QtCore.Qt.UpArrow, +100),
                             (QtCore.Qt.DownArrow, -100)):
            b = QtWidgets.QToolButton()
            b.setArrowType(arrow)
            b.setAutoRepeat(True)
            b.setFixedSize(18, 11)
            b.setToolTip(f"{'Widen' if delta > 0 else 'Shrink'} the visible "
                         f"time span by 100 ms")
            b.clicked.connect(lambda _=False, d=delta: self._step_xscale(d))
            av.addWidget(b)
        cbar.addWidget(_chip(lbl_x, self.cmb_window, arrows))
        cbar.addSpacing(10)
        # ROI size and sampling-range readouts, as tinted badges (ROI teal,
        # sampling range amber); their controls are in the ROI column
        self.lbl_roi = QtWidgets.QLabel("no ROI")
        self.lbl_roi.setStyleSheet(BADGE_ROI)
        cbar.addWidget(self.lbl_roi)
        cbar.addSpacing(8)
        self.lbl_range = QtWidgets.QLabel("whole recording")
        self.lbl_range.setStyleSheet(BADGE_RANGE)
        cbar.addWidget(self.lbl_range)
        cbar.addStretch(1)
        v.addWidget(cbar_w)

        # ROI + sampling-range toolbar
        col = self._roi_col

        def head(text):
            lab = QtWidgets.QLabel(text)
            lab.setStyleSheet(f"color:{THEME['text_dim']};font-size:11px;"
                              "font-weight:bold;")
            return lab

        col.addWidget(head("ROI"))
        self.cmb_roi = QtWidgets.QComboBox()
        self.cmb_roi.addItems(["Off (move cursors)", "Circle / ellipse",
                               "Freehand"])
        self.cmb_roi.setToolTip("Draw a region of interest on either raw "
                                "image; cursor dragging is paused while a "
                                "ROI tool is active. The tool switches back "
                                "to Off as soon as a ROI is drawn, so a later "
                                "click cannot replace it by accident.")
        self.cmb_roi.currentIndexChanged.connect(self._on_roi_mode_changed)
        col.addWidget(self.cmb_roi)
        self.btn_roi_clear = QtWidgets.QPushButton("Clear ROI")
        self.btn_roi_clear.clicked.connect(self._clear_roi)
        col.addWidget(self.btn_roi_clear)

        col.addSpacing(6)
        col.addWidget(head("Sampling range"))
        # start / end of each channel's range, typed in ms; kept in step with
        # dragging on the waveforms, undo / redo and Clear range.  "—" = no
        # range for that channel (whole recording).
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(4)
        grid.setVerticalSpacing(3)
        grid.addWidget(QtWidgets.QLabel("start (ms)"), 0, 1)
        grid.addWidget(QtWidgets.QLabel("end (ms)"), 0, 2)
        for i, role in enumerate(("Vm", "Ca"), start=1):
            grid.addWidget(QtWidgets.QLabel(role), i, 0)
            pair = []
            for j, which in enumerate(("start", "end"), start=1):
                sp = QtWidgets.QDoubleSpinBox()
                sp.setRange(-1.0, 1e7)
                sp.setDecimals(0)
                sp.setSingleStep(1.0)
                sp.setSpecialValueText("—")
                sp.setValue(-1.0)
                sp.setKeyboardTracking(False)
                sp.setToolTip(
                    f"{role} sampling range {which}, in ms (snapped to whole "
                    "frames). Type a value and press Enter. On the waveform "
                    "you can also drag the start or end line on its own.")
                sp.editingFinished.connect(
                    lambda role=role: self._on_range_spin(role))
                grid.addWidget(sp, i, j)
                pair.append(sp)
            self._range_spins[role] = tuple(pair)
        col.addLayout(grid)
        self.btn_range_clear = QtWidgets.QPushButton("Clear range")
        self.btn_range_clear.clicked.connect(self._clear_range)
        col.addWidget(self.btn_range_clear)

        col.addSpacing(6)
        self.btn_roi_stats = QtWidgets.QPushButton("Analyse ROI → APD/CaTD")
        self.btn_roi_stats.clicked.connect(self._analyse_roi)
        col.addWidget(self.btn_roi_stats)

        # OMAP2014-compatible values are computed alongside the V3 ones; the
        # two settings OMAP2014's compiled code does not reveal are set here
        col.addSpacing(6)
        # OMAP2014 rules for the ROI analysis: the same pixels and beats for
        # Vm and Ca, OMAP2014's durations, none of V4's plausibility checks
        self.chk_o2014_rules = QtWidgets.QCheckBox("OMAP2014 rules")
        self.chk_o2014_rules.setChecked(self._settings().value(
            "analysis/omap2014_rules", True, type=bool))
        self.chk_o2014_rules.setToolTip(
            "On: the ROI analysis works like OMAP2014 -- every ROI pixel is a "
            "point for both Vm and Ca (same pixels, same beats, so the point "
            "counts match), APD/CaTD are computed as OMAP2014 does (window "
            "min/max, AP Foot 40 %, integer frames, and the window's last "
            "frame as the end where the trace does not recover inside the "
            "window) and nothing is rejected as implausible. "
            "Off: V4's own durations, with each camera's tissue mask and the "
            "cycle-length check.")
        self.chk_o2014_rules.toggled.connect(self._on_o2014_rules)
        col.addWidget(self.chk_o2014_rules)
        # the switch above applies the 2014-compatible settings in full --
        # AP Foot 40 %, first rising crossing, window end when there is no
        # end crossing -- reverse-engineered from OMAP2014's own output
        # (see omap2014.py); there is nothing else to set
        o2014.set_compat(True)
        col.addStretch(1)

        # Progress lives here rather than in the status bar, which is easy to
        # miss (and can be clipped on short windows).
        pbar = QtWidgets.QHBoxLayout()
        self.busy_label = QtWidgets.QLabel("")
        self.busy_label.setStyleSheet(
            f"color:{THEME['accent_hi']};font-size:11px;")
        # Fixed width: the status text changes length as work progresses
        # ("reading camera A" → "Vm: removing baseline drift"), and a
        # free-sizing label would shove the progress bar sideways each time.
        self.busy_label.setFixedWidth(BUSY_LABEL_WIDTH)
        pbar.addWidget(self.busy_label)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)    # thin iOS-style bar
        self.progress.setFixedHeight(6)
        self.progress.hide()
        pbar.addWidget(self.progress, stretch=1)
        v.addLayout(pbar)

        # waveforms
        self.wave_fig = Figure(figsize=(9, 4.2), facecolor=THEME["card_bg"])
        self.wave_canvas = FigureCanvas(self.wave_fig)
        v.addWidget(self.wave_canvas, stretch=3)
        # drag a drawn range's start or end line on its own
        self.wave_canvas.mpl_connect("button_press_event",
                                     self._on_wave_edge_press)
        self.wave_canvas.mpl_connect("motion_notify_event",
                                     self._on_wave_edge_motion)
        self.wave_canvas.mpl_connect("button_release_event",
                                     self._on_wave_edge_release)
        return w

    # ---- Maps tab
    def _build_map_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)

        # The map figure lays itself out by hand rather than with tight_layout,
        # and the colour bar has an axes of its own that is created once here.
        # ``figure.colorbar(im, ax=...)`` takes the space for the bar *out of*
        # the axes it is given, by shrinking that axes' position -- and it does
        # so every time it is called.  The map is redrawn on every click, so the
        # image shrank a little with each one.  Drawing into a fixed ``cax``
        # never touches the map's position, so the layout is the same on the
        # hundredth redraw as on the first.
        self.map_fig = Figure(figsize=(5, 5))
        self.map_canvas = FigureCanvas(self.map_fig)
        self.map_ax = self.map_fig.add_axes(self.MAP_AX_RECT)
        self.map_cax = self.map_fig.add_axes(self.MAP_CAX_RECT)
        self.map_canvas.mpl_connect("button_press_event", self._on_map_click)
        splitter.addWidget(self.map_canvas)

        self.tr_fig = Figure(figsize=(5, 5), tight_layout=True)
        self.tr_canvas = FigureCanvas(self.tr_fig)
        self.tr_ax = self.tr_fig.add_subplot(211)
        self.beat_ax = self.tr_fig.add_subplot(212)
        splitter.addWidget(self.tr_canvas)
        splitter.setSizes([700, 640])
        v.addWidget(splitter, stretch=3)

        v.addLayout(self._build_cv_bar())

        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setMaximumHeight(170)
        v.addWidget(self.table, stretch=1)
        return w

    # ---- two-point conduction velocity, on the Maps tab
    def _build_cv_bar(self):
        bar = QtWidgets.QHBoxLayout()
        self.btn_cv = QtWidgets.QPushButton("Measure CV (2 points)")
        self.btn_cv.setCheckable(True)
        self.btn_cv.setToolTip(
            "Click two points on the activation map. The speed is the "
            "distance between them divided by the difference in activation "
            "time, so the line must run ALONG the direction the wave is "
            "travelling — measured across the wavefront the tissue looks "
            "arbitrarily fast. The angle to the local propagation direction "
            "is reported so you can see how well the line is aligned.")
        self.btn_cv.toggled.connect(self._on_cv_mode)
        bar.addWidget(self.btn_cv)

        self.btn_cv_clear = QtWidgets.QPushButton("Clear")
        self.btn_cv_clear.clicked.connect(self._clear_cv)
        bar.addWidget(self.btn_cv_clear)

        bar.addSpacing(14)
        bar.addWidget(QtWidgets.QLabel("Pixel size:"))
        self.sp_px_mm = QtWidgets.QDoubleSpinBox()
        self.sp_px_mm.setDecimals(3)
        self.sp_px_mm.setRange(0.001, 10.0)
        self.sp_px_mm.setSingleStep(0.01)
        self.sp_px_mm.setSuffix(" mm/px")
        self.sp_px_mm.setValue(pipeline.Session.pixel_size_mm)
        self.sp_px_mm.setFixedWidth(110)
        self.sp_px_mm.setToolTip(
            "Spatial resolution of one pixel. This is NOT recorded in the "
            ".rsh header — it depends on the lens and working distance, and "
            "every velocity scales linearly with it, so check it matches the "
            "optics you used. 0.35 mm is the MiCAM Ultima 05 figure from the "
            "methods.")
        self.sp_px_mm.valueChanged.connect(self._on_pixel_size_changed)
        bar.addWidget(self.sp_px_mm)

        bar.addSpacing(14)
        self.lbl_cv = QtWidgets.QLabel("CV: pick two points")
        self.lbl_cv.setStyleSheet(
            f"color:{THEME['text_dim']};font-size:11px;")
        bar.addWidget(self.lbl_cv, stretch=1)
        return bar

    # ---- Calcium signal tab
    def _build_calcium_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        bar = QtWidgets.QHBoxLayout()
        self.btn_ca_analyse = QtWidgets.QPushButton(
            "Analyse calcium kinetics")
        self.btn_ca_analyse.setToolTip(
            "Compute calcium-transient kinetics on the ROI-averaged transient "
            "(whole tissue if no ROI is drawn).  Detect beats first.")
        self.btn_ca_analyse.clicked.connect(self._analyse_calcium)
        bar.addWidget(self.btn_ca_analyse)
        self.lbl_ca_src = QtWidgets.QLabel("")
        self.lbl_ca_src.setStyleSheet(f"color:{THEME['text_dim']};"
                                      "font-size:11px;")
        bar.addStretch(1)
        self.btn_ca_auto_base = QtWidgets.QPushButton("Auto baseline")
        self.btn_ca_auto_base.setToolTip(
            "Put the baseline back on the automatic one: the diastolic level "
            "just before the upstroke (median of 5 frames around the minimum "
            "in the 30 ms before dF/dt max). Hand-placed landmarks are kept.")
        self.btn_ca_auto_base.clicked.connect(
            lambda: self._reset_baseline("Ca"))
        bar.addWidget(self.btn_ca_auto_base)
        self.btn_ca_reset_marks = QtWidgets.QPushButton("Reset all")
        self.btn_ca_reset_marks.setToolTip(
            "Undo every hand-placed landmark and the hand-set baseline, and "
            "go back to the automatic ones.")
        self.btn_ca_reset_marks.clicked.connect(
            lambda: self._reset_landmarks("Ca"))
        bar.addWidget(self.btn_ca_reset_marks)
        self.btn_ca_export = QtWidgets.QPushButton("Open in Excel")
        self.btn_ca_export.setToolTip(
            "Write the table and open it in Excel straight away. The file is "
            "a temporary copy — use Save As in Excel to keep it.")
        self.btn_ca_export.clicked.connect(
            lambda: self._export_calcium(save_as=False))
        bar.addWidget(self.btn_ca_export)
        self.btn_ca_save_as = QtWidgets.QPushButton("Save as…")
        self.btn_ca_save_as.setToolTip(
            "Choose where to write the file instead of opening it.")
        self.btn_ca_save_as.clicked.connect(
            lambda: self._export_calcium(save_as=True))
        bar.addWidget(self.btn_ca_save_as)
        v.addLayout(bar)
        # the source / warning line gets a row of its own: next to the buttons
        # a long warning squeezed them off a laptop screen
        # no word wrap: a wrapping label makes Qt size the window's scroll
        # area by preferred heights, pushing the table off the screen
        self.lbl_ca_src.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                         QtWidgets.QSizePolicy.Preferred)
        v.addWidget(self.lbl_ca_src)

        self.ca_fig = Figure(figsize=(9, 4.4), facecolor=THEME["card_bg"])
        self.ca_canvas = FigureCanvas(self.ca_fig)
        self.ca_ax = self.ca_fig.add_subplot(111)
        # (no hover tooltip on the plot: it covered the waveform; how to drag
        # landmarks and the baseline is in the README)
        self.ca_table = QtWidgets.QTableWidget(0, 0)
        v.addWidget(self._plot_table_splitter(self.ca_canvas, self.ca_fig,
                                              self.ca_table), stretch=1)

        self._ca_result = None            # (t, trace, CaParams)
        self._install_landmark_dragging("Ca")
        return w

    # ---- APD tab (action-potential upstroke duration & APDxx)
    def _build_apd_tab(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)

        bar = QtWidgets.QHBoxLayout()
        self.btn_ap_analyse = QtWidgets.QPushButton("Analyse APD")
        self.btn_ap_analyse.setToolTip(
            "Compute action-potential kinetics (upstroke duration and APDxx) "
            "on the ROI-averaged AP (whole tissue if no ROI is drawn).  "
            "Detect beats first.")
        self.btn_ap_analyse.clicked.connect(self._analyse_apd)
        bar.addWidget(self.btn_ap_analyse)
        self.lbl_ap_src = QtWidgets.QLabel("")
        self.lbl_ap_src.setStyleSheet(f"color:{THEME['text_dim']};"
                                      "font-size:11px;")
        bar.addStretch(1)
        self.btn_ap_auto_base = QtWidgets.QPushButton("Auto baseline")
        self.btn_ap_auto_base.setToolTip(
            "Put the baseline back on the automatic one: the diastolic level "
            "just before the upstroke (median of 5 frames around the minimum "
            "in the 30 ms before dF/dt max). Hand-placed landmarks are kept.")
        self.btn_ap_auto_base.clicked.connect(
            lambda: self._reset_baseline("Vm"))
        bar.addWidget(self.btn_ap_auto_base)
        self.btn_ap_reset_marks = QtWidgets.QPushButton("Reset all")
        self.btn_ap_reset_marks.setToolTip(
            "Undo every hand-placed landmark and the hand-set baseline, and "
            "go back to the automatic ones.")
        self.btn_ap_reset_marks.clicked.connect(
            lambda: self._reset_landmarks("Vm"))
        bar.addWidget(self.btn_ap_reset_marks)
        self.btn_ap_export = QtWidgets.QPushButton("Open in Excel")
        self.btn_ap_export.setToolTip(
            "Write the table and open it in Excel straight away. The file is "
            "a temporary copy — use Save As in Excel to keep it.")
        self.btn_ap_export.clicked.connect(
            lambda: self._export_apd(save_as=False))
        bar.addWidget(self.btn_ap_export)
        self.btn_ap_save_as = QtWidgets.QPushButton("Save as…")
        self.btn_ap_save_as.setToolTip(
            "Choose where to write the file instead of opening it.")
        self.btn_ap_save_as.clicked.connect(
            lambda: self._export_apd(save_as=True))
        bar.addWidget(self.btn_ap_save_as)
        v.addLayout(bar)
        # no word wrap: a wrapping label makes Qt size the window's scroll
        # area by preferred heights, pushing the table off the screen
        self.lbl_ap_src.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                         QtWidgets.QSizePolicy.Preferred)
        v.addWidget(self.lbl_ap_src)

        self.ap_fig = Figure(figsize=(9, 4.4), facecolor=THEME["card_bg"])
        self.ap_canvas = FigureCanvas(self.ap_fig)
        self.ap_ax = self.ap_fig.add_subplot(111)
        self.ap_table = QtWidgets.QTableWidget(0, 0)
        v.addWidget(self._plot_table_splitter(self.ap_canvas, self.ap_fig,
                                              self.ap_table), stretch=1)

        self._ap_result = None            # (t, trace, APParams)
        self._install_landmark_dragging("Vm")
        return w

    def _plot_table_splitter(self, canvas, fig, table):
        """Plot above, table below, with a draggable divider.

        On a 14-inch screen the fixed 3:2 split left the plot too short to
        read; the divider lets the user give either one more room.  The figure
        is re-laid out whenever its canvas changes size, so axis labels and
        the title are not clipped after a resize.
        """
        sp = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        sp.setChildrenCollapsible(False)
        canvas.setMinimumHeight(220)
        table.setMinimumHeight(90)
        sp.addWidget(canvas)
        sp.addWidget(table)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 1)
        sp.setSizes([560, 200])        # starting split; the user can drag it

        def relayout(_ev=None, f=fig, c=canvas):
            try:
                f.tight_layout()
                c.draw_idle()
            except Exception:
                pass
        canvas.mpl_connect("resize_event", relayout)
        return sp

    def _on_tab_changed(self, idx):
        # refresh a kinetics tab when it is opened, if nothing is shown yet
        label = self.tabs.tabText(idx)
        if label.startswith("Calcium") and self.session \
                and self._ca_result is None:
            self._analyse_calcium()
        elif label == "APD" and self.session and self._ap_result is None:
            self._analyse_apd()

    def _dspin(self, lo, hi, step, val):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setSingleStep(step)
        s.setValue(val)
        s.setDecimals(3 if step < 0.1 else 2 if step < 1 else 1)
        return s

    # ------------------------------------------------------------- helpers --
    def _opts(self) -> PreprocessOptions:
        raw = self.chk_raw_mode.isChecked()
        return PreprocessOptions(
            spatial_sigma=0.0 if raw else self.sp_sigma.value(),
            baseline_window_ms=self.sp_base.value(),
            temporal_lowpass_hz=0.0 if raw else self.sp_lp.value(),
            snr_threshold=self.sp_snr.value(),
            st_kernel=self.sp_st_kernel.value(),
            st_passes=0 if raw else self.sp_st_passes.value(),
        )

    def _update_st_label(self):
        if self.chk_raw_mode.isChecked():
            self.lbl_st_eq.setText("raw — no smoothing applied")
            return
        k = self.sp_st_kernel.value()
        n = self.sp_st_passes.value()
        if n <= 0 or k <= 1:
            self.lbl_st_eq.setText("spatiotemporal off")
            return
        sig = equivalent_sigma(k, n)
        extra = ""
        if self.sp_sigma.value() > 0 or self.sp_lp.value() > 0:
            extra = "  (+ extra Gaussian/low-pass)"
        self.lbl_st_eq.setText(
            f"≈ Gaussian σ {sig:.2f} px / frames{extra}")

    def _on_raw_mode(self):
        """Toggle between the configured smoothing and the raw signal."""
        raw = self.chk_raw_mode.isChecked()
        for w in (self.sp_sigma, self.sp_lp, self.sp_st_kernel,
                  self.sp_st_passes):
            w.setEnabled(not raw)
        self._update_st_label()
        if self.rsh_path:
            self._reprocess()

    def _force_letter(self):
        return {0: None, 1: "A", 2: "B"}.get(self.cmb_vm.currentIndex())

    def _polarity(self):
        """{"Vm": None/False/True, "Ca": …} from the polarity combo boxes."""
        table = {0: None, 1: False, 2: True}
        return {"Vm": table[self.cmb_pol_vm.currentIndex()],
                "Ca": table[self.cmb_pol_ca.currentIndex()]}

    def _set_busy(self, busy: bool, msg: str = ""):
        for b in (self.btn_open, self.btn_reprocess, self.btn_beats,
                  self.btn_roi_csv, self.btn_roi_csv_save_as,
                  self.btn_roi_stats, self.btn_channels,
                  self.btn_ca_analyse, self.btn_ca_export,
                  self.btn_ca_save_as,
                  self.btn_ap_analyse, self.btn_ap_export,
                  self.btn_ap_save_as):
            b.setEnabled(not busy)
        self.progress.setVisible(busy)
        if busy:
            self.busy_label.setStyleSheet(
                f"color:{THEME['accent_hi']};font-size:11px;")
            self._set_busy_text(msg)
        else:
            self.busy_label.setStyleSheet(
                f"color:{THEME['accent']};font-size:11px;font-weight:bold;")
            self._set_busy_text(
                "Ready — Analyse is enabled" if self.session else "")
        if msg:
            self.statusBar().showMessage(msg)
        # let the bar actually paint before the work starts
        QtWidgets.QApplication.processEvents()

    def _run_async(self, fn, on_done, msg, with_progress: bool = False):
        """Run ``fn`` off the UI thread.

        With ``with_progress`` the callable receives a ``report(frac, msg)``
        function and the status bar shows a real percentage instead of a
        barber-pole.
        """
        self._set_busy(True, msg)
        self._busy_msg = msg
        if with_progress:
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
        else:
            self.progress.setRange(0, 0)
        worker = Worker(fn, wants_progress=with_progress)
        self._workers.append(worker)

        def _cleanup():
            if worker in self._workers:
                self._workers.remove(worker)

        worker.progress.connect(self._on_progress)
        worker.done.connect(lambda r: (self._async_ok(r, on_done), _cleanup()))
        worker.failed.connect(lambda tb: (self._async_err(tb), _cleanup()))
        worker.start()

    def _set_busy_text(self, text: str):
        """Show status text without letting it resize the progress bar."""
        self.busy_label.setToolTip(text)
        try:
            fm = self.busy_label.fontMetrics()
            text = fm.elidedText(text, QtCore.Qt.ElideRight,
                                 BUSY_LABEL_WIDTH - 8)
        except Exception:               # pragma: no cover - stubbed Qt
            pass
        self.busy_label.setText(text)

    def _on_progress(self, pct, msg):
        if self.progress.maximum() == 0:        # switch out of indeterminate
            self.progress.setRange(0, 100)
        self.progress.setValue(pct)
        base = getattr(self, "_busy_msg", "")
        # the percentage is already drawn inside the bar; repeating it here
        # only made the label longer
        text = f"{base} — {msg}".strip(" —") if msg else base
        self._set_busy_text(text)
        self.statusBar().showMessage(f"{base}  {pct}%  {msg}".strip())

    def _async_ok(self, result, on_done):
        self._set_busy(False, "Done.")
        on_done(result)

    def _async_err(self, tb):
        self._set_busy(False, "Error.")
        self._roi_busy = False
        QtWidgets.QMessageBox.critical(self, "Error", tb)

    def _role_order(self):
        """Roles in display order: Vm first, then Ca."""
        if not self.session:
            return []
        roles = self.session.roles()
        return [r for r in ("Vm", "Ca") if r in roles]

    # ------------------------------------------------- remembered folders ---
    # Recordings and exported workbooks live in different places -- data comes
    # off the rig, results go wherever the user files them -- so they get one
    # remembered folder each.  Qt's file dialog otherwise carries a single
    # "last directory" across every dialog in the program, which meant that
    # saving one spreadsheet moved Open Recording away from the data folder
    # and the next recording had to be navigated to from scratch.
    SETTINGS_ORG = "OMap-Mac"
    SETTINGS_APP = "OMap-Mac-V5"
    _DIR_KEYS = {"recording": "dirs/recording", "export": "dirs/export"}

    def _settings(self):
        return QtCore.QSettings(self.SETTINGS_ORG, self.SETTINGS_APP)

    def _remembered_dir(self, kind: str) -> str:
        """Last folder used for ``kind``, or "" if it no longer exists."""
        path = self._settings().value(self._DIR_KEYS[kind], "", type=str)
        # a folder on an unmounted drive would make the dialog open nowhere
        return path if path and os.path.isdir(path) else ""

    def _remember_dir(self, kind: str, path: str):
        folder = os.path.dirname(os.path.abspath(path))
        if os.path.isdir(folder):
            self._settings().setValue(self._DIR_KEYS[kind], folder)

    # ------------------------------------------- straight-to-Excel export ---
    # An export is nearly always looked at before it is filed: the old flow
    # asked where to put the file first, which meant naming and filing a
    # workbook whose contents had not been seen yet.  So the workbook is
    # written to a scratch folder and handed to Excel immediately; filing it
    # is done from Excel's own Save As, once the numbers have been checked.
    # "Save as…" is still offered next to each export for the batch case.
    def _scratch_path(self, stem: str, ext: str = ".xlsx") -> str:
        """A fresh path in this session's scratch folder.

        The recording name and a timestamp go into the file name: exporting
        the same table from three recordings in a row must produce three
        distinguishable tabs in Excel, not three files called the same thing.
        """
        if self._scratch_dir is None or not os.path.isdir(self._scratch_dir):
            self._scratch_dir = tempfile.mkdtemp(prefix="omap-exports-")
        parts = [stem]
        if self.rsh_path:
            parts.append(os.path.splitext(os.path.basename(self.rsh_path))[0])
        parts.append(time.strftime("%H%M%S"))
        return os.path.join(self._scratch_dir, "_".join(parts) + ext)

    def _open_externally(self, path: str) -> bool:
        """Hand a file to the system's default application for it."""
        ok = QtGui.QDesktopServices.openUrl(
            QtCore.QUrl.fromLocalFile(os.path.abspath(path)))
        if not ok:
            # no spreadsheet application, or the OS refused: the file is
            # perfectly good, so say where it is instead of losing it
            QtWidgets.QMessageBox.information(
                self, "Exported",
                "The workbook could not be opened automatically.\n\n"
                f"It is here:\n{path}")
        return ok

    def _announce_scratch(self, path: str):
        """Say that this file is temporary, because it looks permanent."""
        self.statusBar().showMessage(
            f"Opened {os.path.basename(path)} in Excel — this is a temporary "
            "copy, use Save As in Excel to keep it", 15000)

    SCRATCH_KEEP_DAYS = 7

    @staticmethod
    def _prune_old_scratch(keep_days: int = SCRATCH_KEEP_DAYS):
        """Delete scratch folders from previous runs, once they are stale.

        Deliberately *not* done when the window closes: the workbook we handed
        to Excel is very often still open there, and quitting this program
        first is the normal order of events.  Deleting the file out from under
        Excel would turn an unsaved export into a save error.  A week is long
        enough that anything still wanted has been filed, and the folders are
        in the system temp area, which is cleared periodically anyway.
        """
        root = tempfile.gettempdir()
        cutoff = time.time() - keep_days * 86400
        try:
            names = os.listdir(root)
        except OSError:
            return
        for name in names:
            if not name.startswith("omap-exports-"):
                continue
            path = os.path.join(root, name)
            try:
                if os.path.isdir(path) and os.path.getmtime(path) < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue

    def _carry_over_cursors(self, h: int, w: int):
        """Keep the two crosshairs where they were, if the frame allows it.

        Same reasoning as the ROI: one animal is recorded at several pacing
        cycle lengths, and the traces from those files are only comparable if
        they come from the same spot.  Resetting the cursors to the middle of
        the frame on every load meant re-placing them by eye each time, which
        is both tedious and a source of error no one can see afterwards.

        They are dropped only when they could not mean the same thing anyway:
        a differently sized frame, or nothing placed yet.
        """
        self._cursors_carried_over = False
        fits = (all(c is not None for c in self.cursors)
                and all(0 <= c[0] < h and 0 <= c[1] < w for c in self.cursors))
        if fits:
            self._cursors_carried_over = True
        else:
            # default cursors near the centre of the tissue
            self.cursors = [(h // 2, int(w * 0.45)), (h // 3, int(w * 0.75))]
        if hasattr(self, "lbl_cursor_src"):
            self.lbl_cursor_src.setText(
                "· cursors kept from previous file"
                if self._cursors_carried_over else "")

    # -------------------------------------------------------------- actions --
    def open_dialog(self):
        # start where the last recording was opened from, not wherever the
        # most recent save dialog happened to leave off
        start = self._remembered_dir("recording")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open MiCAM header", start, "MiCAM header (*.rsh)")
        if path:
            self.load(path)

    def load(self, rsh_path):
        self.rsh_path = rsh_path
        # remembered here rather than in the dialog so a recording opened from
        # the command line also sets the folder the next Open starts in
        self._remember_dir("recording", rsh_path)
        opts = self._opts()
        force = self._force_letter()
        polarity = self._polarity()

        def job(report):
            return pipeline.load_dual(rsh_path, opts,
                                      auto_assign=(force is None),
                                      force_vm_letter=force,
                                      polarity=polarity,
                                      progress=report)

        self._run_async(job, self._after_load,
                        f"Loading {os.path.basename(rsh_path)}",
                        with_progress=True)

    def _after_load(self, session):
        self.session = session
        ch = next(iter(session.channels.values()))
        rec = ch.recording
        pair = ", ".join(f"{r}={c.recording.name}"
                         for r, c in session.channels.items())
        # the open recording, front and centre; the details live in the
        # tooltip so the panel stays uncluttered
        base = os.path.basename(self.rsh_path or "")
        self.lbl_file.setText(base or "—")
        self.setWindowTitle(
            f"OMap-Mac V5 — {base}" if base
            else "OMap-Mac V5 — 手動分析 (.rsd)")
        self._pending_info = (
            f"{rec.width}×{rec.height} px · {rec.n_frames} frames · "
            f"{rec.frame_interval_ms:g} ms/frame · "
            f"{rec.duration_ms/1000:.2f} s\n{pair}")
        # Decide mirroring from the images, not from the cam2_mirror header
        # flag: that flag says the acquisition software already corrected the
        # second camera, so applying it again de-registers the two views.
        roles = self._role_order()
        mirror = False
        note = ""
        if len(roles) == 2:
            mc = session.channels[roles[0]].recording.metadata_cols
            ia = session.channels[roles[0]].recording.data.mean(0)[:, mc:]
            ib = session.channels[roles[1]].recording.data.mean(0)[:, mc:]
            straight, mirrored = image_alignment(ia, ib)
            mirror = mirrored > straight
            note = (f"\ncamera alignment r={straight:+.2f} (as recorded) vs "
                    f"{mirrored:+.2f} (mirrored)"
                    f" → mirror {'ON' if mirror else 'OFF'}")
        self.chk_mirror.blockSignals(True)
        self.chk_mirror.setChecked(mirror)
        self.chk_mirror.blockSignals(False)
        self.lbl_align.setText(note.strip())
        self.lbl_file.setToolTip(
            f"{self.rsh_path}\n\n{self._pending_info}{note}")
        self._update_channel_button()

        roles = session.roles()
        self.cmb_show_chan.blockSignals(True)
        self.cmb_show_chan.clear()
        self.cmb_show_chan.addItems(roles)
        self.cmb_show_chan.blockSignals(False)
        self.cmb_ref.blockSignals(True)
        self.cmb_ref.clear()
        self.cmb_ref.addItems(roles[::-1] if "Ca" in roles else roles)
        self.cmb_ref.blockSignals(False)

        h, w = rec.height, rec.width
        self._carry_over_cursors(h, w)
        # the pixel size belongs to the optics, not the file, so the value on
        # screen carries over to the new recording rather than being reset
        session.pixel_size_mm = self._pixel_size_mm()
        self._clear_cv()

        n = rec.n_frames
        for widget in (self.slider, self.sp_frame):
            widget.blockSignals(True)
            widget.setRange(0, n - 1)
            widget.setValue(0)
            widget.blockSignals(False)

        # The ROI is kept between recordings: the usual workflow is one animal
        # measured at several pacing cycle lengths, where the region of
        # interest must stay identical for the results to be comparable.  It
        # is only dropped if the new frame is a different size.
        self._roi_carried_over = False
        if self.roi_mask is not None:
            if self.roi_mask.shape == self._roi_shape_hw():
                self._roi_carried_over = True
            else:
                self.roi_mask = None
                self.roi_shape = None

        # The sampling range, by contrast, is *not* carried over.  It is an
        # absolute time window, so at a different cycle length it would land
        # somewhere arbitrary in the new recording and quietly measure the
        # wrong beat.
        self.time_ranges = {}
        # undo history belongs to the previous recording
        if hasattr(self, "_undo_stack"):
            self._undo_stack.clear()
            self._redo_stack.clear()
        self.roi_results = None
        self._ca_result = None
        self._ap_result = None
        self._after_roi_changed()
        self._update_range_label()

        self._raw_images.clear()
        self._redraw_raw()
        self._detect_beats()
        self._apply_auto_link()

    # ------------------------------------------- link with the automated mode
    # V5: the automated results page can send one file here for fine-tuning
    # (its ROI and its Vm / Ca measurement windows as sampling ranges); the
    # ranges adjusted here go back to the automated page.
    def open_for_auto(self, rsh_path, roi_mask, roi_shape, ranges, beat_ms,
                      label, on_return):
        self._auto_link = {"ranges": dict(ranges), "beat_ms": beat_ms,
                           "label": label, "on_return": on_return,
                           "pending": True}
        self.roi_mask = None if roi_mask is None else roi_mask.copy()
        self.roi_shape = roi_shape
        if hasattr(self, "chk_o2014_rules"):
            self.chk_o2014_rules.setChecked(True)
        self._show_auto_banner()
        if self.rsh_path == rsh_path and self.session is not None:
            self._after_roi_changed(carried_over=False)
            self._apply_auto_link()
        else:
            self.load(rsh_path)

    def _apply_auto_link(self):
        link = getattr(self, "_auto_link", None)
        if not link or not link.get("pending") or not self.session:
            return
        link["pending"] = False
        self.time_ranges = {r: tuple(v) for r, v in link["ranges"].items()
                            if r in self.session.channels}
        self._update_range_label()
        self._draw_range_shading()
        try:
            self.cmb_window.setCurrentText("500 ms")
            fi = next(iter(self.session.channels.values())).processed.frame_interval_ms
            self.slider.setValue(int(round(link["beat_ms"] / fi)))
        except Exception:
            pass
        self._draw_waveforms()
        self._draw_range_shading()
        self.raw_canvas.draw_idle()
        self.statusBar().showMessage(
            "從自動化分析開啟：調整 Vm / Ca 的取樣範圍（拖曳起點、終點或輸入毫秒數），"
            "完成後按上方「套用並返回自動化」。", 15000)

    def _show_auto_banner(self):
        """A small tag in the navigation bar while a file from the automated
        mode is being fine-tuned: what it is, and the two ways back."""
        link = getattr(self, "_auto_link", None)
        if not hasattr(self, "_auto_banner"):
            tag = appearance.GlassPill(flat=True)
            dot = QtWidgets.QLabel("●")
            dot.setStyleSheet(f"color:{THEME['accent']};font-size:10px;"
                              "background:transparent;")
            self._auto_banner_lbl = QtWidgets.QLabel("")
            self._auto_banner_lbl.setStyleSheet(
                f"color:{THEME['text']};font-size:13px;font-weight:600;"
                "background:transparent;")
            b_back = appearance.GlassButton("返回", height=28, flat=True, font_px=13)
            b_back.setToolTip("回到自動化分析，不套用")
            b_back.clicked.connect(lambda: self._finish_auto_link(False))
            b_ok = appearance.GlassButton("✓ 套用", tint=THEME["accent"], height=28,
                                          flat=True, font_px=13)
            b_ok.setToolTip("把 Vm / Ca 取樣範圍的起點與終點帶回自動化分析")
            b_ok.clicked.connect(lambda: self._finish_auto_link(True))
            lay = tag.layout()
            lay.addWidget(dot)
            lay.addWidget(self._auto_banner_lbl)
            lay.addSpacing(4)
            lay.addWidget(b_back)
            lay.addWidget(b_ok)
            self._nav.addWidget(tag, 0, 2, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self._auto_banner = tag
        if link:
            self._auto_banner_lbl.setText(f"自動化　{link['label']}")
            self._auto_banner_lbl.setToolTip(
                "從自動化分析開啟。按「✓ 套用」帶回：Vm / Ca 取樣範圍的起點與終點"
                "（任何分頁皆可），以及在 Calcium / APD 分頁手動移動的 landmark"
                "（peak、t0、CaD/APD 各點、基線）所改變的參數。")
            self._auto_banner.show()
        else:
            self._auto_banner.hide()

    def _finish_auto_link(self, apply):
        link = getattr(self, "_auto_link", None)
        self._auto_link = None
        if hasattr(self, "_auto_banner"):
            self._auto_banner.hide()
        if link and link.get("on_return"):
            link["on_return"](dict(self.time_ranges) if apply else None,
                              self._hand_kinetics() if apply else None)

    def _hand_kinetics(self):
        """Landmarks moved by hand on the Calcium / APD tabs:
        ``{role: {"params": CaParams/APParams, "touched": [mark names]}}``."""
        out = {}
        for role, res in (("Vm", getattr(self, "_ap_result", None)),
                          ("Ca", getattr(self, "_ca_result", None))):
            if not res or len(res) < 3 or res[2] is None:
                continue
            p = res[2]
            touched = sorted((getattr(p, "manual", None) or {}).keys())
            if getattr(p, "baseline_manual", False):
                touched.append("baseline")
            if touched:
                out[role] = {"params": p, "touched": touched}
        return out

    def _reprocess(self):
        if self.rsh_path:
            self.load(self.rsh_path)

    def _detect_beats(self):
        if not self.session:
            return
        ref = self.cmb_ref.currentText() or self.session.roles()[0]
        pipeline.detect_session_beats(
            self.session, reference_role=ref,
            min_cycle_ms=self.sp_cycle.value(),
            prominence_frac=self.sp_prom.value())
        n = len(self.session.beats)
        cl = self.session.cycle_length_ms
        self.lbl_beats.setText(
            f"{n} beats · CL {cl:.0f} ms" if n else "no beats found")
        self.sp_beat.blockSignals(True)
        self.sp_beat.setRange(0, max(0, n - 1))
        self.sp_beat.setValue(n // 2 if n else 0)
        self.sp_beat.blockSignals(False)
        self._draw_waveforms()
        self._compute_maps()

    def _on_beat_changed(self):
        # jump the slider to the selected beat, then recompute maps
        if self.session and len(self.session.beats):
            idx = min(self.sp_beat.value(), len(self.session.beats) - 1)
            self.slider.setValue(int(self.session.beats[idx]))
        self._compute_maps()

    def _compute_maps(self):
        if not self.session or len(self.session.beats) == 0:
            return
        idx = self.sp_beat.value()
        frame = int(self.session.beats[min(idx, len(self.session.beats) - 1)])
        session = self.session

        def job(report):
            report(0.1, "computing maps")
            pipeline.compute_session_maps(session, beat_frame=frame)
            report(1.0, "done")
            return session

        self._run_async(job, self._after_maps, "Computing maps",
                        with_progress=True)

    def _after_maps(self, session):
        self.session = session
        self._draw_map()
        self._draw_trace()
        self._fill_table()

    # ------------------------------------------------------- raw image view --
    def _display_stack(self, role):
        """Return the (T,H,W) array to display for a channel."""
        ch = self.session.channels[role]
        if self.cmb_disp.currentIndex() == 0:
            return ch.recording.data
        return ch.processed.dff

    def _meta_cols(self, role) -> int:
        """Left-edge columns holding the embedded timestamp (not tissue)."""
        rec = self.session.channels[role].recording
        stack = self._display_stack(role)
        # the processed stack may be spatially binned
        scale = stack.shape[2] / rec.width if rec.width else 1.0
        return int(rec.metadata_cols * scale)

    def _mirrored(self, role) -> bool:
        return self.chk_mirror.isChecked() and role == self._role_order()[-1]

    def _extent(self, role, width):
        """Image extent in true pixel coordinates; flipped when mirrored.

        Using the extent (rather than flipping the array) keeps click
        coordinates in the recording's own column numbering.
        """
        mc = self._meta_cols(role)
        left, right = mc - 0.5, width - 0.5
        if self._mirrored(role):
            left, right = right, left
        return (left, right, self._img_height(role) - 0.5, -0.5)

    def _img_height(self, role):
        return self._display_stack(role).shape[1]

    def _frame_image(self, role, frame):
        """Cropped frame (metadata columns removed) plus contrast limits."""
        stack = self._display_stack(role)
        f = int(np.clip(frame, 0, stack.shape[0] - 1))
        mc = self._meta_cols(role)
        img = stack[f][:, mc:]
        if self.cmb_disp.currentIndex() == 0:
            lo, hi = np.percentile(img, (1, 99))
            if hi <= lo:
                lo, hi = float(img.min()), float(img.max()) or 1.0
        else:
            lim = np.percentile(np.abs(img), 99) or 1.0
            lo, hi = -lim, lim
        return img, lo, hi

    @_timed_method("_redraw_raw")
    def _redraw_raw(self):
        self.raw_fig.clear()
        self._raw_images.clear()
        if not self.session:
            self.raw_canvas.draw()
            return
        roles = self._role_order()
        frame = self.slider.value()
        for i, role in enumerate(roles):
            ax = self.raw_fig.add_subplot(1, len(roles), i + 1)
            img, lo, hi = self._frame_image(role, frame)
            width = self._display_stack(role).shape[2]
            im = ax.imshow(img, cmap="gray", vmin=lo, vmax=hi,
                           interpolation="nearest", aspect="equal",
                           extent=self._extent(role, width))
            name = self.session.channels[role].recording.name
            suffix = "  (mirrored)" if self._mirrored(role) else ""
            ax.set_title(f"{role}  ({name}){suffix}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            self._raw_images[role] = (im, ax)
        self._draw_cursor_markers()
        self.raw_fig.tight_layout()
        self._roi_patches = []
        self._draw_roi_outline()
        self._install_roi_selectors()
        self.raw_canvas.draw()

    def _draw_cursor_markers(self):
        """(Re)create the cursor artists and remember them for fast moves."""
        self._cursor_artists = {}
        for role, (im, ax) in self._raw_images.items():
            for ln in list(ax.lines):
                ln.remove()
            for i, cur in enumerate(self.cursors):
                if cur is None:
                    continue
                y, x = cur
                # dark halo underneath keeps a light cursor visible on bright
                # tissue and a dark one visible on background
                halo, = ax.plot(x, y, "+", color="#000000", ms=17, mew=4.5,
                                alpha=0.75)
                main, = ax.plot(x, y, "+", color=CURSOR_COLORS[i], ms=14,
                                mew=2)
                self._cursor_artists[(role, i)] = (halo, main)

    def _move_cursor_markers(self, idx):
        """Move one cursor's markers without rebuilding the figure."""
        cur = self.cursors[idx]
        if cur is None:
            return
        y, x = cur
        for role, _ in self._raw_images.items():
            pair = self._cursor_artists.get((role, idx))
            if not pair:
                continue
            for artist in pair:
                artist.set_data([x], [y])

    @_timed_method("_update_frame")
    def _update_frame(self):
        """Fast update of the displayed frame (no full redraw)."""
        if not self.session or not self._raw_images:
            self._redraw_raw()
            return
        for role, (im, ax) in self._raw_images.items():
            img, lo, hi = self._frame_image(role, self.slider.value())
            im.set_data(img)
            if self.cmb_disp.currentIndex() == 1:
                im.set_clim(lo, hi)
        # move the existing cursor artists; rebuilding them on every frame
        # made scrubbing and playback crawl
        if self._cursor_artists:
            for i in range(len(self.cursors)):
                self._move_cursor_markers(i)
        else:
            self._draw_cursor_markers()
        self.raw_canvas.draw_idle()

    def _on_slider(self, value):
        ch = next(iter(self.session.channels.values())) if self.session else None
        if ch:
            self.lbl_time.setText(
                f"{value * ch.processed.frame_interval_ms:.1f} ms")
        self.sp_frame.blockSignals(True)
        self.sp_frame.setValue(value)
        self.sp_frame.blockSignals(False)
        self._update_frame()
        self._move_time_marker()

    def _step_time(self, delta_ms: float):
        """Move the time cursor by a fixed number of milliseconds."""
        if not self.session:
            return
        ch = next(iter(self.session.channels.values()))
        frames = int(round(delta_ms / ch.processed.frame_interval_ms))
        target = self.slider.value() + frames
        self.slider.setValue(int(np.clip(target, self.slider.minimum(),
                                         self.slider.maximum())))

    def _toggle_play(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.btn_play.setText("▶ PLAY")
        else:
            self.play_timer.start(33)           # ~30 fps refresh
            self.btn_play.setText("■ STOP")

    def _advance_frame(self):
        if not self.session:
            self.play_timer.stop()
            return
        step = self.sp_speed.value()
        nxt = self.slider.value() + step
        if nxt > self.slider.maximum():
            nxt = 0
        self.slider.setValue(nxt)

    # ---- direct cursor manipulation on the raw images
    PICK_RADIUS_PX = 10          # grab distance, in image pixels

    def _event_pixel(self, event):
        """Image (y, x) under the mouse, or None if outside the raw axes.

        The images are drawn with an extent in true pixel coordinates (which
        already accounts for mirroring), so the event data coordinates can be
        used directly for either camera.
        """
        if not self.session or event.xdata is None or event.ydata is None:
            return None
        if not any(event.inaxes is ax for _, ax in self._raw_images.values()):
            return None
        return int(round(event.ydata)), int(round(event.xdata))

    def _nearest_cursor(self, y, x):
        """Index of the cursor within the grab radius, else None."""
        return nearest_cursor(self.cursors, y, x, self.PICK_RADIUS_PX)

    # ---- region of interest -------------------------------------------- #
    def _roi_shape_hw(self):
        """(H, W) of the analysed image, which the ROI mask must match."""
        role = self._role_order()[0]
        return self.session.channels[role].processed.dff.shape[1:]

    def _on_roi_mode_changed(self, *_):
        self._install_roi_selectors()

    def _install_roi_selectors(self):
        """Attach the chosen ROI widget to every raw image axis."""
        for sel in self._roi_selectors.values():
            try:
                sel.set_active(False)
                sel.disconnect_events()
            except Exception:
                pass
        self._roi_selectors = {}
        if not self.session or not self._raw_images:
            return
        mode = self.cmb_roi.currentIndex()
        if mode == 0:
            self.raw_canvas.draw_idle()
            return
        for role, (im, ax) in self._raw_images.items():
            if mode == 1:
                sel = EllipseSelector(
                    ax, self._make_ellipse_cb(),
                    useblit=USE_BLIT, button=[1], interactive=False,
                    props=dict(facecolor="none", edgecolor=ROI_COLOR,
                               linewidth=1.5))
            else:
                sel = LassoSelector(
                    ax, self._make_lasso_cb(), button=[1], useblit=USE_BLIT,
                    props=dict(color=ROI_COLOR, linewidth=1.5))
            self._roi_selectors[role] = sel
        self.raw_canvas.draw_idle()

    def _make_ellipse_cb(self):
        def cb(eclick, erelease):
            if eclick.xdata is None or erelease.xdata is None:
                return
            x0, x1 = sorted((eclick.xdata, erelease.xdata))
            y0, y1 = sorted((eclick.ydata, erelease.ydata))
            cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            rx, ry = (x1 - x0) / 2.0, (y1 - y0) / 2.0
            if rx < 0.5 or ry < 0.5:
                return
            self._push_undo("roi")
            self.roi_shape = ("ellipse", (cy, cx, ry, rx))
            self.roi_mask = ellipse_mask(self._roi_shape_hw(), cy, cx, ry, rx)
            self._after_roi_changed(carried_over=False)
            self._leave_roi_mode()
        return cb

    def _make_lasso_cb(self):
        def cb(verts):
            if len(verts) < 3:
                return
            self._push_undo("roi")
            self.roi_shape = ("poly", list(verts))
            self.roi_mask = polygon_mask(self._roi_shape_hw(), verts)
            self._after_roi_changed(carried_over=False)
            self._leave_roi_mode()
        return cb

    def _leave_roi_mode(self):
        """Drop back to ``Off (move cursors)`` once a ROI has been drawn.

        Drawing a region is a one-off act, but the tool used to stay armed
        afterwards, so the next click on the image -- to move a cursor, or
        simply a misplaced one -- silently replaced the ROI that had just been
        drawn.  Losing a carefully placed region to a stray click is not
        something the user can see happening, which is what makes it worth
        preventing rather than merely undoing.

        The switch is deferred to the next event-loop turn: this runs from
        inside the selector's own callback, and tearing that selector down
        while it is still dispatching would pull the object out from under it.
        """
        QtCore.QTimer.singleShot(0, self._roi_mode_off)

    def _roi_mode_off(self):
        if self.cmb_roi.currentIndex() == 0:
            return
        self.cmb_roi.setCurrentIndex(0)     # re-installs the selectors
        self.statusBar().showMessage(
            "ROI set — back to cursor mode. Choose a ROI tool again to redraw "
            "it, or Clear ROI to remove it.", 6000)

    def _after_roi_changed(self, carried_over=None):
        if carried_over is not None:
            self._roi_carried_over = carried_over
        n = int(self.roi_mask.sum()) if self.roi_mask is not None else 0
        tissue = 0
        if self.roi_mask is not None and self.session:
            role = self._role_order()[0]
            tissue = int((self.roi_mask &
                          self.session.channels[role].processed.mask).sum())
        if n:
            kept = " · kept from previous file" \
                if getattr(self, "_roi_carried_over", False) else ""
            kept = "\nkept from previous file" if kept else ""
            self.lbl_roi.setText(f"ROI  {n} px · {tissue} on tissue{kept}")
        else:
            self.lbl_roi.setText("no ROI")
        self._draw_roi_outline()

    def _draw_roi_outline(self):
        for p in self._roi_patches:
            try:
                p.remove()
            except Exception:
                pass
        self._roi_patches = []
        if self.roi_shape is None:
            self.raw_canvas.draw_idle()
            return
        kind, params = self.roi_shape
        for role, (im, ax) in self._raw_images.items():
            if kind == "ellipse":
                cy, cx, ry, rx = params
                patch = Ellipse((cx, cy), 2 * rx, 2 * ry, fill=False,
                                edgecolor=ROI_COLOR, lw=1.6)
            else:
                patch = Polygon(np.asarray(params), closed=True, fill=False,
                                edgecolor=ROI_COLOR, lw=1.6)
            ax.add_patch(patch)
            self._roi_patches.append(patch)
        self.raw_canvas.draw_idle()

    def _clear_roi(self):
        if self.roi_mask is not None:
            self._push_undo("roi")
        self.roi_mask = None
        self.roi_shape = None
        for sel in self._roi_selectors.values():
            try:
                sel.set_active(False)
            except Exception:
                pass
        self._install_roi_selectors()
        self._after_roi_changed()

    def _on_raw_press(self, event):
        if self.cmb_roi.currentIndex() != 0:
            return                      # a ROI tool owns the mouse
        px = self._event_pixel(event)
        if px is None:
            return
        y, x = px
        idx = self._nearest_cursor(y, x)
        if idx is None:
            # empty spot: move the currently selected cursor here
            idx = self.active_cursor
        self._dragging = idx
        self.active_cursor = idx

        self.cursors[idx] = (y, x)
        self._last_drag_px = (y, x)
        self._move_cursor_markers(idx)
        self.raw_canvas.draw_idle()
        self._draw_waveforms()

    def _on_raw_motion(self, event):
        if self._dragging is None:
            return
        px = self._event_pixel(event)
        if px is None or px == self._last_drag_px:
            return
        self._last_drag_px = px
        idx = self._dragging
        self.cursors[idx] = px
        self._move_cursor_markers(idx)
        self.raw_canvas.draw_idle()
        # live waveform update: only the dragged cursor's panel is refreshed
        self._update_wave_panel(idx)

    def _on_raw_release(self, event):
        if self._dragging is None:
            return
        self._dragging = None
        self._last_drag_px = None
        # full redraw restores labels, legend and axis limits
        self._draw_waveforms()

    # -------------------------------------------------------- waveform view --
    def _cursor_traces(self, cur):
        """Return {role: (time_ms, trace)} for one cursor position."""
        out = {}
        if cur is None or not self.session:
            return out
        y, x = cur
        for role in self._role_order():
            ch = self.session.channels[role]
            proc = ch.processed
            yy = int(np.clip(y, 0, proc.dff.shape[1] - 1))
            xx = int(np.clip(x, 0, proc.dff.shape[2] - 1))
            tr = proc.dff[:, yy, xx].astype(float)
            out[role] = (proc.time_axis(), tr)
        return out

    # Map figure layout, as [left, bottom, width, height] fractions.  Fixed so
    # that redrawing cannot move anything; the gap above the map leaves room
    # for the title.
    MAP_AX_RECT = (0.10, 0.07, 0.72, 0.84)
    MAP_CAX_RECT = (0.855, 0.07, 0.04, 0.84)

    CURSOR_STACK_GAP = 1.8       # vertical spacing between stacked cursors

    def _cursor_offset(self, cursor_idx: int) -> float:
        """Vertical offset applied to a cursor's trace within a panel."""
        if not self.chk_offset.isChecked() or not self.chk_norm.isChecked():
            return 0.0
        return -self.CURSOR_STACK_GAP * cursor_idx

    @_timed_method("_draw_waveforms")
    def _draw_waveforms(self):
        """One panel per channel; both cursors are drawn in each panel."""
        self.wave_fig.clear()
        self._frame_lines = []
        self._wave_lines = {}          # (role, cursor_idx) -> (line, offset)
        self._wave_axes = []
        if not self.session:
            self.wave_canvas.draw()
            return

        roles = self._role_order()
        axes = np.atleast_1d(self.wave_fig.subplots(len(roles), 1,
                                                    sharex=True))
        normed = self.chk_norm.isChecked()
        beats = self.session.beats if len(self.session.beats) else None
        fi = self.session.channels[roles[0]].processed.frame_interval_ms

        for ax, role in zip(axes, roles):
            self._wave_axes.append(ax)
            ax.set_facecolor(THEME["plot_bg"])
            ax.tick_params(colors=THEME["text_dim"], labelsize=8)
            for sp in ax.spines.values():
                sp.set_color(THEME["border_soft"])
            # Vertical reference lines on a fixed 100 ms pitch so a duration
            # can be read straight off the plot.  They are minor ticks: the
            # labelled major ticks stay on an automatic, readable interval,
            # which matters when the whole recording is in view.
            ax.xaxis.set_minor_locator(MultipleLocator(REF_GRID_MS))
            ax.grid(True, axis="x", which="minor",
                    color=THEME["grid_minor"], lw=0.5, alpha=0.85)
            ax.grid(True, axis="x", which="major",
                    color=THEME["grid_major"], lw=0.9, alpha=0.9)
            ax.grid(False, axis="y")

            plotted = False
            for c_idx, cur in enumerate(self.cursors):
                data = self._cursor_traces(cur)
                if role not in data:
                    continue
                t, tr = data[role]
                if normed:
                    tr = _normalise(tr, beats=beats)
                off = self._cursor_offset(c_idx)
                if self.chk_raw.isChecked():
                    # unsmoothed version of the same pixel, drawn behind
                    ch = self.session.channels[role]
                    raw = unsmoothed_pixel_trace(
                        ch.recording.data, cur[0], cur[1],
                        ch.processed.inverted, ch.processed.fps,
                        self.sp_base.value())
                    if normed:
                        raw = _normalise(raw, beats=beats)
                    ax.plot(t, raw + off, lw=0.6, color="#777777",
                            alpha=0.8, zorder=1,
                            label=f"Cursor {c_idx+1} unsmoothed")
                if normed and self.chk_offset.isChecked():
                    # faint zero line so each stacked trace has a visible
                    # baseline to be read against
                    ax.axhline(off, color=CURSOR_COLORS[c_idx], lw=0.5,
                               alpha=0.25)
                line, = ax.plot(t, tr + off, lw=0.9,
                                color=CURSOR_COLORS[c_idx],
                                label=f"Cursor {c_idx+1} {cur}")
                self._wave_lines[(role, c_idx)] = (line, off)
                plotted = True

            n_traces = len(self.cursors)
            if not plotted:
                ax.text(0.5, 0.5, "Click an image to place a cursor",
                        color=THEME["text_dim"], ha="center", transform=ax.transAxes)
                continue

            if normed:
                lowest = min(self._cursor_offset(i)
                             for i in range(n_traces))
                ax.set_ylim(lowest - 0.55, 1.85)
            # the channel is now the panel identity
            ax.set_ylabel(role, fontsize=11, color=THEME["text"], fontweight="bold")
            ax.legend(loc="upper right", fontsize=7, facecolor=THEME["legend_bg"],
                      labelcolor="w", framealpha=0.6)

            if beats is not None and len(beats) and self.chk_beats.isChecked():
                # one LineCollection instead of one Line2D per beat, and in
                # axes coordinates so the marks always span the panel
                ax.vlines(np.asarray(beats) * fi, 0, 1,
                          transform=ax.get_xaxis_transform(),
                          color=THEME["beat_mark"], lw=0.4, alpha=0.5, zorder=0)
            self._frame_lines.append(ax.axvline(0, color="red", lw=1.2))

        axes[-1].set_xlabel("time (ms)", fontsize=8)
        self.wave_fig.tight_layout()
        self._install_span_selectors(axes, roles)
        self._draw_range_shading()
        self._apply_window()
        self.wave_canvas.draw()

    # ---- sampling range (start / end markers on the waveforms) ---------- #
    def _install_span_selectors(self, axes, roles=None):
        """Let the user drag a start/end sampling range on any panel.

        Old selectors must be disconnected first: they register callbacks on
        the *canvas*, which survive ``figure.clear()``.  Leaving them attached
        made every redraw add another live selector, so after a few redraws
        each mouse event was handled dozens of times and the UI crawled.
        """
        for sel in self._span_selectors:
            try:
                sel.set_active(False)
                sel.disconnect_events()
            except Exception:
                pass
        self._span_selectors = []
        roles = roles or self._role_order()
        for ax, role in zip(axes, roles):
            # interactive=False: no persistent draggable handles, and the
            # callback fires once on mouse release.  Interactive handles kept
            # re-rendering the (expensive) waveform canvas on every motion
            # event, which is what made selection feel sluggish.
            sel = _RangeSpan(
                ax, self._make_span_cb(role), "horizontal",
                useblit=USE_BLIT, interactive=False,
                props=dict(facecolor=THEME["range_mark"], alpha=0.20),
                blocked=self._span_blocked)
            self._span_selectors.append(sel)

    def _make_span_cb(self, role):
        """Each panel selects the window for its own channel."""
        def cb(t0, t1):
            if t1 - t0 < 1e-6:
                return
            a, b = self._snap_ms(min(t0, t1)), self._snap_ms(max(t0, t1))
            if b - a < self._frame_ms():
                return
            self._push_undo("range")
            self.time_ranges[role] = (a, b)
            self._update_range_label()
            self._draw_range_shading()
            self.wave_canvas.draw_idle()
        return cb

    # ---- range editing: frame snapping, edge dragging, typed values ------ #
    def _frame_ms(self) -> float:
        roles = self._role_order()
        if not roles:
            return 1.0
        fi = self.session.channels[roles[0]].processed.frame_interval_ms
        return float(fi) if fi and np.isfinite(fi) and fi > 0 else 1.0

    def _rec_duration_ms(self) -> float:
        roles = self._role_order()
        if not roles:
            return float("inf")
        p = self.session.channels[roles[0]].processed
        return float((p.dff.shape[0] - 1) * p.frame_interval_ms)

    def _snap_ms(self, t) -> float:
        """Clamp to the recording and round to a whole frame."""
        dt = self._frame_ms()
        t = min(max(float(t), 0.0), self._rec_duration_ms())
        return float(round(t / dt) * dt)

    def _edge_at(self, event):
        """(role, "start"|"end", ax) of the range edge under the pointer."""
        if event is None or event.inaxes not in self._wave_axes:
            return None
        roles = self._role_order()
        i = self._wave_axes.index(event.inaxes)
        if i >= len(roles):
            return None
        role = roles[i]
        rng = self.time_ranges.get(role)
        if rng is None:
            return None
        ax = event.inaxes
        best = None
        for which, t in (("start", rng[0]), ("end", rng[1])):
            xpix = ax.transData.transform((t, 0.0))[0]
            d = abs(xpix - event.x)
            if d <= RANGE_EDGE_GRAB_PX and (best is None or d < best[0]):
                best = (d, which)
        return (role, best[1], ax) if best else None

    def _span_blocked(self, event):
        """The span selector stands aside while an edge is being dragged and
        for a press that lands on an edge."""
        if self._edge_drag is not None:
            return True
        return (getattr(event, "name", "") == "button_press_event"
                and getattr(event, "button", None) == 1
                and self._edge_at(event) is not None)

    def _set_wave_cursor(self, on):
        if on == self._edge_hover:
            return
        self._edge_hover = on
        try:
            if on:
                self.wave_canvas.setCursor(QtCore.Qt.SizeHorCursor)
            else:
                self.wave_canvas.unsetCursor()
        except Exception:
            pass

    def _on_wave_edge_press(self, event):
        if getattr(event, "button", None) != 1 or not self.session:
            return
        hit = self._edge_at(event)
        if hit is None:
            return
        self._push_undo("range")
        self._edge_drag = hit

    def _on_wave_edge_motion(self, event):
        if self._edge_drag is None:
            self._set_wave_cursor(self._edge_at(event) is not None)
            return
        role, which, ax = self._edge_drag
        x = ax.transData.inverted().transform((event.x, event.y))[0]
        t = self._snap_ms(x)
        dt = self._frame_ms()
        t0, t1 = self.time_ranges[role]
        if which == "start":
            t0 = min(t, t1 - dt)
        else:
            t1 = max(t, t0 + dt)
        if (t0, t1) != self.time_ranges[role]:
            self.time_ranges[role] = (t0, t1)
            self._update_range_label()
            self._draw_range_shading()
            self.wave_canvas.draw_idle()

    def _on_wave_edge_release(self, event):
        if self._edge_drag is None:
            return
        role, which, _ = self._edge_drag
        self._edge_drag = None
        self._set_wave_cursor(self._edge_at(event) is not None)
        t0, t1 = self.time_ranges.get(role, (np.nan, np.nan))
        self.statusBar().showMessage(
            f"{role} range {t0:.0f}–{t1:.0f} ms ({which} moved)", 4000)

    def _on_range_spin(self, role):
        """A start or end typed in the Sampling range box."""
        if not self.session or role not in self._role_order():
            self._sync_range_spins()
            return
        s0, s1 = self._range_spins[role]
        a, b = float(s0.value()), float(s1.value())
        old = self.time_ranges.get(role)
        if a < 0 and b < 0:
            new = None
        else:
            a = self._snap_ms(0.0 if a < 0 else a)
            b = self._snap_ms(self._rec_duration_ms() if b < 0 else b)
            if b - a < self._frame_ms():
                self.statusBar().showMessage(
                    f"{role}: the end must come after the start", 5000)
                self._sync_range_spins()
                return
            new = (a, b)
        if new == old:
            self._sync_range_spins()
            return
        self._push_undo("range")
        if new is None:
            self.time_ranges.pop(role, None)
        else:
            self.time_ranges[role] = new
        self._update_range_label()
        self._draw_range_shading()
        self.wave_canvas.draw_idle()

    def _sync_range_spins(self):
        roles = self._role_order()
        for role, (s0, s1) in self._range_spins.items():
            rng = self.time_ranges.get(role)
            for sp, v in ((s0, rng[0] if rng else -1.0),
                          (s1, rng[1] if rng else -1.0)):
                try:
                    sp.blockSignals(True)
                    sp.setValue(float(v))
                    sp.blockSignals(False)
                    sp.setEnabled(role in roles)
                except Exception:
                    pass

    def _beats_in_range(self, rng=None):
        """How many detected beats fall inside a sampling range."""
        if self.session is None or not len(self.session.beats):
            return 0
        if rng is None:
            return int(len(self.session.beats))
        fi = self.session.channels[
            self._role_order()[0]].processed.frame_interval_ms
        times = self.session.beats * fi
        return int(((times >= rng[0]) & (times <= rng[1])).sum())

    def _update_range_label(self):
        self._sync_range_spins()
        parts = []
        for role in self._role_order():
            rng = self.time_ranges.get(role)
            if rng is None:
                parts.append(f"{role}  whole recording")
                continue
            t0, t1 = rng
            n = self._beats_in_range(rng)
            what = "single transient" if n < 2 else f"{n} beats"
            parts.append(f"{role}  {t0:.0f}–{t1:.0f} ms · {what}")
        self.lbl_range.setStyleSheet(BADGE_RANGE)
        self.lbl_range.setText("\n".join(parts) if parts
                               else "whole recording")

    def _draw_range_shading(self):
        for p in self._span_patches:
            try:
                p.remove()
            except Exception:
                pass
        self._span_patches = []
        for ax, role in zip(self._wave_axes, self._role_order()):
            rng = self.time_ranges.get(role)
            if rng is None:
                continue
            t0, t1 = rng
            self._span_patches.append(
                ax.axvspan(t0, t1, color=THEME["range_mark"], alpha=0.12, zorder=0))
            for t in (t0, t1):
                self._span_patches.append(
                    ax.axvline(t, color=THEME["range_mark"], lw=1.4, ls="--"))

    def _clear_range(self):
        if self.time_ranges:
            self._push_undo("range")
        self.time_ranges = {}
        for sel in self._span_selectors:
            try:
                sel.set_visible(False)
                sel.update()
            except Exception:
                pass
        self._update_range_label()
        self._draw_range_shading()
        self.wave_canvas.draw_idle()

    def _update_wave_panel(self, idx):
        """Refresh one cursor's traces, in every channel panel, during a drag.

        With the panels grouped by channel a single cursor now appears in all
        of them, so its line is updated in each.
        """
        if not self._wave_lines:
            self._draw_waveforms()
            return
        data = self._cursor_traces(self.cursors[idx])
        if not data:
            return
        normed = self.chk_norm.isChecked()
        beats = self.session.beats if len(self.session.beats) else None
        for (role, c_idx), (line, offset) in self._wave_lines.items():
            if c_idx != idx or role not in data:
                continue
            _, tr = data[role]
            if normed:
                tr = _normalise(tr, beats=beats)
            line.set_ydata(tr + offset)
            line.set_label(f"Cursor {c_idx+1} {self.cursors[idx]}")
        for ax in self._wave_axes:
            if ax.get_legend() is not None:
                ax.legend(loc="upper right", fontsize=7, facecolor=THEME["legend_bg"],
                          labelcolor="w", framealpha=0.6)
        self.wave_canvas.draw_idle()

    def _window_ms(self) -> float:
        """Requested X-axis span in ms; 0 means the whole recording."""
        text = self.cmb_window.currentText().strip().lower()
        if not text or text.startswith("full"):
            return 0.0
        digits = "".join(c for c in text if c.isdigit() or c == ".")
        try:
            return max(0.0, float(digits))
        except ValueError:
            return 0.0

    def _step_xscale(self, delta_ms: float):
        """Widen or narrow the visible span by a fixed amount."""
        cur = self._window_ms()
        if cur <= 0 and self.session:          # currently "Full"
            ch = next(iter(self.session.channels.values()))
            cur = ch.processed.dff.shape[0] * ch.processed.frame_interval_ms
        elif cur <= 0:
            cur = 1000.0
        new = max(100.0, cur + delta_ms)
        self.cmb_window.setCurrentText(f"{int(round(new))} ms")

    def _on_window_changed(self, *_):
        if not self.session:
            return
        self._apply_window()
        self.wave_canvas.draw_idle()

    def _apply_window(self):
        """Limit the x-range to a window centred on the current frame."""
        if not self.session or not self.wave_fig.axes:
            return
        ch = next(iter(self.session.channels.values()))
        dt = ch.processed.frame_interval_ms
        total = ch.processed.dff.shape[0] * dt
        win = self._window_ms()
        cur = self.slider.value() * dt
        ax0 = self.wave_fig.axes[0]
        if win <= 0 or win >= total:
            target = (0.0, total)
        else:
            lo = max(0, min(cur - win / 2, total - win))
            target = (lo, lo + win)
        # setting identical limits still invalidates the figure, so skip it
        now = ax0.get_xlim()
        if abs(now[0] - target[0]) > 1e-6 or abs(now[1] - target[1]) > 1e-6:
            ax0.set_xlim(*target)
        # the 100 ms reference lines become a wall when the whole recording
        # is on screen, so hide them once they would be closer than ~3 % of
        # the visible width apart
        show_minor = (target[1] - target[0]) <= REF_GRID_MS * 30
        for ax in self._wave_axes:
            ax.grid(show_minor, axis="x", which="minor",
                    color=THEME["grid_minor"], lw=0.5, alpha=0.85)

    def _move_time_marker(self):
        """Move the red time cursor, coalescing the (costly) canvas redraw.

        Re-rendering the waveform figure -- four 4096-point lines plus the
        beat marks -- on every slider step was the main source of sluggish
        scrubbing and playback, so redraws are throttled and the x-limits are
        only touched when they actually change.
        """
        if not self._frame_lines or not self.session:
            return
        ch = next(iter(self.session.channels.values()))
        t = self.slider.value() * ch.processed.frame_interval_ms
        for ln in self._frame_lines:
            ln.set_xdata([t, t])
        self._apply_window()
        if not self._wave_redraw_timer.isActive():
            self._wave_redraw_timer.start(60)      # ~16 fps ceiling

    @_timed_method("wave_canvas_redraw")
    def _flush_wave_redraw(self):
        self.wave_canvas.draw()

    # ------------------------------------------------------------ map view --
    def _current_map(self):
        if not self.session:
            return None, None
        role = self.cmb_show_chan.currentText()
        ch = self.session.channels.get(role)
        if not ch or ch.maps is None:
            return None, role
        mt = self.cmb_map.currentText()
        mr = ch.maps
        table = {
            "Activation": mr.activation,
            "APD/CaTD 50": mr.apd.get(50),
            "APD/CaTD 80": mr.apd.get(80),
            "APD/CaTD 90": mr.apd.get(90),
            "Amplitude": mr.amplitude,
            "Tau (decay)": mr.tau,
            "Time-to-peak": mr.ttp,
        }
        return table.get(mt), role

    def _draw_map(self):
        # the map combo boxes are filled while the panel is built, before the
        # map tab exists; there is nothing to draw yet
        if not hasattr(self, "map_ax"):
            return
        img, role = self._current_map()
        self.map_ax.clear()
        self.map_cax.clear()
        # ``clear`` empties an axes but leaves its position alone; restoring it
        # explicitly means any stray layout pass cannot accumulate either
        self.map_ax.set_position(self.MAP_AX_RECT)
        self.map_cax.set_position(self.MAP_CAX_RECT)
        if img is None:
            self.map_cax.set_visible(False)
            self.map_ax.text(0.5, 0.5, "No map", ha="center")
            self.map_canvas.draw()
            return
        self.map_cax.set_visible(True)
        mt = self.cmb_map.currentText()
        v = img[np.isfinite(img)]
        vmin = np.percentile(v, 3) if v.size else 0
        vmax = np.percentile(v, 97) if v.size else 1
        im = self.map_ax.imshow(img, cmap=CMAPS.get(mt, "viridis"),
                                vmin=vmin, vmax=vmax, interpolation="nearest")
        label = mt
        if mt.startswith("APD"):
            label = mt.replace("APD/CaTD",
                               "CaTD" if role == "Ca" else "APD")
        title = f"{role} — {label}"
        if mt == "Activation" and v.size:
            title += f"  (spread {v.max()-v.min():.0f} ms)"
        self.map_ax.set_title(title, fontsize=10)
        # into the dedicated axes -- never ``ax=self.map_ax``, which would take
        # the bar's width out of the map and do it again on the next redraw
        self.map_fig.colorbar(im, cax=self.map_cax)
        if self.selected_px:
            y, x = self.selected_px
            self.map_ax.plot(x, y, "w+", ms=12, mew=2)
        self._draw_cv_overlay()
        self.map_canvas.draw()

    def _draw_cv_overlay(self):
        """The picked ends, the line between them, and the wavefront normal."""
        for i, (y, x) in enumerate(self._cv_points):
            self.map_ax.plot(x, y, "o", ms=7, mfc="none", mew=2,
                             color=CV_COLOR)
            self.map_ax.annotate(str(i + 1), (x, y), color=CV_COLOR,
                                 fontsize=9, fontweight="bold",
                                 xytext=(6, 5), textcoords="offset points")
        if len(self._cv_points) != 2:
            return
        (y1, x1), (y2, x2) = self._cv_points
        r = self._cv_result
        # a badly aligned line is drawn dashed: the number next to it is then
        # not the tissue's speed, and that should be visible on the picture
        skew = bool(r and np.isfinite(r.misalignment_deg)
                    and r.misalignment_deg > 30)
        self.map_ax.plot([x1, x2], [y1, y2], "-" if not skew else "--",
                         color=CV_COLOR, lw=1.8)
        if r and r.ok and np.isfinite(r.misalignment_deg):
            # short arrow showing which way the wave is actually going
            ang = np.arctan2(y2 - y1, x2 - x1)
            d = np.radians(r.misalignment_deg)
            # the propagation direction is the picked line rotated back by the
            # misalignment; sign is unknown from the angle alone, so the one
            # closer to the measured gradient is drawn
            ey, ex = (y1, x1) if r.t1_ms <= r.t2_ms else (y2, x2)
            L = 0.35 * r.distance_px + 4
            for s in (+1, -1):
                a = ang + s * d
                self.map_ax.arrow(ex, ey, L * np.cos(a), L * np.sin(a),
                                  color=THEME["text"], width=0.25,
                                  head_width=1.6, length_includes_head=True,
                                  alpha=0.55 if s > 0 else 0.0)

    def _on_cv_mode(self, on):
        if on:
            self._cv_points = []
            self._cv_result = None
            self.lbl_cv.setText("CV: click the FIRST point")
            self.lbl_cv.setStyleSheet(
                f"color:{THEME['range_mark']};font-size:11px;")
        else:
            self.lbl_cv.setText("CV: pick two points")
            self.lbl_cv.setStyleSheet(
                f"color:{THEME['text_dim']};font-size:11px;")
        self._draw_map()

    def _clear_cv(self):
        self._cv_points = []
        self._cv_result = None
        self.btn_cv.setChecked(False)
        self.lbl_cv.setText("CV: pick two points")
        self.lbl_cv.setStyleSheet(f"color:{THEME['text_dim']};font-size:11px;")
        self._draw_map()

    def _pixel_size_mm(self) -> float:
        """Millimetres per pixel, from the spin box, with a sane fallback.

        Every conduction velocity is directly proportional to this, so it must
        never silently become zero or nonsense: an unreadable widget falls
        back to the documented default rather than producing an infinite or
        absurd speed.
        """
        try:
            v = float(self.sp_px_mm.value())
        except (TypeError, ValueError):
            return float(pipeline.Session.pixel_size_mm)
        return v if np.isfinite(v) and v > 0 else float(
            pipeline.Session.pixel_size_mm)

    def _on_pixel_size_changed(self, value):
        if self.session is not None:
            self.session.pixel_size_mm = float(value)
        # a measurement already on screen was computed with the old scale, so
        # it is recomputed rather than left showing a stale number
        if len(self._cv_points) == 2:
            self._compute_cv()
        self._draw_map()

    def _activation_map_for_cv(self):
        """The activation map the CV is measured on, whatever is displayed.

        Deliberately not "whatever map is on screen": a velocity can only come
        from activation times, so picking points while looking at the APD map
        must still measure activation rather than silently divide by an APD.
        """
        if not self.session:
            return None, ""
        role = self.cmb_show_chan.currentText()
        ch = self.session.channels.get(role)
        if ch is None or ch.maps is None:
            return None, role
        return ch.maps.activation, role

    def _compute_cv(self):
        act, role = self._activation_map_for_cv()
        if act is None or len(self._cv_points) != 2:
            self._cv_result = None
            return
        px_mm = self._pixel_size_mm()
        ch = self.session.channels.get(role)
        fi = getattr(getattr(ch, "processed", None), "frame_interval_ms", 1.0)
        self._cv_result = analysis.two_point_cv(
            act, self._cv_points[0], self._cv_points[1], px_mm,
            frame_interval_ms=float(fi) if np.isfinite(fi) else 1.0)
        r = self._cv_result
        if not r.ok:
            msg = "; ".join(r.warnings) or "could not be measured"
            self.lbl_cv.setText(f"CV ({role}): {msg}")
            self.lbl_cv.setStyleSheet(
                f"color:{THEME['warn_fg']};font-size:11px;")
            return
        txt = (f"<b>CV ({role}): {r.speed_cm_s:.1f} cm/s</b>"
               f" <span style='color:{THEME['text_dim']}'>"
               f"[{r.speed_lo_cm_s:.0f}–{r.speed_hi_cm_s:.0f} at ±1 frame]"
               "</span>"
               f" &nbsp; Δt {r.dt_ms:.0f} ms"
               f" &nbsp; d {r.distance_mm:.2f} mm ({r.distance_px:.1f} px)"
               f" &nbsp; {px_mm:g} mm/px")
        if np.isfinite(r.misalignment_deg):
            txt += f" &nbsp; angle to propagation {r.misalignment_deg:.0f}°"
        warn = [w for w in r.warnings]
        if warn:
            txt += "<br>⚠ " + "; ".join(warn)
        self.lbl_cv.setText(txt)
        self.lbl_cv.setTextFormat(QtCore.Qt.RichText)
        self.lbl_cv.setStyleSheet(
            f"color:{THEME['warn_fg'] if warn else THEME['accent_hi']};"
            "font-size:11px;")

    def _on_map_click(self, event):
        if event.inaxes != self.map_ax or not self.session or event.xdata is None:
            return
        px = (int(round(event.ydata)), int(round(event.xdata)))
        if self.btn_cv.isChecked():
            # a third click starts a new measurement rather than silently
            # replacing one end of the old one
            if len(self._cv_points) >= 2:
                self._cv_points = []
                self._cv_result = None
            self._cv_points.append(px)
            if len(self._cv_points) == 1:
                self.lbl_cv.setText("CV: click the SECOND point, along the "
                                    "direction of propagation")
            else:
                self._compute_cv()
            self._draw_map()
            return
        self.selected_px = px
        self._draw_map()
        self._draw_trace()

    def _draw_trace(self):
        self.tr_ax.clear()
        self.beat_ax.clear()
        if not self.session:
            self.tr_canvas.draw()
            return
        role = self.cmb_show_chan.currentText()
        ch = self.session.channels.get(role)
        if not ch:
            self.tr_canvas.draw()
            return
        proc = ch.processed
        t = proc.time_axis()
        if self.selected_px:
            y, x = self.selected_px
            y = min(max(0, y), proc.dff.shape[1] - 1)
            x = min(max(0, x), proc.dff.shape[2] - 1)
            trace = proc.dff[:, y, x]
            title = f"{role} pixel ({y},{x})"
        else:
            trace = ch.trace
            title = f"{role} global (hot) trace"
        self.tr_ax.plot(t, trace, lw=0.6, color="#1f77b4")
        beats = self.session.beats
        if len(beats):
            self.tr_ax.plot(beats * proc.frame_interval_ms,
                            trace[np.clip(beats, 0, len(trace) - 1)],
                            "rv", ms=4)
            sel = self.sp_beat.value()
            if sel < len(beats):
                self.tr_ax.axvline(beats[sel] * proc.frame_interval_ms,
                                   color="orange", lw=1.0)
        self.tr_ax.set_title(title, fontsize=9)
        self.tr_ax.set_xlabel("ms")

        if len(beats) >= 3:
            pre = 40.0
            cl = self.session.cycle_length_ms
            post = (cl * 0.95) if np.isfinite(cl) else 200.0
            src = (proc.dff[:, self.selected_px[0], self.selected_px[1]]
                   if self.selected_px else ch.trace)
            # snapped to this trace's peaks, then lined up on the upstroke
            # (as on the Calcium / APD tab)
            srch = cl * 0.4 if np.isfinite(cl) else 50.0
            bb = analysis.refine_beats(src, beats[1:-1], proc.fps,
                                       search_ms=srch)
            bb = analysis.align_on_upstroke(src, bb, proc.fps,
                                            lookback_ms=srch)
            win, avg = analysis.ensemble_beat(src, bb, pre, post, proc.fps)
            if avg is not None:
                self.beat_ax.plot(win, avg, color="#2ca02c")
                # same measurement as the Calcium / APD tab (local diastolic
                # baseline; CaTD from t0, APD from activation)
                cl_ = cl if np.isfinite(cl) else None
                if role == "Ca":
                    p = calcium.analyse_ca_transient(
                        avg, proc.fps, levels=(50, 80), peak_hint_ms=pre,
                        cycle_length_ms=cl_)
                    durs = p.cad
                else:
                    p = apd.analyse_ap(avg, proc.fps, levels=(50, 80),
                                       peak_hint_ms=pre, cycle_length_ms=cl_)
                    durs = p.apd
                if np.isfinite(p.baseline) and np.isfinite(p.amplitude):
                    self.beat_ax.axhline(p.baseline, color="#555", lw=0.7,
                                         ls="--")
                    for lvl, col in ((50, "#888"), (80, "#d62728")):
                        self.beat_ax.axhline(
                            p.baseline + (1 - lvl / 100.0) * p.amplitude,
                            color=col, lw=0.5, ls=":")
                lab = "CaTD" if role == "Ca" else "APD"

                def _v(x):
                    return f"{x:.0f}" if x is not None and np.isfinite(x) \
                        else "–"
                txt = f"{lab}50 {_v(durs.get(50))}  {lab}80 {_v(durs.get(80))}"
                if role == "Ca":
                    txt += f"  τ {_v(p.tau_fall_ms)} ms"
                else:
                    txt += " ms"
                self.beat_ax.set_title(txt, fontsize=9)
                self.beat_ax.set_xlabel("ms from peak")
        self.tr_fig.tight_layout()
        self.tr_canvas.draw()

    def _fill_table(self):
        rows = pipeline.summary_rows(self.session) if self.session else []
        if not rows:
            self.table.setRowCount(0)
            self.table.setColumnCount(0)
            return
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        self.table.setColumnCount(len(keys))
        self.table.setHorizontalHeaderLabels(keys)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, k in enumerate(keys):
                self.table.setItem(i, j,
                                   QtWidgets.QTableWidgetItem(str(r.get(k, ""))))
        self.table.resizeColumnsToContents()

    # --------------------------------------------------------------- export --
    # ---- ROI analysis ---------------------------------------------------- #
    def _on_o2014_rules(self, on):
        self._settings().setValue("analysis/omap2014_rules", bool(on))
        self.statusBar().showMessage(
            ("ROI analysis: OMAP2014 rules, no plausibility checks" if on
             else "ROI analysis: V4 durations with plausibility checks")
            + " -- run Analyse ROI again to apply", 6000)

    def _analyse_roi(self):
        if not self.session or self._roi_busy:
            return
        if self.roi_mask is None or not self.roi_mask.any():
            QtWidgets.QMessageBox.information(
                self, "No ROI",
                "Draw a ROI first: choose 'Circle / ellipse' or 'Freehand' "
                "in the ROI box, then drag on either raw image.")
            return
        if len(self.session.beats) == 0:
            QtWidgets.QMessageBox.information(
                self, "No beats", "Detect beats before analysing a ROI.")
            return
        session = self.session
        roi = self.roi_mask.copy()
        ranges = dict(self.time_ranges)

        # A range holding fewer than two detected beat markers is treated as a
        # hand-bracketed single transient: the selection itself becomes the
        # analysis window.  Nothing to block here.

        o2014_rules = self.chk_o2014_rules.isChecked()

        def job(report):
            return pipeline.roi_analysis(session, roi, ranges=ranges,
                                         progress=report,
                                         omap2014_rules=o2014_rules)

        self._roi_busy = True
        self._run_async(job, self._on_roi_done, "Analysing ROI",
                        with_progress=True)

    def _on_roi_done(self, results):
        """Store results, then open the dialog from the event loop.

        The dialog is modal, so showing it directly inside the worker's
        completion slot would keep that slot on the stack for as long as the
        window stayed open and block the thread's cleanup.
        """
        self._roi_busy = False
        self.roi_results = results
        QtCore.QTimer.singleShot(0, lambda: self._show_roi_results(results))

    def _show_roi_results(self, results):
        self.roi_results = results
        rows = pipeline.roi_summary_rows(results)
        n_points = sum(r.raw[k].size for r in results.values()
                       for k in list(r.raw)[:1])
        if not rows or n_points == 0:
            self.roi_results = None
            QtWidgets.QMessageBox.warning(
                self, "Nothing measured",
                "No beat could be measured inside this ROI and range, so "
                "there is no data to show or export.\n\nCheck that the "
                "sampling range spans at least one beat and that the ROI "
                "covers tissue with a usable signal.")
            return

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Regional APD / CaTD")
        dlg.resize(980, 460)
        lay = QtWidgets.QVBoxLayout(dlg)

        head = []
        for role, res in results.items():
            lab = "CaTD" if role == "Ca" else "APD"
            s = res.summary
            def g(k):
                return (f"{s[k]['mean']:.1f} ± {s[k]['std']:.1f}"
                        if k in s else "n/a")
            wp = getattr(res, "waveform", None)
            durs = ((wp.cad if role == "Ca" else wp.apd) if wp is not None
                    else {})

            def w(lv):
                v = durs.get(lv)
                return f"{v:.1f}" if v is not None and np.isfinite(v) \
                    else "n/a"
            adj = []
            if wp is not None and wp.baseline_manual:
                adj.append("baseline")
            if wp is not None and wp.manual:
                adj += sorted(wp.manual)
            tab = "Calcium" if role == "Ca" else "APD"
            off = getattr(res, "baseline_offset", 0.0)
            head.append(f"<b>{role}</b>: {res.n_pixels} px, {res.n_beats} "
                        f"beats, {res.t_start_ms:.0f}–{res.t_end_ms:.0f} ms"
                        f"<br>&nbsp;&nbsp;&nbsp;ROI waveform (= {tab} tab): "
                        f"{lab}50 {w(50)} ms &nbsp; {lab}80 {w(80)} ms"
                        f" &nbsp; {lab}90 {w(90)} ms"
                        + (f" &nbsp; <i>adjusted by hand: {', '.join(adj)}</i>"
                           if adj else "")
                        + f"<br>&nbsp;&nbsp;&nbsp;Pixel mean (per pixel × beat"
                        + (f", baseline {off * 100:+.1f}% of amplitude"
                           if off else "") + "):"
                        f" &nbsp; {lab}50 {g(f'{lab}50_mean_ms')} ms"
                        f" &nbsp; {lab}80 {g(f'{lab}80_mean_ms')} ms"
                        f" &nbsp; {lab}90 {g(f'{lab}90_mean_ms')} ms"
                        f"<br>&nbsp;&nbsp;&nbsp;OMAP2014 definition: "
                        f"{lab}50 {g(f'{lab}50{o2014.SUFFIX}_mean_ms')} ms"
                        f" &nbsp; {lab}80 {g(f'{lab}80{o2014.SUFFIX}_mean_ms')}"
                        f" ms &nbsp; {lab}90 "
                        f"{g(f'{lab}90{o2014.SUFFIX}_mean_ms')} ms")
        lbl = QtWidgets.QLabel("<br>".join(head))
        lbl.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(lbl)
        note = QtWidgets.QLabel(
            "ROI waveform: the ROI-mean transient averaged over the beats in "
            "range, measured exactly as on the Calcium / APD tab (same "
            "numbers for the same ROI and range, hand adjustments included). "
            "Pixel mean: every pixel of every beat measured on its own, then "
            "averaged; ± is the spread across beats. Both use each beat's "
            "diastolic level as baseline, so they differ only by averaging "
            "before vs. after measuring.")
        note.setWordWrap(True)
        lay.addWidget(note)

        # tell the user when most points could not be measured, and why
        cov = pipeline.coverage_report(results)
        if cov["messages"]:
            warn = QtWidgets.QLabel("⚠︎ " + "  ".join(cov["messages"]))
            warn.setWordWrap(True)
            warn.setStyleSheet(
                f"color:{THEME['warn_fg']};background:{THEME['warn_bg']};"
                f"border:1px solid {THEME['warn_border']};border-radius:6px;"
                f"padding:6px;font-size:11px;")
            lay.addWidget(warn)
            detail = "   ".join(
                f"{k} {v*100:.0f}%" for k, v in cov["per_level"].items())
            cover = QtWidgets.QLabel("Measured: " + detail)
            cover.setWordWrap(True)
            cover.setStyleSheet(f"color:{THEME['text_dim']};font-size:10px;")
            lay.addWidget(cover)

        table = QtWidgets.QTableWidget()
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        table.setColumnCount(len(keys))
        table.setHorizontalHeaderLabels(keys)
        table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            for j, k in enumerate(keys):
                table.setItem(i, j,
                              QtWidgets.QTableWidgetItem(str(r.get(k, ""))))
        table.resizeColumnsToContents()
        lay.addWidget(table)

        btns = QtWidgets.QHBoxLayout()
        # close the results window once the file is on its way out; the write
        # itself continues in the background with the progress bar
        open_xl = QtWidgets.QPushButton("Open in Excel")
        open_xl.setToolTip(
            "Write the workbook and open it in Excel straight away. The file "
            "is a temporary copy — use Save As in Excel to keep it.")
        open_xl.clicked.connect(
            lambda: self._export_roi_csv(results, close_on_save=dlg))
        save = QtWidgets.QPushButton("Save as…")
        save.setToolTip("Choose where to write the workbook (or a CSV).")
        save.clicked.connect(
            lambda: self._export_roi_csv(results, close_on_save=dlg,
                                         save_as=True))
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(dlg.accept)
        btns.addStretch(1)
        btns.addWidget(open_xl)
        btns.addWidget(save)
        btns.addWidget(close)
        lay.addLayout(btns)
        dlg.exec()

    # ---- calcium-signal tab ----------------------------------------------- #
    def _analyse_calcium(self):
        if not self.session:
            return
        if "Ca" not in self.session.channels:
            QtWidgets.QMessageBox.information(
                self, "No calcium channel",
                "This recording has no calcium channel.")
            return
        if len(self.session.beats) < 3:
            QtWidgets.QMessageBox.information(
                self, "Detect beats first",
                "Calcium kinetics need several beats to average. Load a "
                "recording and detect beats, then try again.")
            return
        roi = self.roi_mask
        n = int((roi & self.session.channels["Ca"].processed.mask).sum()) \
            if roi is not None else 0
        # honour the Ca sampling range if one is drawn, so the user can pick
        # which beats the transient is averaged from (default: all beats)
        rng = self.time_ranges.get("Ca")
        t0, t1 = rng if rng else (None, None)
        # pipeline.kinetics is the one function every page uses for the ROI
        # waveform; it applies the adjustments stored on the session for
        # exactly this ROI and range (none for a new ROI or range)
        t, trace, params, ca_info = pipeline.kinetics(
            self.session, "Ca", roi_mask=roi, t_start_ms=t0, t_end_ms=t1)
        self._ca_result = (t, trace, params)
        # inputs kept so a dragged landmark can be re-analysed without
        # re-averaging the ROI (the trace itself does not change)
        self._ca_ctx = {"fps": self.session.channels["Ca"].processed.fps,
                        "hint": ca_info.get("align_ms"),
                        "cl": self.session.cycle_length_ms,
                        "roi": None if roi is None else roi.copy(),
                        "t0": t0, "t1": t1}
        self._kin_gen["Ca"] = self._kin_gen.get("Ca", 0) + 1
        self._marks_manual["Ca"] = dict(params.manual or {})
        self._baseline_manual["Ca"] = (float(params.baseline)
                                       if params.baseline_manual else None)

        src = f"ROI ({n} px)" if n else "whole tissue"
        if ca_info["single"]:
            beats_desc = f"single beat @ {ca_info['beat_ms']:.0f} ms"
            if ca_info.get("drawn"):
                w0, w1 = ca_info["window_ms"]
                beats_desc += f" · window = your range {w0:.0f}–{w1:.0f} ms"
        else:
            beats_desc = f"mean of {ca_info['n_beats']} beats"
            if rng is None:
                beats_desc += " (all)"
            else:
                beats_desc += f" in {t0:.0f}–{t1:.0f} ms"
        if ca_info.get("local_rhythm_ms"):
            beats_desc += (f" · ROI's own rhythm ({ca_info['local_rhythm_ms']:.0f}"
                           " ms cycle)")
        self._ca_src_txt = f"source: {src} · {beats_desc}"
        self._update_kinetics_label("Ca")
        self._draw_calcium()
        self._fill_calcium_table()

    # ---- draggable landmarks (shared by the Calcium and APD tabs) -------- #
    #
    # Automatic landmark detection is right on a clean transient and merely
    # close on a noisy one, and "close" is not good enough when a CaD80
    # crossing decides the number that goes into a paper.  Every landmark can
    # therefore be dragged along the waveform; the kinetics are then
    # recomputed from the corrected landmarks, so plot, table and export never
    # disagree.  Which landmarks were moved is recorded and shown.
    def _install_landmark_dragging(self, role):
        """Connect the mouse handlers for one kinetics tab."""
        if not hasattr(self, "_marks_manual"):
            self._marks_manual = {}       # role -> {mark name: time_ms}
            self._marks_artists = {}      # role -> {mark name: (dot, label)}
            self._marks_display = {}      # role -> {mark name: (t, value)}
            self._marks_drag = None       # (role, mark name) while dragging
            self._baseline_manual = {}    # role -> hand-set baseline or None
            self._baseline_artist = {}    # role -> the baseline Line2D
        self._marks_manual.setdefault(role, {})
        self._baseline_manual.setdefault(role, None)
        self._marks_artists.setdefault(role, {})
        self._marks_display.setdefault(role, {})
        canvas = self.ca_canvas if role == "Ca" else self.ap_canvas
        canvas.mpl_connect("button_press_event",
                           lambda ev, r=role: self._marks_press(r, ev))
        canvas.mpl_connect("motion_notify_event",
                           lambda ev, r=role: self._marks_move(r, ev))
        canvas.mpl_connect("button_release_event",
                           lambda ev, r=role: self._marks_release(r, ev))

    def _marks_ctx(self, role):
        """``(ax, canvas, t, trace, params)`` for a tab, or ``None``."""
        res = self._ca_result if role == "Ca" else self._ap_result
        if not res or res[1] is None or res[2] is None:
            return None
        ax = self.ca_ax if role == "Ca" else self.ap_ax
        canvas = self.ca_canvas if role == "Ca" else self.ap_canvas
        return ax, canvas, res[0], res[1], res[2]

    @staticmethod
    def _display_marks(p, t, trace):
        """Where to draw each landmark, and which of them are placeholders.

        A landmark that could not be measured (CaD90 never reached, say) still
        gets a dim marker parked at a sensible spot rather than disappearing:
        with nothing on screen there would be nothing to grab, and exactly
        those are the ones most likely to need placing by hand.
        """
        disp, ghost = {}, set()
        if t is None or len(t) == 0:
            return disp, ghost
        t_lo, t_hi = float(t[0]), float(t[-1])
        t0 = float(getattr(p, "t0_ms", t_lo))
        peak = float(getattr(p, "peak_ms", t_hi))
        mid = (t0 + peak) / 2 if np.isfinite(t0) and np.isfinite(peak) \
            else (t_lo + t_hi) / 2
        missing = []
        for nm, pos in (p.marks or {}).items():
            tm, val = (pos if isinstance(pos, (tuple, list)) and len(pos) == 2
                       else (np.nan, np.nan))
            tm = float(tm) if tm is not None else np.nan
            val = float(val) if val is not None else np.nan
            if np.isfinite(tm) and np.isfinite(val):
                disp[nm] = (tm, val)
            else:
                missing.append(nm)

        # Placeholders are spread out rather than piled on one spot: several
        # landmarks are often unmeasured together (CaD80 and CaD90 when the
        # window is short), and markers on top of each other cannot be told
        # apart by clicking -- exactly the pair the user came to fix.
        step = max((t_hi - t_lo) * 0.035, 1e-6)
        upstroke = [nm for nm in missing if nm in ("10%", "90%", "activation")]
        decay = [nm for nm in missing if nm not in upstroke]
        parked = []
        for i, nm in enumerate(reversed(decay)):      # last level at the end
            parked.append((nm, t_hi - i * step))
        for i, nm in enumerate(upstroke):
            parked.append((nm, mid + i * step))
        taken = [tm for tm, _ in disp.values()]
        for nm, park in parked:
            for _ in range(6):                        # nudge off any neighbour
                if all(abs(park - other) > step * 0.9 for other in taken):
                    break
                park -= step
            park = float(min(max(park, t_lo), t_hi))
            disp[nm] = (park, analysis.value_at(t, trace, park))
            taken.append(park)
            ghost.add(nm)
        return disp, ghost

    def _marks_press(self, role, ev):
        ctx = self._marks_ctx(role)
        if ctx is None or ev.button != 1:
            return
        ax, canvas, t, trace, p = ctx
        if ev.inaxes is not ax or ev.xdata is None:
            return
        lock = getattr(canvas, "widgetlock", None)
        locked = lock.locked() if hasattr(lock, "locked") else False
        if locked is True:              # a zoom / pan tool owns the mouse
            return
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        name = traceutils.nearest_landmark(
            self._marks_display.get(role, {}), ev.xdata, ev.ydata,
            x1 - x0, y1 - y0)
        if name is None:
            # no landmark under the cursor: grab the baseline if it is close
            # (a landmark sitting on the baseline line wins)
            if np.isfinite(getattr(p, "baseline", np.nan)) and \
                    ev.ydata is not None and \
                    abs(ev.ydata - p.baseline) <= 0.03 * abs(y1 - y0):
                name = BASELINE_HANDLE
            else:
                return
        self._marks_drag = (role, name)
        canvas.setCursor(QtGui.QCursor(QtCore.Qt.ClosedHandCursor))

    def _marks_move(self, role, ev):
        if not getattr(self, "_marks_drag", None) \
                or self._marks_drag[0] != role or ev.xdata is None:
            return
        ctx = self._marks_ctx(role)
        if ctx is None:
            return
        ax, canvas, t, trace, p = ctx
        name = self._marks_drag[1]
        if name == BASELINE_HANDLE:
            line = self._baseline_artist.get(role)
            if line is not None and ev.ydata is not None:
                line.set_ydata([ev.ydata, ev.ydata])
                canvas.draw_idle()
            return
        tm, val = self._snap(role, name, ev.xdata)
        art = self._marks_artists.get(role, {}).get(name)
        if art is None:
            return
        # during the drag only the marker moves; refitting on every mouse
        # event would make the plot lag behind the cursor
        dot, label = art
        dot.set_data([tm], [val])
        label.xy = (tm, val)
        self._marks_display.setdefault(role, {})[name] = (tm, val)
        canvas.draw_idle()

    def _marks_release(self, role, ev):
        drag = getattr(self, "_marks_drag", None)
        if not drag or drag[0] != role:
            return
        self._marks_drag = None
        ctx = self._marks_ctx(role)
        if ctx is None:
            return
        ax, canvas, t, trace, p = ctx
        canvas.unsetCursor()
        name = drag[1]
        if name == BASELINE_HANDLE:
            y = ev.ydata
            if y is None:                # released off the axes: keep as drawn
                line = self._baseline_artist.get(role)
                y = float(line.get_ydata()[0]) if line is not None else None
            if y is None or not np.isfinite(y):
                return
            self._push_undo("marks", role)
            self._baseline_manual[role] = float(y)
            self._recompute_kinetics(role)
            return
        x = ev.xdata
        if x is None:                    # released off the axes: keep as drawn
            x = self._marks_display.get(role, {}).get(name, (None,))[0]
        if x is None:
            return
        tm, _ = self._snap(role, name, x)
        self._push_undo("marks", role)
        self._marks_manual.setdefault(role, {})[name] = float(tm)
        self._recompute_kinetics(role)

    def _snap(self, role, name, x):
        """Where a landmark may land: on the trace, inside its allowed range."""
        ctx = self._marks_ctx(role)
        if ctx is None:
            return (float(x), float("nan"))
        _, _, t, trace, p = ctx
        bounds = traceutils.landmark_bounds(
            name, self._marks_display.get(role, {}), float(t[0]), float(t[-1]))
        return traceutils.snap_to_trace(t, trace, x, bounds)

    def _recompute_kinetics(self, role):
        """Re-run the kinetics with the hand-placed landmarks applied."""
        ctx = self._marks_ctx(role)
        if ctx is None:
            return
        _, _, t, trace, prev = ctx
        # OMAP2014 values do not depend on landmarks: carry them over
        o2014_prev = dict(getattr(prev, "omap2014", {}) or {})
        manual = self._marks_manual.get(role, {})
        # None = automatic baseline (the local diastolic level)
        base = getattr(self, "_baseline_manual", {}).get(role)
        if role == "Ca":
            c = getattr(self, "_ca_ctx", {})
            params = calcium.analyse_ca_transient(
                trace, c.get("fps", 1000.0), baseline=base,
                peak_hint_ms=c.get("hint"), manual=manual,
                cycle_length_ms=c.get("cl"))
            params.omap2014 = o2014_prev
            self._ca_result = (t, trace, params)
            self._update_kinetics_label("Ca")
            self._draw_calcium()
            self._fill_calcium_table()
        else:
            c = getattr(self, "_ap_ctx", {})
            params = apd.analyse_ap(
                trace, c.get("fps", 1000.0), baseline=base,
                peak_hint_ms=c.get("hint"), manual=manual,
                cycle_length_ms=c.get("cl"))
            params.omap2014 = o2014_prev
            self._ap_result = (t, trace, params)
            self._update_kinetics_label("Vm")
            self._draw_apd()
            self._fill_apd_table()
        # stored on the session, so the ROI results / Excel summary of the same
        # ROI and range report these numbers, and the per-pixel maps move
        # their baselines by the same fraction of the amplitude
        if self.session is not None:
            pipeline.set_manual_kinetics(
                self.session, role, c.get("roi"), c.get("t0"), c.get("t1"),
                baseline=base, marks=manual, params=params)

    def _reset_baseline(self, role):
        """Back to the automatic baseline; hand-placed landmarks stay."""
        if getattr(self, "_baseline_manual", {}).get(role) is None:
            return
        self._push_undo("marks", role)
        self._baseline_manual[role] = None
        self._recompute_kinetics(role)
        self.statusBar().showMessage(f"{role} baseline back to automatic")

    def _reset_landmarks(self, role):
        """Throw away every hand-placed landmark and the hand-set baseline."""
        if not getattr(self, "_marks_manual", {}).get(role) and \
                getattr(self, "_baseline_manual", {}).get(role) is None:
            return
        self._push_undo("marks", role)
        self._marks_manual[role] = {}
        self._baseline_manual[role] = None
        self._recompute_kinetics(role)
        self.statusBar().showMessage(
            f"{role} landmarks and baseline back to the automatic ones")

    def _update_kinetics_label(self, role):
        """Source line for a kinetics tab: beats, edits, warnings."""
        res = self._ca_result if role == "Ca" else self._ap_result
        label = self.lbl_ca_src if role == "Ca" else self.lbl_ap_src
        base = getattr(self, "_ca_src_txt" if role == "Ca" else "_ap_src_txt",
                       "")
        p = res[2] if res else None
        warn = list(getattr(p, "warnings", []) or [])
        man = sorted(getattr(p, "manual", {}) or {})
        if getattr(p, "baseline_manual", False):
            man = ["baseline"] + man
        txt = base
        if man:
            txt += "  ·  manually adjusted: " + ", ".join(man)
        if warn:
            txt += "\n⚠ " + "; ".join(warn)
        colour = THEME["warn_fg"] if warn else (
            THEME["range_mark"] if man else THEME["text_dim"])
        label.setText(txt)
        label.setStyleSheet(f"color:{colour};font-size:11px;")

    def _plot_landmarks(self, role, ax, p, t, trace):
        """Draw every landmark and remember its artists for dragging."""
        # baseline: dashed line, dragged up / down by hand; when it was moved
        # the automatic one stays visible, faint, for reference
        self._baseline_artist[role] = None
        if np.isfinite(getattr(p, "baseline", np.nan)):
            manual_b = bool(getattr(p, "baseline_manual", False))
            if manual_b and np.isfinite(getattr(p, "baseline_auto", np.nan)):
                ax.axhline(p.baseline_auto, color=THEME["text_dim"], lw=0.8,
                           ls=":", alpha=0.6, zorder=2,
                           label="baseline (automatic)")
            self._baseline_artist[role] = ax.axhline(
                p.baseline, lw=1.1, ls="--", zorder=3,
                color=THEME["range_mark"] if manual_b else THEME["text_mid"],
                label="baseline (manual)" if manual_b else
                "baseline (diastolic level) — drag to adjust")
        disp, ghost = self._display_marks(p, t, trace)
        self._marks_display[role] = disp
        self._marks_artists[role] = {}
        manual = set(getattr(p, "manual", {}) or ())
        for nm, (tm, val) in disp.items():
            edited = nm in manual
            dot, = ax.plot(
                [tm], [val], "s" if edited else "o",
                ms=6 if edited else 4.5,
                color=THEME["range_mark"] if edited else MARK_COLOR,
                markerfacecolor="none" if nm in ghost else None,
                alpha=0.45 if nm in ghost else 1.0, zorder=5)
            label = ax.annotate(
                nm + (" ?" if nm in ghost else ""), (tm, val),
                color=THEME["range_mark"] if edited else THEME["text_dim"],
                fontsize=7, xytext=(3, 4), textcoords="offset points",
                alpha=0.5 if nm in ghost else 1.0, zorder=5)
            self._marks_artists[role][nm] = (dot, label)

    def _draw_calcium(self):
        self.ca_ax.clear()
        ax = self.ca_ax
        ax.set_facecolor(THEME["plot_bg"])
        ax.tick_params(colors=THEME["text_dim"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(THEME["border_soft"])
        if not self._ca_result or self._ca_result[1] is None:
            ax.text(0.5, 0.5, "No calcium transient",
                    color=THEME["text_dim"], ha="center",
                    transform=ax.transAxes)
            self.ca_canvas.draw()
            return
        t, trace, p = self._ca_result
        ax.plot(t, trace, color=CA_COLOR, lw=1.6, label="Ca transient (mean)")
        if p.fit_mono:
            ax.plot(p.fit_mono[0], p.fit_mono[1], color=THEME["accent"],
                    lw=1.4, ls="--",
                    label=f"mono τFall {p.tau_fall_ms:.0f}"
                          + (f" ± {p.tau_fall_se:.0f}"
                             if np.isfinite(getattr(p, "tau_fall_se", np.nan))
                             else "")
                          + f" ms (R²={p.tau_fall_r2:.2f})")
        if p.fit_bi:
            ax.plot(p.fit_bi[0], p.fit_bi[1], color=THEME["range_mark"],
                    lw=1.1, ls=":",
                    label=f"bi τFall {p.tau_fall_bi_ms:.0f} / "
                          f"τRise {p.tau_rise_bi_ms:.0f} ms")
        self._plot_landmarks("Ca", ax, p, t, trace)
        ax.set_xlabel("time (ms)", color=THEME["text_mid"], fontsize=9)
        ax.set_ylabel("ΔF/F (normalised)", color=THEME["text_mid"],
                      fontsize=9)
        edited = sorted(getattr(p, "manual", {}) or {})
        if getattr(p, "baseline_manual", False):
            edited = ["baseline"] + edited
        title = "Calcium transient kinetics"
        if edited:
            title += "  ·  landmarks adjusted by hand: " + ", ".join(edited)
        ax.set_title(title,
                     color=THEME["range_mark"] if edited else THEME["text"],
                     fontsize=10)
        lg = ax.legend(fontsize=8, facecolor=THEME["legend_bg"],
                       labelcolor="w", framealpha=0.9)
        if lg:
            lg.get_frame().set_edgecolor(THEME["border_soft"])
        self.ca_fig.tight_layout()
        self.ca_canvas.draw()

    def _fill_calcium_table(self):
        if not self._ca_result:
            return
        rows = calcium.params_table(self._ca_result[2])
        cols = ["Parameter", "Value", "Unit", "Physiological inference",
                "Source"]
        self._fill_params_table(self.ca_table, cols, rows)

    @staticmethod
    def _fill_params_table(tbl, cols, rows):
        """Fill a kinetics table, tinting rows that rest on a moved landmark."""
        tbl.setColumnCount(len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.setRowCount(len(rows))
        tint = QtGui.QColor(THEME["range_mark"])
        for i, r in enumerate(rows):
            edited = bool(r[-1])
            for j, val in enumerate(r):
                item = QtWidgets.QTableWidgetItem(str(val))
                if edited:
                    item.setForeground(tint)
                tbl.setItem(i, j, item)
        tbl.resizeColumnsToContents()

    def _export_calcium(self, save_as=False):
        if not self._ca_result or self._ca_result[2] is None:
            QtWidgets.QMessageBox.information(
                self, "Nothing to export",
                "Run 'Analyse calcium kinetics' first.")
            return
        self._write_kinetics("Ca", self._ca_result[2], "calcium_kinetics",
                             "Save calcium kinetics", save_as=save_as)

    def _export_apd(self, save_as=False):
        if not self._ap_result or self._ap_result[2] is None:
            QtWidgets.QMessageBox.information(
                self, "Nothing to export",
                "Run 'Analyse APD' first.")
            return
        self._write_kinetics("Vm", self._ap_result[2], "ap_kinetics",
                             "Save AP kinetics", save_as=save_as)

    def _write_kinetics(self, role, params, stem, title, save_as=False):
        """Write the tab's export, to Excel directly or to a chosen file.

        The workbook holds the parameter table shown on the tab *and* every
        pixel of every beat behind it (pipeline.export_kinetics_full); the tab
        itself only shows the averages.  Measuring every pixel takes a
        moment, so it runs in the background with a progress bar.
        """
        if save_as:
            start = os.path.join(self._remembered_dir("export"),
                                 stem + ".xlsx")
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, title, start, "Excel workbook (*.xlsx);;CSV (*.csv)")
            if not path:
                return
            path = _with_extension(path, chosen)
            self._remember_dir("export", path)
        else:
            path = self._scratch_path(stem)
        c = getattr(self, "_ca_ctx" if role == "Ca" else "_ap_ctx", {}) or {}
        session = self.session

        def job(report):
            return pipeline.export_kinetics_full(
                session, role, params, path, roi_mask=c.get("roi"),
                t_start_ms=c.get("t0"), t_end_ms=c.get("t1"),
                progress=report)

        def done(_path):
            if save_as:
                self.statusBar().showMessage(f"Saved {path}")
            else:
                self._open_externally(path)
                self._announce_scratch(path)

        self._run_async(job, done, f"Exporting {role} kinetics (all pixels)",
                        with_progress=True)

    # ---- APD tab ---------------------------------------------------------- #
    def _analyse_apd(self):
        if not self.session:
            return
        if "Vm" not in self.session.channels:
            QtWidgets.QMessageBox.information(
                self, "No voltage channel",
                "This recording has no voltage channel.")
            return
        if len(self.session.beats) < 3:
            QtWidgets.QMessageBox.information(
                self, "Detect beats first",
                "APD kinetics need several beats to average. Load a "
                "recording and detect beats, then try again.")
            return
        roi = self.roi_mask
        n = int((roi & self.session.channels["Vm"].processed.mask).sum()) \
            if roi is not None else 0
        rng = self.time_ranges.get("Vm")
        t0, t1 = rng if rng else (None, None)
        t, trace, params, info = pipeline.kinetics(
            self.session, "Vm", roi_mask=roi, t_start_ms=t0, t_end_ms=t1)
        self._ap_result = (t, trace, params)
        self._ap_ctx = {"fps": self.session.channels["Vm"].processed.fps,
                        "hint": info.get("align_ms"),
                        "cl": self.session.cycle_length_ms,
                        "roi": None if roi is None else roi.copy(),
                        "t0": t0, "t1": t1}
        self._kin_gen["Vm"] = self._kin_gen.get("Vm", 0) + 1
        self._marks_manual["Vm"] = dict(params.manual or {})
        self._baseline_manual["Vm"] = (float(params.baseline)
                                       if params.baseline_manual else None)

        src = f"ROI ({n} px)" if n else "whole tissue"
        if info["single"]:
            desc = f"single beat @ {info['beat_ms']:.0f} ms"
            if info.get("drawn"):
                w0, w1 = info["window_ms"]
                desc += f" · window = your range {w0:.0f}–{w1:.0f} ms"
        else:
            desc = f"mean of {info['n_beats']} beats"
            desc += " (all)" if rng is None else f" in {t0:.0f}–{t1:.0f} ms"
        if info.get("local_rhythm_ms"):
            desc += (f" · ROI's own rhythm ({info['local_rhythm_ms']:.0f}"
                     " ms cycle)")
        self._ap_src_txt = f"source: {src} · {desc}"
        self._update_kinetics_label("Vm")
        self._draw_apd()
        self._fill_apd_table()

    def _draw_apd(self):
        ax = self.ap_ax
        ax.clear()
        ax.set_facecolor(THEME["plot_bg"])
        ax.tick_params(colors=THEME["text_dim"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color(THEME["border_soft"])
        if not self._ap_result or self._ap_result[1] is None:
            ax.text(0.5, 0.5, "No action potential",
                    color=THEME["text_dim"], ha="center",
                    transform=ax.transAxes)
            self.ap_canvas.draw()
            return
        t, trace, p = self._ap_result
        ax.plot(t, trace, color=VM_COLOR, lw=1.6, label="Vm AP (ROI mean)")
        self._plot_landmarks("Vm", ax, p, t, trace)
        ax.set_ylabel("Vm ΔF/F (normalised)", color=THEME["text_mid"],
                      fontsize=9)
        ax.set_xlabel("time (ms)", color=THEME["text_mid"], fontsize=9)
        rise = f"{p.rise_time_ms:.1f} ms" if np.isfinite(p.rise_time_ms) \
            else "n/a"
        edited = sorted(getattr(p, "manual", {}) or {})
        if getattr(p, "baseline_manual", False):
            edited = ["baseline"] + edited
        title = f"Action potential — upstroke duration (10-90%) = {rise}"
        if edited:
            title += "  ·  adjusted: " + ", ".join(edited)
        ax.set_title(title,
                     color=THEME["range_mark"] if edited else THEME["text"],
                     fontsize=10)
        lg = ax.legend(fontsize=8, facecolor=THEME["legend_bg"],
                       labelcolor="w", framealpha=0.9)
        if lg:
            lg.get_frame().set_edgecolor(THEME["border_soft"])
        if np.isfinite(p.peak_ms):
            # the view is centred on the AP, but never so tight that a
            # landmark parked further out ends up off screen and ungrabbable
            times = [tm for tm, _ in self._marks_display.get("Vm", {}).values()
                     if np.isfinite(tm)]
            lo = max(float(t[0]), min([p.t0_ms - 15] + times) - 5)
            hi = min(float(t[-1]), max([p.peak_ms + 120] + times) + 5)
            if hi > lo:
                ax.set_xlim(lo, hi)
        self.ap_fig.tight_layout()
        self.ap_canvas.draw()

    def _fill_apd_table(self):
        if not self._ap_result:
            return
        rows = apd.params_table(self._ap_result[2])
        cols = ["Parameter", "Value", "Unit", "Note", "Source"]
        self._fill_params_table(self.ap_table, cols, rows)

    def _export_roi_csv(self, results=None, close_on_save=None,
                        save_as=False):
        """Export every ROI pixel's APD / CaTD (Excel by default).

        By default the workbook goes to a scratch folder and is opened in
        Excel straight away, so the numbers can be read before anyone decides
        where the file belongs.  ``save_as=True`` asks for a location instead,
        which is what the batch workflow wants.

        ``close_on_save`` is the results window, dismissed once the export is
        on its way so it does not have to be closed by hand afterwards.
        """
        results = results if isinstance(results, dict) else self.roi_results
        if not results:
            QtWidgets.QMessageBox.information(
                self, "No ROI results",
                "Run 'Analyse ROI → APD/CaTD' first.")
            return
        if not any(r.raw for r in results.values()):
            QtWidgets.QMessageBox.warning(
                self, "Nothing to export",
                "These results contain no measured beats, so the workbook "
                "would hold only an empty summary. Widen the sampling range "
                "so it spans at least one beat and analyse again.")
            return
        if save_as:
            start = os.path.join(self._remembered_dir("export"),
                                 "omap_roi_apd_catd.xlsx")
            path, chosen = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save ROI APD/CaTD", start,
                "Excel workbook (*.xlsx);;CSV (*.csv)")
            if not path:
                return
            path = _with_extension(path, chosen)
            self._remember_dir("export", path)
        else:
            path = self._scratch_path("omap_roi_apd_catd")
        as_csv = path.lower().endswith(".csv")

        # a large ROI writes tens of thousands of rows, which is far too slow
        # to do on the UI thread
        def job(report):
            if as_csv:
                return pipeline.export_roi_csv(results, path)
            return pipeline.export_roi_excel(results, path, progress=report)

        if close_on_save is not None:
            close_on_save.accept()

        def done(written):
            if save_as:
                self.statusBar().showMessage(f"Saved {written}")
            else:
                # opened only once the file is complete: handing Excel a
                # half-written workbook would show a corrupt-file error
                self._open_externally(written)
                self._announce_scratch(written)

        self._run_async(job, done,
                        f"Writing {os.path.basename(path)}",
                        with_progress=True)

def _with_extension(path: str, chosen_filter: str) -> str:
    """Give ``path`` the extension the chosen filter implies.

    A file dialog will happily return a name with no extension at all, and on
    macOS the user can type one that contradicts the filter; the extension is
    what decides the format further down, so it is settled here in one place.
    """
    as_csv = chosen_filter.startswith("CSV") or path.lower().endswith(".csv")
    want = ".csv" if as_csv else ".xlsx"
    return path if path.lower().endswith(want) else path + want


def load_stylesheet() -> str:
    """The Apple theme for the active appearance, or "" if it is missing.

    ``@UI_DIR@`` in the sheet is replaced with the real folder, so the arrow
    images resolve no matter which directory the program was started from —
    a relative url() in a stylesheet is taken against the current working
    directory, which is not something we control.

    A missing or unreadable theme must not stop the program starting; the
    interface simply falls back to the system appearance.
    """
    path = uiload.ui_path("omap_theme.qss")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            qss = fh.read()
    except OSError:
        return ""
    # the sheet is a template: @token@ colours come from the active light /
    # dark palette (appearance.py); Qt wants forward slashes in url()
    return appearance.render_qss(qss, uiload.UI_DIR)


def main():
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("OMap-Mac")
    # the program's own icon in the Dock and the window switcher (the Dock
    # otherwise shows Python's)
    icon = os.path.join(uiload.UI_DIR, "omap_icon.png")
    if os.path.exists(icon):
        app.setWindowIcon(QtGui.QIcon(icon))
    # Light or dark, following macOS unless View ▸ Appearance pins one; the
    # code palette (THEME), the figure defaults and the stylesheet all switch
    # together before the window is built.
    global BADGE_ROI, BADGE_RANGE
    choice = QtCore.QSettings(MainWindow.SETTINGS_ORG,
                              MainWindow.SETTINGS_APP).value(
        "ui/appearance", "system", type=str)
    appearance.activate(appearance.resolve_mode(choice, app), THEME)
    BADGE_ROI = _badge("green", "green_tint")
    BADGE_RANGE = _badge("orange", "orange_tint")
    apply_matplotlib_theme()
    appearance.install(app)
    qss = load_stylesheet()
    if qss:
        app.setStyleSheet(qss)

    # V5: a home screen chooses between the manual interface (V4's, as it
    # was) and the automated analysis; both stay alive once opened, so going
    # back home and returning keeps their state.
    from . import auto_gui
    windows = {}

    def show_only(win):
        for w in [home] + list(windows.values()):
            if w is not win:
                w.hide()
        win.show()
        win.raise_()
        win.activateWindow()

    def go_home():
        show_only(home)

    class _BackHome(QtCore.QObject):
        """Closing the manual or automated window returns to the home
        screen instead of quitting (closing the home screen quits)."""

        def eventFilter(self, obj, ev):                    # noqa: N802
            if ev.type() == QtCore.QEvent.Close and home.isHidden():
                QtCore.QTimer.singleShot(0, go_home)
            return False

    back_home = _BackHome(app)

    def add_home_menu(win):
        menu = win.menuBar().addMenu("OMap")
        act = QtGui.QAction("回首頁", win)
        act.setShortcut(QtGui.QKeySequence("Ctrl+Shift+H"))
        act.triggered.connect(go_home)
        menu.addAction(act)

    def open_manual():
        if "manual" not in windows:
            try:
                win = MainWindow()
            except uiload.UiError as exc:
                # a layout edited in Qt Designer is broken -- say so plainly
                # rather than dying with a traceback in the terminal
                QtWidgets.QMessageBox.critical(
                    None, "Layout problem",
                    f"{exc}\n\nThe layouts are in:\n{uiload.UI_DIR}")
                return None
            add_home_menu(win)
            win.installEventFilter(back_home)
            windows["manual"] = win
        show_only(windows["manual"])
        return windows["manual"]

    def manual_for_auto(rsh_path, roi_mask, roi_shape, ranges, beat_ms,
                        label, on_return):
        win = open_manual()
        if win is None:
            return

        def back(result, kinetics=None):
            show_only(windows["auto"])
            on_return(result, kinetics)

        win.open_for_auto(rsh_path, roi_mask, roi_shape, ranges, beat_ms,
                          label, back)

    def open_auto():
        if "auto" not in windows:
            win = auto_gui.AutoWindow(go_home=go_home,
                                      open_manual_for=manual_for_auto)
            win.installEventFilter(back_home)
            windows["auto"] = win
        show_only(windows["auto"])
        return windows["auto"]

    home = auto_gui.HomeWindow(open_manual, open_auto)
    if len(sys.argv) > 1 and sys.argv[1].lower().endswith(".rsh"):
        win = open_manual()
        if win is not None:
            win.load(sys.argv[1])
    else:
        home.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
