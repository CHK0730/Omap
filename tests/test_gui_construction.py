"""
Build the whole GUI against a stubbed Qt, with no display required.

This catches the class of bug that ``py_compile`` cannot see: a widget being
*used* during construction before it has been *created*.  The stub is
deliberately strict about attributes on the window itself -- anything the
window reads before assigning it raises ``AttributeError``, exactly as it
would on a real machine.

Run with:   python tests/test_gui_construction.py
"""

import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib                                            # noqa: E402
matplotlib.use("Agg")


# --------------------------------------------------------------------------- #
# A permissive stand-in for any Qt widget that is *not* the main window.
# --------------------------------------------------------------------------- #
class _FakeMeta(type):
    """Lets class-level constants resolve too, e.g. QFrame.NoFrame."""

    def __getattr__(cls, name):
        return FakeWidget()


class FakeWidget(metaclass=_FakeMeta):
    def __init__(self, *a, **k):
        self._children = []

    def __getattr__(self, name):
        # Return another fake rather than a plain function, so chained use
        # such as ``timer.timeout.connect(...)`` works: each step is both
        # callable and further attribute-accessible.
        return FakeWidget()

    def __call__(self, *a, **k):
        return FakeWidget()

    # a few dunders Qt code occasionally relies on
    def __bool__(self):
        return True

    def __iter__(self):
        return iter(())


class FakeSignal:
    def __init__(self, *a, **k):
        pass

    def connect(self, *a, **k):
        pass

    def emit(self, *a, **k):
        pass

    def __get__(self, obj, cls=None):
        return self


# The main window base: only the Qt methods the app actually calls on itself.
_WINDOW_METHODS = {"setWindowTitle", "resize", "setMinimumSize", "move",
                   "setCentralWidget", "statusBar", "menuBar", "show",
                   "close", "width", "height"}


class FakeMainWindow:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        if name in _WINDOW_METHODS:
            return lambda *a, **k: FakeWidget()
        # anything else is a genuine "used before it was created"
        raise AttributeError(
            f"'MainWindow' object has no attribute '{name}'")


class FakeThread:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: None


def _module(name, package=False, **attrs):
    m = types.ModuleType(name)
    if package:
        # importing submodules needs a (possibly empty) search path
        m.__path__ = []
    for k, v in attrs.items():
        setattr(m, k, v)

    def _missing(item, _m=m):
        setattr(_m, item, FakeWidget)
        return FakeWidget
    m.__getattr__ = _missing
    return m


def install_qt_stubs():
    qtwidgets = _module("PySide6.QtWidgets",
                        QMainWindow=FakeMainWindow,
                        QApplication=FakeWidget)
    qtcore = _module("PySide6.QtCore",
                     Signal=lambda *a, **k: FakeSignal(),
                     QThread=FakeThread,
                     QTimer=FakeWidget,
                     Qt=FakeWidget())
    qtgui = _module("PySide6.QtGui", QAction=FakeWidget)
    qtuitools = _module("PySide6.QtUiTools", QUiLoader=FakeWidget)
    pyside = _module("PySide6", package=True, QtWidgets=qtwidgets,
                     QtCore=qtcore, QtGui=qtgui, QtUiTools=qtuitools)
    backend = _module("matplotlib.backends.backend_qtagg",
                      FigureCanvasQTAgg=FakeWidget)
    for name, mod in (("PySide6", pyside),
                      ("PySide6.QtWidgets", qtwidgets),
                      ("PySide6.QtCore", qtcore),
                      ("PySide6.QtGui", qtgui),
                      ("PySide6.QtUiTools", qtuitools),
                      ("matplotlib.backends.backend_qtagg", backend)):
        sys.modules[name] = mod


def test_main_window_builds():
    """Constructing the window must not touch a widget before it exists."""
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui
    win = gui.MainWindow()          # raises if the build order is wrong
    assert win is not None


def test_expected_controls_exist():
    """The controls the rest of the app reads must all be created."""
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui
    win = gui.MainWindow()
    for name in ("sp_sigma", "sp_base", "sp_lp", "sp_snr",
                 "sp_st_kernel", "sp_st_passes", "chk_raw_mode",
                 "cmb_vm", "chk_mirror", "cmb_pol_vm", "cmb_pol_ca",
                 "cmb_ref", "sp_cycle", "sp_prom", "sp_beat",
                 "cmb_map", "cmb_show_chan", "sp_px",
                 "cmb_window", "chk_norm", "chk_offset", "chk_raw",
                 "chk_beats", "cmb_roi", "slider", "sp_frame",
                 "btn_roi_csv", "btn_roi_csv_save_as",
                 "btn_roi_stats", "btn_channels",
                 "btn_ca_analyse", "btn_ca_export", "btn_ca_save_as",
                 "ca_table",
                 "btn_ca_reset_marks", "btn_ap_reset_marks",
                 "btn_ap_analyse", "btn_ap_export", "btn_ap_save_as",
                 "ap_table", "lbl_cursor_src",
                 "btn_cv", "btn_cv_clear", "sp_px_mm", "lbl_cv",
                 "progress", "busy_label"):
        assert hasattr(win, name), f"missing control: {name}"


# --------------------------------------------------------------------------- #
# Two-point conduction velocity, driven through the map click handler
# --------------------------------------------------------------------------- #
class _FakeToggle:
    def __init__(self, checked=False):
        self._c = checked

    def isChecked(self):
        return self._c

    def setChecked(self, v):
        self._c = bool(v)


def _window_ready_for_cv(ms_per_px=0.5, px_mm=0.35):
    import numpy as np
    win = _fresh_window()
    n = 60
    yy, xx = np.mgrid[0:n, 0:n]
    act = ms_per_px * xx
    win.session = types.SimpleNamespace(
        channels={"Vm": types.SimpleNamespace(
            maps=types.SimpleNamespace(activation=act))},
        pixel_size_mm=px_mm)
    win.cmb_show_chan = types.SimpleNamespace(currentText=lambda: "Vm")
    win.sp_px_mm = types.SimpleNamespace(value=lambda: px_mm)
    win.btn_cv = _FakeToggle(True)
    win._draw_map = lambda: None
    win._draw_trace = lambda: None
    win.lbl_cv = types.SimpleNamespace(
        setText=lambda *a: None, setStyleSheet=lambda *a: None,
        setTextFormat=lambda *a: None)
    return win


def _click(win, y, x):
    ev = types.SimpleNamespace(inaxes=win.map_ax, xdata=float(x),
                               ydata=float(y))
    win._on_map_click(ev)


def test_two_clicks_produce_a_velocity():
    win = _window_ready_for_cv()
    _click(win, 30, 10)
    assert win._cv_result is None, "one point is not yet a measurement"
    _click(win, 30, 50)
    r = win._cv_result
    assert r is not None and r.ok
    assert abs(r.speed_cm_s - 70.0) < 1e-6, r.speed_cm_s


def test_a_third_click_starts_a_new_measurement():
    """Not silently replacing one end of the previous line, which would make
    the number on screen a mix of two different measurements."""
    win = _window_ready_for_cv()
    _click(win, 30, 10); _click(win, 30, 50)
    _click(win, 30, 20)
    assert win._cv_points == [(30, 20)]
    assert win._cv_result is None


def test_cv_measures_activation_even_when_another_map_is_displayed():
    """A velocity can only come from activation times; picking points while
    looking at the APD map must not divide a distance by an APD."""
    win = _window_ready_for_cv()
    win.cmb_map = types.SimpleNamespace(currentText=lambda: "APD/CaTD 80")
    _click(win, 30, 10); _click(win, 30, 50)
    assert abs(win._cv_result.speed_cm_s - 70.0) < 1e-6


def test_clicking_with_the_tool_off_still_selects_a_pixel():
    win = _window_ready_for_cv()
    win.btn_cv = _FakeToggle(False)
    _click(win, 12, 34)
    assert win.selected_px == (12, 34)
    assert win._cv_points == [], "no CV point should have been recorded"


def test_changing_the_pixel_size_rescales_the_shown_measurement():
    """The number on screen must never be left over from the old scale."""
    win = _window_ready_for_cv()
    _click(win, 30, 10); _click(win, 30, 50)
    first = win._cv_result.speed_cm_s
    win.sp_px_mm = types.SimpleNamespace(value=lambda: 0.70)
    win._on_pixel_size_changed(0.70)
    assert abs(win._cv_result.speed_cm_s - 2 * first) < 1e-6
    assert win.session.pixel_size_mm == 0.70


# --------------------------------------------------------------------------- #
# Cursors survive a new recording
#
# One animal is recorded at several cycle lengths and the traces are only
# comparable if they come from the same spot, so re-placing the crosshairs by
# eye on every load is both tedious and an invisible source of error.
# --------------------------------------------------------------------------- #
def _fresh_window():
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui
    return gui.MainWindow()


def test_cursors_are_placed_by_default_on_the_first_recording():
    win = _fresh_window()
    win._carry_over_cursors(64, 80)
    assert all(c is not None for c in win.cursors)
    assert win._cursors_carried_over is False


def test_cursors_are_kept_when_the_next_recording_is_the_same_size():
    win = _fresh_window()
    win._carry_over_cursors(64, 80)
    win.cursors = [(10, 12), (40, 60)]          # as if placed by hand
    win._carry_over_cursors(64, 80)             # another file, same camera
    assert win.cursors == [(10, 12), (40, 60)], \
        "hand-placed cursors must survive loading the next recording"
    assert win._cursors_carried_over is True


def test_cursors_are_dropped_when_they_would_fall_outside_the_frame():
    win = _fresh_window()
    win.cursors = [(10, 12), (40, 60)]
    win._carry_over_cursors(20, 20)             # a much smaller frame
    assert all(0 <= y < 20 and 0 <= x < 20 for y, x in win.cursors), \
        "a carried-over cursor must never sit off the new frame"
    assert win._cursors_carried_over is False


# --------------------------------------------------------------------------- #
# Redrawing the map must not resize it
#
# The map is redrawn on every click. ``colorbar(im, ax=...)`` takes the bar's
# width out of the axes it is given, so each redraw shrank the image a little.
# --------------------------------------------------------------------------- #
def _window_with_a_map():
    import numpy as np
    win = _fresh_window()
    img = np.arange(64 * 80, dtype=float).reshape(64, 80)
    img[:4, :4] = np.nan                       # off-tissue, as a real map has
    win._current_map = lambda: (img, "Vm")
    win.cmb_map = types.SimpleNamespace(currentText=lambda: "Activation")
    win.selected_px = None
    return win


def test_redrawing_the_map_does_not_shrink_it():
    win = _window_with_a_map()
    win._draw_map()
    first = win.map_ax.get_position().bounds
    for _ in range(20):                        # twenty clicks
        win._draw_map()
    after = win.map_ax.get_position().bounds
    assert max(abs(a - b) for a, b in zip(first, after)) < 1e-9, \
        f"the map moved after repeated redraws: {first} -> {after}"


def test_the_map_keeps_its_declared_geometry():
    """``get_position(original=True)`` is the rect we asked for; the active
    position differs because an equal-aspect image shrinks its own box to fit,
    which is recomputed from the original each draw and so does not drift."""
    from omap import gui
    win = _window_with_a_map()
    for _ in range(5):
        win._draw_map()
    def same(got, want):        # a Bbox stores corners, so width is a subtraction
        return max(abs(a - b) for a, b in zip(got, want)) < 1e-9

    assert same(win.map_ax.get_position(original=True).bounds,
                gui.MainWindow.MAP_AX_RECT)
    assert same(win.map_cax.get_position(original=True).bounds,
                gui.MainWindow.MAP_CAX_RECT)


def test_only_one_colourbar_axes_survives_repeated_draws():
    """The old code removed and recreated the bar's axes each time; the new
    one reuses a single axes, and neither may leak."""
    win = _window_with_a_map()
    for _ in range(10):
        win._draw_map()
    assert len(win.map_fig.axes) == 2, \
        f"expected map + colour bar, got {len(win.map_fig.axes)} axes"


def test_an_empty_map_hides_the_colour_bar():
    win = _window_with_a_map()
    win._current_map = lambda: (None, "Vm")
    win._draw_map()
    assert not win.map_cax.get_visible(), \
        "an empty colour bar must not be left on screen"
    win._current_map = _window_with_a_map()._current_map
    win._draw_map()
    assert win.map_cax.get_visible(), "the bar must come back with the map"


# --------------------------------------------------------------------------- #
# The ROI tool disarms itself once a region has been drawn
#
# It used to stay armed, so the next click on the image -- to move a cursor,
# or a misplaced one -- silently replaced the ROI just drawn.
# --------------------------------------------------------------------------- #
class _FakeCombo:
    """Enough QComboBox for the ROI-mode switch, with the signal wired up."""

    def __init__(self, on_change):
        self._i = 0
        self._on_change = on_change

    def currentIndex(self):
        return self._i

    def setCurrentIndex(self, i):
        if i != self._i:
            self._i = i
            self._on_change(i)


def _window_ready_to_draw_roi(mode_index):
    import numpy as np
    win = _fresh_window()
    win.cmb_roi = _FakeCombo(lambda i: win._on_roi_mode_changed())
    win.cmb_roi.setCurrentIndex(mode_index)
    win._roi_shape_hw = lambda: (32, 40)
    win._after_roi_changed = lambda **k: None
    # run the deferred switch immediately instead of on the next event turn
    win._leave_roi_mode = win._roi_mode_off
    return win, np


def test_ellipse_roi_switches_back_to_cursor_mode():
    win, np = _window_ready_to_draw_roi(1)
    press = types.SimpleNamespace(xdata=8.0, ydata=6.0)
    release = types.SimpleNamespace(xdata=20.0, ydata=18.0)
    win._make_ellipse_cb()(press, release)
    assert win.roi_mask is not None and win.roi_mask.any()
    assert win.cmb_roi.currentIndex() == 0, \
        "the ROI tool must disarm itself once a region is drawn"


def test_freehand_roi_switches_back_to_cursor_mode():
    win, np = _window_ready_to_draw_roi(2)
    win._make_lasso_cb()([(5, 5), (25, 5), (25, 20), (5, 20)])
    assert win.roi_mask is not None and win.roi_mask.any()
    assert win.cmb_roi.currentIndex() == 0


def test_an_abandoned_drag_leaves_the_tool_armed():
    """A click that draws nothing must not disarm the tool -- the user is
    still trying to draw."""
    win, np = _window_ready_to_draw_roi(1)
    tiny = types.SimpleNamespace(xdata=8.0, ydata=6.0)
    win._make_ellipse_cb()(tiny, types.SimpleNamespace(xdata=8.1, ydata=6.1))
    assert win.roi_mask is None
    assert win.cmb_roi.currentIndex() == 1, \
        "a degenerate drag drew no ROI, so the tool should stay ready"

    win2, _ = _window_ready_to_draw_roi(2)
    win2._make_lasso_cb()([(5, 5), (6, 6)])     # too few vertices
    assert win2.roi_mask is None
    assert win2.cmb_roi.currentIndex() == 2


# --------------------------------------------------------------------------- #
# Open Recording and Save As remember separate folders
# --------------------------------------------------------------------------- #
def test_recording_and_export_folders_are_remembered_separately():
    """Saving a spreadsheet must not move Open Recording away from the data."""
    win = _fresh_window()
    seen = {}
    win._settings = lambda: types.SimpleNamespace(
        setValue=lambda k, v: seen.__setitem__(k, v),
        value=lambda k, d="", type=str: seen.get(k, d))

    data_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.dirname(data_dir)
    win._remember_dir("recording", os.path.join(data_dir, "rec.rsh"))
    win._remember_dir("export", os.path.join(results_dir, "out.xlsx"))

    assert win._remembered_dir("recording") == data_dir, \
        "exporting a workbook moved the recording folder"
    assert win._remembered_dir("export") == results_dir


def test_a_remembered_folder_that_no_longer_exists_is_ignored():
    """A folder on an unmounted drive must not open the dialog nowhere."""
    win = _fresh_window()
    win._settings = lambda: types.SimpleNamespace(
        setValue=lambda k, v: None,
        value=lambda k, d="", type=str: "/definitely/not/a/real/folder")
    assert win._remembered_dir("recording") == ""


# --------------------------------------------------------------------------- #
# Export goes to a scratch file that Excel can open straight away
# --------------------------------------------------------------------------- #
def test_scratch_paths_are_unique_per_export():
    win = _fresh_window()
    win.rsh_path = "/data/animal7/MC050808-004.rsh"
    a = win._scratch_path("omap_roi_apd_catd")
    b = win._scratch_path("calcium_kinetics")
    assert a != b
    assert a.endswith(".xlsx") and os.path.isdir(os.path.dirname(a))
    # the recording is named in the file, so three exports in a row are
    # distinguishable once they are all open in Excel
    assert "MC050808-004" in os.path.basename(a)
    import shutil
    shutil.rmtree(win._scratch_dir, ignore_errors=True)


def test_extension_follows_the_chosen_filter():
    from omap import gui
    assert gui._with_extension("/tmp/x", "Excel workbook (*.xlsx)") \
        == "/tmp/x.xlsx"
    assert gui._with_extension("/tmp/x", "CSV (*.csv)") == "/tmp/x.csv"
    # an extension typed by hand is not doubled up
    assert gui._with_extension("/tmp/x.csv", "CSV (*.csv)") == "/tmp/x.csv"
    # ...and a .csv name is honoured even under the Excel filter, because the
    # extension is what decides the format further down
    assert gui._with_extension("/tmp/x.csv", "Excel workbook (*.xlsx)") \
        == "/tmp/x.csv"


def test_stale_scratch_folders_are_pruned_but_fresh_ones_kept():
    import tempfile
    win = _fresh_window()
    root = tempfile.gettempdir()
    old = tempfile.mkdtemp(prefix="omap-exports-", dir=root)
    new = tempfile.mkdtemp(prefix="omap-exports-", dir=root)
    keep = tempfile.mkdtemp(prefix="not-ours-", dir=root)
    stale = time.time() - 30 * 86400
    os.utime(old, (stale, stale))
    os.utime(keep, (stale, stale))
    try:
        win._prune_old_scratch(keep_days=7)
        assert not os.path.isdir(old), "a stale scratch folder should be gone"
        assert os.path.isdir(new), "today's exports must not be deleted"
        assert os.path.isdir(keep), "only our own folders may be removed"
    finally:
        import shutil
        for d in (old, new, keep):
            shutil.rmtree(d, ignore_errors=True)


# --------------------------------------------------------------------------- #
# Dragging kinetics landmarks -- the handlers driven as the mouse would
# --------------------------------------------------------------------------- #
class _Event:
    """The few attributes the landmark handlers read off a Matplotlib event."""

    def __init__(self, ax, x, y, button=1):
        self.inaxes, self.xdata, self.ydata, self.button = ax, x, y, button
        self.canvas = types.SimpleNamespace(widgetlock=None)


def _window_with_calcium():
    import numpy as np
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui, calcium

    t = np.arange(300, dtype=float)
    tt = t[30:] - 30
    trace = np.full(300, 0.2)
    trace[30:] = 0.2 + 1.2 * (np.exp(-tt / 80.0) - np.exp(-tt / 8.0))
    win = gui.MainWindow()
    p = calcium.analyse_ca_transient(trace, 1000.0)
    win._ca_result = (t, trace, p)
    win._ca_ctx = {"fps": 1000.0, "baseline": p.baseline, "hint": None}
    win._ca_src_txt = "source: test"
    win._draw_calcium()
    return win, t, trace


def test_dragging_a_landmark_moves_it_and_updates_the_kinetics():
    win, t, trace = _window_with_calcium()
    before = win._ca_result[2].cad[50]
    tm, val = win._marks_display["Ca"]["CaD50"]
    win._marks_press("Ca", _Event(win.ca_ax, tm, val))
    assert win._marks_drag == ("Ca", "CaD50"), win._marks_drag
    win._marks_move("Ca", _Event(win.ca_ax, tm + 20.0, val))
    win._marks_release("Ca", _Event(win.ca_ax, tm + 20.0, val))
    assert win._marks_drag is None
    p = win._ca_result[2]
    assert "CaD50" in p.manual
    assert abs(p.cad[50] - (before + 20.0)) < 1.5, (before, p.cad[50])


def test_clicking_empty_space_starts_no_drag():
    win, t, trace = _window_with_calcium()
    win._marks_press("Ca", _Event(win.ca_ax, 250.0, 1.4))
    assert win._marks_drag is None
    win._marks_release("Ca", _Event(win.ca_ax, 250.0, 1.4))   # must not raise
    assert not win._ca_result[2].manual


def test_a_landmark_cannot_be_dragged_out_of_order():
    win, t, trace = _window_with_calcium()
    tm, val = win._marks_display["Ca"]["t0"]
    peak = win._ca_result[2].peak_ms
    win._marks_press("Ca", _Event(win.ca_ax, tm, val))
    win._marks_release("Ca", _Event(win.ca_ax, peak + 100.0, val))
    assert win._ca_result[2].t0_ms <= peak + 1e-6


def test_reset_puts_the_automatic_landmarks_back():
    win, t, trace = _window_with_calcium()
    auto = win._ca_result[2].cad[50]
    tm, val = win._marks_display["Ca"]["CaD50"]
    win._marks_press("Ca", _Event(win.ca_ax, tm, val))
    win._marks_release("Ca", _Event(win.ca_ax, tm + 20.0, val))
    assert win._ca_result[2].manual
    win._reset_landmarks("Ca")
    assert not win._ca_result[2].manual
    assert abs(win._ca_result[2].cad[50] - auto) < 1e-9


def test_reanalysing_drops_stale_hand_placed_landmarks():
    """Landmarks belong to the waveform they were placed on.  Analysing a
    different ROI must not inherit them: the marks would sit at times that
    mean nothing on the new transient, and the table would report them."""
    import numpy as np
    import types as _types
    win, t, trace = _window_with_calcium()

    class P:
        frame_interval_ms = 1.0
        fps = 1000.0

        def __init__(s):
            tt = np.arange(150, dtype=float)
            one = np.full(150, 0.2)
            one[20:] = 0.2 + (np.exp(-(tt[20:] - 20) / 60.0)
                              - np.exp(-(tt[20:] - 20) / 8.0))
            trace = np.tile(one, 8)
            s.dff = trace[:, None, None].astype("float32")
            s.mask = np.ones((1, 1), bool)
            s.amplitude = np.ones((1, 1), "float32")

    class Sess:
        cycle_length_ms = 150.0

        def __init__(s):
            s.channels = {"Ca": _types.SimpleNamespace(processed=P())}
            s.beats = np.array([k * 150 + 25 for k in range(8)], int)

    win.session = Sess()
    win.roi_mask = None
    win.time_ranges = {}
    win._marks_manual["Ca"] = {"CaD50": 123.0}
    win._analyse_calcium()
    assert win._marks_manual["Ca"] == {}, win._marks_manual["Ca"]
    assert not win._ca_result[2].manual


# --------------------------------------------------------------------------- #
# The Designer layouts themselves -- checked without Qt, by parsing the XML.
# This is what catches a control renamed or deleted in Qt Designer.
# --------------------------------------------------------------------------- #
def _ui_object_names(filename):
    import xml.etree.ElementTree as ET
    from omap import uiload
    tree = ET.parse(uiload.ui_path(filename))
    return {el.get("name") for el in tree.iter("widget")} | \
           {el.get("name") for el in tree.iter("spacer")}


def test_ui_files_are_valid_xml():
    for name in ("control_panel.ui", "channels_panel.ui"):
        names = _ui_object_names(name)
        assert names, f"{name} parsed but contains no widgets"


def test_ui_files_define_every_control_the_code_binds():
    from omap import uiload
    for filename, required in (
            ("control_panel.ui", uiload.CONTROL_PANEL_WIDGETS),
            ("channels_panel.ui", uiload.CHANNELS_PANEL_WIDGETS)):
        names = _ui_object_names(filename)
        missing = [n for n in required if n not in names]
        assert not missing, f"{filename} is missing: {missing}"


def test_no_duplicate_object_names():
    import xml.etree.ElementTree as ET
    from omap import uiload
    for filename in ("control_panel.ui", "channels_panel.ui"):
        tree = ET.parse(uiload.ui_path(filename))
        found = [el.get("name") for el in tree.iter("widget")]
        dupes = {n for n in found if found.count(n) > 1}
        assert not dupes, f"{filename} has duplicate objectNames: {dupes}"


# --------------------------------------------------------------------------- #
# The dark theme
# --------------------------------------------------------------------------- #
def _qss():
    from omap import uiload
    with open(uiload.ui_path("omap_theme.qss"), encoding="utf-8") as fh:
        return fh.read()


def test_theme_file_loads():
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui
    assert gui.load_stylesheet().strip(), "theme file is empty or missing"


def test_theme_styles_every_widget_class_the_app_uses():
    """A widget left unstyled inherits the global light text on a light
    background — the summary table was unreadable exactly this way."""
    import re
    from omap import uiload
    qss = _qss()
    with open(os.path.join(os.path.dirname(uiload.UI_DIR), "gui.py"),
              encoding="utf-8") as fh:
        code = fh.read()
    used = set(re.findall(r"QtWidgets\.(Q[A-Za-z]+)", code))
    # layouts and native macOS dialogs are not painted by the stylesheet
    skip = {"QHBoxLayout", "QVBoxLayout", "QFormLayout", "QGridLayout",
            "QLayout", "QSizePolicy",
            "QApplication", "QFileDialog", "QTableWidgetItem", "QFrame"}
    unstyled = sorted(w for w in used - skip if w not in qss)
    assert not unstyled, f"not styled by omap_theme.qss: {unstyled}"


def test_theme_palette_matches_the_code_constants():
    """gui.THEME feeds the matplotlib figures; in both light and dark mode
    it must agree with the palette the stylesheet is filled from."""
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import appearance
    pairs = {"app_bg": "bg", "card_bg": "card", "text": "text",
             "accent": "accent", "text_dim": "text2"}
    for mode in ("light", "dark"):
        code, pal = appearance.CODE_THEME[mode], appearance.PALETTES[mode]
        for ck, pk in pairs.items():
            assert code[ck].lower() == pal[pk].lower(), (mode, ck, pk)
        assert code["accent"].upper() == "#007AFF"
        assert set(code) == set(appearance.CODE_THEME["light"]), mode


def test_theme_tokens_all_resolve_in_both_modes():
    """Every @token@ in the template must be defined for light and dark."""
    import re
    install_qt_stubs()
    from omap import appearance, uiload
    qss = re.sub(r"/\*.*?\*/", "", _qss(), flags=re.S)   # comments aside
    tokens = set(re.findall(r"@([a-z_0-9]+)@", qss)) - {"UI_DIR"}
    for mode in ("light", "dark"):
        missing = tokens - set(appearance.PALETTES[mode])
        assert not missing, f"{mode}: undefined tokens {missing}"
        appearance.activate(mode)
        out = appearance.render_qss(qss, uiload.UI_DIR)
        assert not re.search(r"@[a-zA-Z_0-9]+@", out), mode
    appearance.activate("light")


def test_apple_palette_is_hig():
    from omap import appearance
    assert appearance.PALETTES["light"]["bg"] == "#F5F5F7"
    assert appearance.PALETTES["light"]["card"] == "#FFFFFF"
    assert appearance.PALETTES["dark"]["bg"] == "#000000"
    assert appearance.PALETTES["dark"]["card"] == "#1C1C1E"


def test_spring_settles_on_target_with_overshoot():
    """An under-damped spring overshoots a little and settles exactly."""
    from omap import appearance
    sp = appearance.Spring(0.0, response=0.35, damping=0.6)
    sp.target = 1.0
    peak, done = 0.0, False
    for _ in range(400):                       # 400 frames at 120 Hz
        done = sp._step(1 / 120)
        peak = max(peak, sp.value)
        if done:
            break
    assert done and sp.value == 1.0
    assert 1.0 < peak < 1.2, peak
    crit = appearance.Spring(0.0, response=0.35, damping=1.0)
    crit.target = 1.0
    for _ in range(400):
        crit._step(1 / 120)
        assert crit.value <= 1.0 + 1e-6        # critically damped: no bounce


def test_theme_syntax_is_balanced():
    qss = _qss()
    assert qss.count("{") == qss.count("}"), "unbalanced braces in the QSS"
    body = qss
    for a, b in (("/*", "*/"),):
        while a in body and b in body:
            body = body[:body.index(a)] + body[body.index(b) + 2:]
    assert "{}" not in body.replace(" ", ""), "empty rule in the QSS"


def test_styled_subcontrols_also_define_their_indicators():
    """Styling ::up-button or ::drop-down replaces the native sub-control,
    which also removes its arrow glyph.  Each must therefore have a matching
    arrow rule, or the stepper renders as a blank block."""
    qss = _qss()
    pairs = [("::up-button", "::up-arrow"),
             ("::down-button", "::down-arrow"),
             ("::drop-down", "::down-arrow")]
    missing = [need for styled, need in pairs
               if styled in qss and need not in qss]
    assert not missing, f"styled sub-controls with no arrow rule: {missing}"


def test_arrows_use_images_not_css_triangles():
    """Qt's stylesheet engine ignores the transparent-border triangle trick
    used on the web; arrows have to come from an image."""
    import re
    qss = _qss()
    for block in re.findall(r"[^}]*::(?:up|down)-arrow[^{]*\{([^}]*)\}", qss):
        if "border-left: 4px solid transparent" in block:
            raise AssertionError(
                "arrow drawn with CSS borders — Qt will render a blank box")
    assert "image: url(" in qss, "no arrow image referenced"


def test_arrow_images_exist():
    import re
    from omap import uiload
    qss = _qss()
    refs = set(re.findall(r'url\("?@UI_DIR@/([^")]+)"?\)', qss))
    assert refs, "no @UI_DIR@ image references found"
    # images exist once per appearance
    refs = {r.replace("@mode@", m) for r in refs for m in ("light", "dark")}
    missing = [f for f in sorted(refs)
               if not os.path.exists(uiload.ui_path(f))]
    assert not missing, f"stylesheet references missing images: {missing}"


def test_ui_dir_placeholder_is_substituted():
    """A relative url() would be resolved against the working directory."""
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui, uiload
    loaded = gui.load_stylesheet()
    assert "@UI_DIR@" not in loaded, "placeholder left unsubstituted"
    assert uiload.UI_DIR.replace(os.sep, "/") in loaded


def test_group_box_title_has_room():
    """The title is drawn in the margin above the frame; too small a
    margin-top prints it over the card's own top border."""
    import re
    qss = _qss()
    block = re.search(r"QGroupBox\s*\{([^}]*)\}", qss).group(1)
    m = re.search(r"margin-top:\s*(\d+)px", block)
    assert m, "QGroupBox has no margin-top"
    assert int(m.group(1)) >= 18, \
        f"margin-top {m.group(1)}px is too small for the title"


def test_checkable_indicators_define_both_states():
    """A styled indicator with only a :checked rule is invisible when off."""
    qss = _qss()
    for widget in ("QCheckBox::indicator", "QRadioButton::indicator"):
        if f"{widget}:checked" in qss:
            assert f"{widget}," in qss or f"{widget} " in qss, \
                f"{widget} has a :checked rule but no base rule"


def test_no_light_theme_colours_left_in_code():
    from omap import uiload
    path = os.path.join(os.path.dirname(uiload.UI_DIR), "gui.py")
    with open(path, encoding="utf-8") as fh:
        code = fh.read()
    stale = [c for c in ("#f0f0f0", "#fff4e0", "color:#555", "color:#036",
                         "color:#666", "color:#222") if c in code]
    assert not stale, f"light-theme colours still hardcoded: {stale}"


# --------------------------------------------------------------------------- #
# Opening the next recording: what carries over and what must not
# --------------------------------------------------------------------------- #
def _window_with_session(shape=(100, 128), tag="A"):
    import numpy as np
    install_qt_stubs()
    for mod in [m for m in sys.modules if m.startswith("omap.gui")]:
        del sys.modules[mod]
    from omap import gui

    class P:
        def __init__(s):
            s.dff = np.zeros((10,) + shape, np.float32)
            s.mask = np.ones(shape, bool)
        frame_interval_ms = 1.0

    class R:
        def __init__(s, name):
            s.name = name
            s.metadata_cols = 8
            s.width, s.height = shape[1], shape[0]
        n_frames = 10
        frame_interval_ms = 1.0
        duration_ms = 10.0

        @property
        def data(s):
            return np.zeros((10, s.height, s.width), np.float32)

    class C:
        def __init__(s, name):
            s.recording = R(name)
            s.processed = P()
            s.trace = np.zeros(10)

    class S:
        def __init__(s):
            s.channels = {"Vm": C(tag + "B"), "Ca": C(tag + "A")}
        beats = np.array([], int)
        cycle_length_ms = float("nan")

        def roles(s):
            return list(s.channels)

    win = gui.MainWindow()
    win._run_async = lambda fn, on_done, msg, with_progress=False: None
    for m in ("_redraw_raw", "_draw_waveforms", "_detect_beats",
              "_draw_roi_outline", "_update_channel_button",
              "_update_range_label"):
        setattr(win, m, lambda *a, **k: None)
    win.session = S()
    win.rsh_path = f"/x/{tag}.rsh"
    return gui, win, S


def test_window_sizing_is_screen_aware():
    """The window must not open at a hardcoded size wider than the screen; it
    scrolls horizontally when narrower than the content minimum."""
    import re
    from omap import uiload
    path = os.path.join(os.path.dirname(uiload.UI_DIR), "gui.py")
    with open(path, encoding="utf-8") as fh:
        code = fh.read()
    assert "self.resize(1500, 940)" not in code, \
        "window still opens at a fixed 1500x940"
    assert "_size_to_screen" in code, "screen-aware sizing helper missing"
    m = re.search(r"CONTENT_MIN_WIDTH\s*=\s*(\d+)", code)
    assert m, "CONTENT_MIN_WIDTH constant missing"
    mn = re.search(r"setMinimumSize\((\d+),", code)
    assert mn and int(mn.group(1)) < int(m.group(1)), \
        "window minimum width should be below the content minimum so the " \
        "horizontal scrollbar can appear"


def test_status_label_is_fixed_width():
    """The status text changes length while loading; a free-sizing label
    would move the progress bar sideways on every update."""
    import re
    from omap import uiload
    path = os.path.join(os.path.dirname(uiload.UI_DIR), "gui.py")
    with open(path, encoding="utf-8") as fh:
        code = fh.read()
    assert "self.busy_label.setFixedWidth(" in code, \
        "busy_label must have a fixed width or the progress bar shifts"
    assert re.search(r"BUSY_LABEL_WIDTH\s*=\s*\d+", code), \
        "BUSY_LABEL_WIDTH constant is missing"


def test_progress_text_does_not_repeat_the_percentage():
    """The bar draws its own percentage; repeating it only lengthens the
    label and pushes against the fixed width."""
    from omap import uiload
    path = os.path.join(os.path.dirname(uiload.UI_DIR), "gui.py")
    with open(path, encoding="utf-8") as fh:
        code = fh.read()
    body = code[code.index("def _on_progress"):]
    body = body[:body.index("\n    def ", 10)]
    label_line = [ln for ln in body.splitlines()
                  if "_set_busy_text" in ln]
    assert label_line, "_on_progress should route text through _set_busy_text"
    assert "{pct}%" not in body.split("statusBar")[0], \
        "percentage repeated in the label text"


def test_roi_is_kept_when_opening_the_next_recording():
    """One animal at several pacing cycle lengths must share a ROI."""
    gui, win, S = _window_with_session()
    win.roi_mask = gui.ellipse_mask((100, 128), 28, 112, 9, 9)
    win.roi_shape = ("ellipse", (28, 112, 9, 9))
    before = int(win.roi_mask.sum())
    win.session = S()
    win._after_load(win.session)
    assert win.roi_mask is not None, "ROI was dropped between recordings"
    assert int(win.roi_mask.sum()) == before
    assert win._roi_carried_over is True


def test_sampling_range_is_not_kept_between_recordings():
    """It is an absolute time window; at another cycle length it would point
    somewhere arbitrary and quietly measure the wrong beat."""
    gui, win, S = _window_with_session()
    win.time_ranges = {"Vm": (1194.0, 1344.0), "Ca": (1200.0, 1350.0)}
    win.session = S()
    win._after_load(win.session)
    assert win.time_ranges == {}, "stale sampling range carried over"


def test_roi_dropped_when_the_frame_size_changes():
    gui, win, S = _window_with_session()
    win.roi_mask = gui.ellipse_mask((100, 128), 28, 112, 9, 9)
    win.roi_shape = ("ellipse", (28, 112, 9, 9))
    gui2, win2, S2 = _window_with_session(shape=(50, 64), tag="B")
    win2.roi_mask = win.roi_mask          # a ROI from a differently sized frame
    win2.roi_shape = win.roi_shape
    win2._after_load(win2.session)
    assert win2.roi_mask is None, "mismatched ROI should have been dropped"


if __name__ == "__main__":
    failures = 0
    for fname, fn in sorted(globals().items()):
        if fname.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {fname}")
            except Exception as exc:
                failures += 1
                print(f"FAIL {fname}: {type(exc).__name__}: {exc}")
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)


def test_baseline_is_drawn_and_can_be_dragged():
    """The dashed baseline line is grabbed near its level, moved, and the
    kinetics are recomputed from the hand-set baseline; Auto baseline
    restores the automatic one."""
    win, t, trace = _window_with_calcium()
    p0 = win._ca_result[2]
    assert win._baseline_artist["Ca"] is not None
    assert not p0.baseline_manual
    y0 = p0.baseline
    win._marks_press("Ca", _Event(win.ca_ax, 8.0, y0))
    assert win._marks_drag == ("Ca", "__baseline__"), win._marks_drag
    new = y0 + 0.1 * p0.amplitude
    win._marks_move("Ca", _Event(win.ca_ax, 8.0, new))
    win._marks_release("Ca", _Event(win.ca_ax, 8.0, new))
    p = win._ca_result[2]
    assert p.baseline_manual and abs(p.baseline - new) < 1e-9
    assert abs(p.baseline_auto - y0) < 1e-9
    assert p.cad[80] < p0.cad[80]
    rows = {r[0]: r for r in __import__("omap.calcium", fromlist=["x"])
            .params_table(p)}
    assert rows["CaD80"][-1].startswith("manual: baseline")
    win._reset_baseline("Ca")
    p2 = win._ca_result[2]
    assert not p2.baseline_manual and abs(p2.cad[80] - p0.cad[80]) < 1e-9


def test_hand_set_baseline_is_kept_for_the_same_roi_and_range():
    """Stored on the session: re-analysing the same waveform keeps it (and the
    ROI results use it); another range is another waveform."""
    import numpy as np
    import types as _types
    from omap import pipeline
    win, t, trace = _window_with_calcium()

    class P:
        frame_interval_ms = 1.0
        fps = 1000.0

        def __init__(s):
            tt = np.arange(150, dtype=float)
            one = np.full(150, 0.2)
            one[20:] = 0.2 + (np.exp(-(tt[20:] - 20) / 60.0)
                              - np.exp(-(tt[20:] - 20) / 8.0))
            s.dff = np.tile(one, 8)[:, None, None].astype("float32")
            s.mask = np.ones((1, 1), bool)
            s.amplitude = np.ones((1, 1), "float32")

    class Sess:
        cycle_length_ms = 150.0

        def __init__(s):
            s.channels = {"Ca": _types.SimpleNamespace(processed=P())}
            s.beats = np.array([k * 150 + 25 for k in range(8)], int)

    win.session = Sess()
    win.roi_mask = None
    win.time_ranges = {"Ca": (300.0, 800.0)}
    win._analyse_calcium()
    auto = win._ca_result[2]
    win._baseline_manual["Ca"] = auto.baseline + 0.05 * auto.amplitude
    win._recompute_kinetics("Ca")
    hand = win._ca_result[2]
    assert hand.baseline_manual
    win._analyse_calcium()                      # same ROI, same range
    again = win._ca_result[2]
    assert again.baseline_manual and again.cad == hand.cad
    assert pipeline.baseline_offset(win.session, "Ca") > 0
    win.time_ranges = {"Ca": (300.0, 950.0)}    # another waveform
    win._analyse_calcium()
    assert not win._ca_result[2].baseline_manual


def test_undo_redo_sampling_range_roi_and_landmarks():
    """Cmd+Z puts back the range, the ROI and the landmarks / baseline, in
    reverse order; Cmd+Shift+Z re-applies them."""
    import numpy as np
    win, t, trace = _window_with_calcium()
    win._kin_gen["Ca"] = 1
    win._wave_axes = []
    win.time_ranges = {}
    win._make_span_cb("Ca")(100.0, 300.0)
    win._make_span_cb("Ca")(400.0, 500.0)
    assert win.time_ranges["Ca"] == (400.0, 500.0)
    # ROI drawn
    win.session = None
    m = np.zeros((4, 4), bool)
    m[1:3, 1:3] = True
    win._push_undo("roi")
    win.roi_mask, win.roi_shape = m, ("ellipse", (2, 2, 1, 1))
    # baseline dragged
    p0 = win._ca_result[2]
    win._marks_press("Ca", _Event(win.ca_ax, 8.0, p0.baseline))
    new = p0.baseline + 0.1 * p0.amplitude
    win._marks_release("Ca", _Event(win.ca_ax, 8.0, new))
    assert win._ca_result[2].baseline_manual

    win._undo()                                   # baseline
    assert not win._ca_result[2].baseline_manual
    win._undo()                                   # ROI
    assert win.roi_mask is None
    win._undo()                                   # second range
    assert win.time_ranges["Ca"] == (100.0, 300.0)
    win._redo()
    assert win.time_ranges["Ca"] == (400.0, 500.0)
    win._redo()
    assert win.roi_mask is not None and win.roi_mask.sum() == 4
    win._redo()
    assert win._ca_result[2].baseline_manual

    # a landmark entry made on a waveform that has since been re-analysed
    # no longer applies and is skipped
    win._undo_stack.clear()
    win._push_undo("marks", "Ca")
    win._kin_gen["Ca"] += 1
    win._undo()
    assert win._ca_result[2].baseline_manual


def test_o2014_single_switch_applies_2014_compatible_settings():
    """One switch only: building the window applies the 2014-compatible
    settings, and the old foot % / rule / compat controls are gone."""
    from omap import omap2014 as o2014
    o2014.set_compat(False)
    try:
        win = _fresh_window()
        assert hasattr(win, "chk_o2014_rules")
        for name in ("spin_o2014_foot", "cmb_o2014_rule", "chk_o2014_compat"):
            assert not hasattr(win, name)
        assert o2014.SETTINGS.foot_pct == 40.0
        assert o2014.SETTINGS.rule == "first"
        assert o2014.SETTINGS.end_fallback
    finally:
        o2014.set_compat(True)


# ---- sampling range: drag one edge, type start / end ----------------------
class _RSpin:
    def __init__(self, v=-1.0): self.v = v; self.enabled = True
    def value(self): return self.v
    def setValue(self, v): self.v = float(v)
    def blockSignals(self, *_): return False
    def setEnabled(self, on): self.enabled = bool(on)


def _window_with_range_axes():
    import types as _t
    import numpy as np
    from matplotlib.figure import Figure
    win = _fresh_window()
    proc = _t.SimpleNamespace(frame_interval_ms=1.0,
                              dff=np.zeros((1000, 4, 4), np.float32))
    chans = {r: _t.SimpleNamespace(processed=proc) for r in ("Vm", "Ca")}
    win.session = _t.SimpleNamespace(channels=chans, roles=lambda: ["Vm", "Ca"],
                                     beats=np.array([], int))
    fig = Figure(figsize=(6, 4))
    axes = fig.subplots(2, 1, sharex=True)
    for ax in axes:
        ax.set_xlim(0, 1000)
    fig.canvas.draw()
    win._wave_axes = list(axes)
    win._range_spins = {r: (_RSpin(), _RSpin()) for r in ("Vm", "Ca")}
    win.time_ranges = {"Vm": (233.0, 296.0), "Ca": (233.0, 312.0)}
    return win, axes


def _ev(ax, t, name, button=1):
    import types as _t
    x, y = ax.transData.transform((t, 0.5 * sum(ax.get_ylim())))
    return _t.SimpleNamespace(inaxes=ax, x=x, y=y, xdata=t, button=button,
                              name=name)


def test_dragging_the_end_line_moves_only_the_end():
    win, (ax_vm, ax_ca) = _window_with_range_axes()
    press = _ev(ax_vm, 296.0, "button_press_event")
    assert win._span_blocked(press)          # the span selector stands aside
    win._on_wave_edge_press(press)
    assert win._edge_drag[:2] == ("Vm", "end")
    win._on_wave_edge_motion(_ev(ax_vm, 310.4, "motion_notify_event"))
    win._on_wave_edge_release(_ev(ax_vm, 310.4, "button_release_event"))
    assert win._edge_drag is None
    assert win.time_ranges["Vm"] == (233.0, 310.0)     # start kept, snapped
    assert win.time_ranges["Ca"] == (233.0, 312.0)     # other channel untouched
    win._undo()
    assert win.time_ranges["Vm"] == (233.0, 296.0)


def test_dragging_the_start_line_cannot_pass_the_end():
    win, (ax_vm, ax_ca) = _window_with_range_axes()
    win._on_wave_edge_press(_ev(ax_ca, 233.0, "button_press_event"))
    assert win._edge_drag[:2] == ("Ca", "start")
    win._on_wave_edge_motion(_ev(ax_ca, 500.0, "motion_notify_event"))
    win._on_wave_edge_release(_ev(ax_ca, 500.0, "button_release_event"))
    assert win.time_ranges["Ca"] == (311.0, 312.0)     # one frame before end


def test_press_away_from_edges_draws_a_new_range():
    win, (ax_vm, ax_ca) = _window_with_range_axes()
    press = _ev(ax_vm, 600.0, "button_press_event")
    assert not win._span_blocked(press)
    win._on_wave_edge_press(press)
    assert win._edge_drag is None


def test_typed_start_and_end_set_the_range_and_follow_changes():
    win, (ax_vm, ax_ca) = _window_with_range_axes()
    s0, s1 = win._range_spins["Ca"]
    s0.setValue(739.4); s1.setValue(816.0)
    win._on_range_spin("Ca")
    assert win.time_ranges["Ca"] == (739.0, 816.0)
    # end before start is refused and the boxes show the range again
    s1.setValue(700.0)
    win._on_range_spin("Ca")
    assert win.time_ranges["Ca"] == (739.0, 816.0)
    assert s1.value() == 816.0
    # both blank -> whole recording for that channel
    s0.setValue(-1.0); s1.setValue(-1.0)
    win._on_range_spin("Ca")
    assert "Ca" not in win.time_ranges
    # undo restores the typed range, and the boxes follow
    win._undo()
    assert win.time_ranges["Ca"] == (739.0, 816.0)
    assert (s0.value(), s1.value()) == (739.0, 816.0)
    # a range dragged on the waveform shows up in the boxes too
    win._make_span_cb("Vm")(100.2, 180.7)
    v0, v1 = win._range_spins["Vm"]
    assert (v0.value(), v1.value()) == (100.0, 181.0)
