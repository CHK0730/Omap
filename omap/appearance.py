"""
appearance.py -- the Apple-style (Human Interface Guidelines) look of OMap V4.

Everything visual that a stylesheet alone cannot do lives here:

* **Light / dark palettes**  #F5F5F7 + #FFFFFF cards (light) or #000000 +
  #1C1C1E cards (dark), with #007AFF as the single interactive accent.  The
  mode follows macOS at launch unless View ▸ Appearance pins it.
* **Spring physics**  every animated state change (segmented thumb, switch
  knob, press feedback, sheet presentation) is driven by a damped harmonic
  spring, integrated in real time -- not by a fixed easing curve -- so a
  change interrupted halfway carries its velocity into the next one, exactly
  as UIKit / SwiftUI springs do.
* **Press feedback**  any push / tool button scales to 95 % while held and
  springs back on release (the Qt equivalent of ``active:scale-95``).
* **SegmentedControl**  an iOS / macOS style segmented control with a sliding
  thumb.  It can stand in for a short QComboBox or for a QTabWidget's tab bar
  without touching the code that reads them: the original widget stays the
  source of truth.
* **Switches**  QCheckBox indicators are drawn as animated iOS switches by
  :class:`AppleStyle` (a QProxyStyle), so checkboxes loaded from Qt Designer
  files change look without any change to the layouts.
* **Diffuse card shadows**  soft, wide, low-opacity ambient shadows painted
  behind cards (no hard black drop shadows).
* **Sheets**  a modal dialog dims and *blurs* the window behind it and springs
  into place.

Nothing here changes what the program computes.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets

ACCENT = "#007AFF"

# --------------------------------------------------------------------------- #
# Palettes
# --------------------------------------------------------------------------- #
# Tokens used by omap_theme.qss (written there as @token@).  Kept as hex or
# rgba() literals Qt's stylesheet parser understands.
PALETTES = {
    "light": {
        "mode": "light",
        "bg": "#F5F5F7",
        "card": "#FFFFFF",
        "elevated": "#FFFFFF",
        "fill": "#EFEFF1",            # tertiary system fill on a card
        "fill_hover": "#E6E6EA",
        "fill_pressed": "#DADADF",
        "hairline": "rgba(0, 0, 0, 0.07)",
        "separator": "#E5E5EA",
        "separator_strong": "#D1D1D6",
        "text": "#1D1D1F",
        "text2": "#6E6E73",
        "text3": "#AEAEB2",
        "accent": ACCENT,
        "accent_hover": "#0071EB",
        "accent_pressed": "#0062CC",
        "accent_tint": "rgba(0, 122, 255, 0.12)",
        "accent_tint_hover": "rgba(0, 122, 255, 0.18)",
        "on_accent": "#FFFFFF",
        "navbar": "rgba(255, 255, 255, 0.72)",
        "scroll": "rgba(0, 0, 0, 0.22)",
        "scroll_hover": "rgba(0, 0, 0, 0.38)",
        "tooltip": "rgba(255, 255, 255, 0.96)",
        "green": "#248A3D", "green_tint": "rgba(52, 199, 89, 0.14)",
        "orange": "#C93400", "orange_tint": "rgba(255, 149, 0, 0.14)",
    },
    "dark": {
        "mode": "dark",
        "bg": "#000000",
        "card": "#1C1C1E",
        "elevated": "#2C2C2E",
        "fill": "#2C2C2E",
        "fill_hover": "#3A3A3C",
        "fill_pressed": "#48484A",
        "hairline": "rgba(255, 255, 255, 0.09)",
        "separator": "#38383A",
        "separator_strong": "#48484A",
        "text": "#F5F5F7",
        "text2": "#98989D",
        "text3": "#636366",
        "accent": ACCENT,
        "accent_hover": "#1A88FF",
        "accent_pressed": "#0066D6",
        "accent_tint": "rgba(0, 122, 255, 0.22)",
        "accent_tint_hover": "rgba(0, 122, 255, 0.30)",
        "on_accent": "#FFFFFF",
        "navbar": "rgba(28, 28, 30, 0.72)",
        "scroll": "rgba(255, 255, 255, 0.24)",
        "scroll_hover": "rgba(255, 255, 255, 0.40)",
        "tooltip": "rgba(44, 44, 46, 0.96)",
        "green": "#30D158", "green_tint": "rgba(48, 209, 88, 0.18)",
        "orange": "#FF9F0A", "orange_tint": "rgba(255, 159, 10, 0.18)",
    },
}

# The colour names the rest of the program (gui.THEME) reads.  Plots keep a
# dark "light-box" background in both modes: the traces are colour-coded to
# the crosshairs drawn on the (dark) fluorescence images -- cursor 1 white,
# cursor 2 yellow, Vm yellow, Ca white -- and those codes must keep reading.
CODE_THEME = {
    "light": {
        "app_bg": "#F5F5F7", "card_bg": "#FFFFFF", "input_bg": "#EFEFF1",
        "border": "#E5E5EA", "border_soft": "#D1D1D6",
        "text": "#1D1D1F", "text_dim": "#6E6E73", "text_mid": "#3A3A3C",
        "accent": ACCENT, "accent_hi": ACCENT,
        "warn_fg": "#C93400", "warn_bg": "#FFF4E5", "warn_border": "#FFD9A8",
        "plot_bg": "#1C1C1E",
        "legend_bg": "#2C2C2E",     # legends sit inside the dark plot area
        "grid_minor": "#2b552b", "grid_major": "#3f7f3f",
        "beat_mark": "#4f8ad6", "range_mark": "#FF9500",
    },
    "dark": {
        "app_bg": "#000000", "card_bg": "#1C1C1E", "input_bg": "#2C2C2E",
        "border": "#38383A", "border_soft": "#48484A",
        "text": "#F5F5F7", "text_dim": "#98989D", "text_mid": "#D1D1D6",
        "accent": ACCENT, "accent_hi": ACCENT,
        "warn_fg": "#FFB340", "warn_bg": "#2E2111", "warn_border": "#5C4115",
        "plot_bg": "#000000",
        "legend_bg": "#2C2C2E",
        "grid_minor": "#2b552b", "grid_major": "#3f7f3f",
        "beat_mark": "#3366aa", "range_mark": "#FF9F0A",
    },
}

APPEARANCE_CHOICES = ("system", "light", "dark")
_active = {"mode": "light", "palette": PALETTES["light"]}


def palette() -> dict:
    return _active["palette"]


def mode() -> str:
    return _active["mode"]


def qt_is_real() -> bool:
    """False under the stubbed Qt the construction tests use."""
    try:
        return isinstance(QtCore.qVersion(), str)
    except Exception:
        return False


def system_prefers_dark(app=None) -> bool:
    """Whether macOS (or the desktop) is in dark mode right now."""
    try:
        hints = (app or QtWidgets.QApplication.instance()).styleHints()
        scheme = hints.colorScheme()
        if scheme == QtCore.Qt.ColorScheme.Dark:
            return True
        if scheme == QtCore.Qt.ColorScheme.Light:
            return False
    except Exception:
        pass
    if sys.platform == "darwin":
        try:
            out = subprocess.run(
                ["defaults", "read", "-g", "AppleInterfaceStyle"],
                capture_output=True, text=True, timeout=2).stdout
            return "dark" in out.lower()
        except Exception:
            pass
    return False


def resolve_mode(choice: str, app=None) -> str:
    choice = (choice or "system").lower()
    env = os.environ.get("OMAP_APPEARANCE", "").lower()
    if env in ("light", "dark"):
        return env
    if choice in ("light", "dark"):
        return choice
    return "dark" if system_prefers_dark(app) else "light"


def activate(mode_name: str, theme: dict | None = None) -> dict:
    """Make ``mode_name`` current; update ``theme`` (gui.THEME) in place."""
    mode_name = mode_name if mode_name in PALETTES else "light"
    _active["mode"] = mode_name
    _active["palette"] = PALETTES[mode_name]
    if theme is not None:
        theme.update(CODE_THEME[mode_name])
    return _active["palette"]


def render_qss(template: str, ui_dir: str) -> str:
    """Fill @token@ placeholders of the stylesheet template."""
    out = template.replace("@UI_DIR@", ui_dir.replace(os.sep, "/"))
    for key, val in palette().items():
        out = out.replace(f"@{key}@", str(val))
    return out


def qcolor(spec: str) -> QtGui.QColor:
    """QColor from '#rrggbb' or 'rgba(r, g, b, a)' (a in 0..1)."""
    spec = spec.strip()
    if spec.startswith("rgba"):
        parts = [p.strip() for p in spec[spec.index("(") + 1:-1].split(",")]
        c = QtGui.QColor(int(parts[0]), int(parts[1]), int(parts[2]))
        c.setAlphaF(float(parts[3]))
        return c
    return QtGui.QColor(spec)


def mix(a: QtGui.QColor, b: QtGui.QColor, t: float) -> QtGui.QColor:
    t = max(0.0, min(1.0, t))
    return QtGui.QColor.fromRgbF(
        a.redF() + (b.redF() - a.redF()) * t,
        a.greenF() + (b.greenF() - a.greenF()) * t,
        a.blueF() + (b.blueF() - a.blueF()) * t,
        a.alphaF() + (b.alphaF() - a.alphaF()) * t)


def qt_palette() -> QtGui.QPalette:
    """A QPalette in step with the stylesheet, for anything Qt draws natively."""
    p = palette()
    pal = QtGui.QPalette()
    roles = QtGui.QPalette.ColorRole
    pal.setColor(roles.Window, qcolor(p["bg"]))
    pal.setColor(roles.WindowText, qcolor(p["text"]))
    pal.setColor(roles.Base, qcolor(p["card"]))
    pal.setColor(roles.AlternateBase, qcolor(p["fill"]))
    pal.setColor(roles.Text, qcolor(p["text"]))
    pal.setColor(roles.Button, qcolor(p["fill"]))
    pal.setColor(roles.ButtonText, qcolor(p["text"]))
    pal.setColor(roles.Highlight, qcolor(ACCENT))
    pal.setColor(roles.HighlightedText, QtGui.QColor("#FFFFFF"))
    pal.setColor(roles.ToolTipBase, qcolor(p["elevated"]))
    pal.setColor(roles.ToolTipText, qcolor(p["text"]))
    pal.setColor(roles.PlaceholderText, qcolor(p["text3"]))
    pal.setColor(roles.Link, qcolor(ACCENT))
    for grp in (QtGui.QPalette.ColorGroup.Disabled,):
        pal.setColor(grp, roles.WindowText, qcolor(p["text3"]))
        pal.setColor(grp, roles.Text, qcolor(p["text3"]))
        pal.setColor(grp, roles.ButtonText, qcolor(p["text3"]))
    return pal


# --------------------------------------------------------------------------- #
# Spring physics
# --------------------------------------------------------------------------- #
class _SpringDriver(QtCore.QObject):
    """One display-rate timer that advances every running spring."""

    _instance = None

    @classmethod
    def get(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        super().__init__()
        self._springs = []
        self._timer = QtCore.QTimer(self)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer)
        self._timer.setInterval(8)            # ~120 Hz (ProMotion-friendly)
        self._timer.timeout.connect(self._tick)
        self._clock = QtCore.QElapsedTimer()

    def add(self, spring):
        if spring not in self._springs:
            self._springs.append(spring)
        if not self._timer.isActive():
            self._clock.start()
            self._timer.start()

    def remove(self, spring):
        if spring in self._springs:
            self._springs.remove(spring)

    def _tick(self):
        dt = self._clock.restart() / 1000.0
        dt = min(max(dt, 0.001), 1 / 30)       # a stall must not explode it
        for s in list(self._springs):
            try:
                if s._step(dt):
                    self._springs.remove(s)
            except RuntimeError:               # its widget was deleted
                if s in self._springs:
                    self._springs.remove(s)
        if not self._springs:
            self._timer.stop()


class Spring:
    """A critically-or-under-damped spring, as SwiftUI's ``.spring``.

    ``response`` is the period (s) of the undamped oscillation and
    ``damping`` the damping ratio (1 = no overshoot, < 1 = bounce).  The
    value is integrated with semi-implicit Euler at a fixed 1/600 s sub-step,
    so the motion is independent of the display rate.
    """

    def __init__(self, value=0.0, response=0.35, damping=0.8,
                 on_change=None, on_settle=None):
        self.value = float(value)
        self.target = float(value)
        self.velocity = 0.0
        self.on_change = on_change
        self.on_settle = on_settle
        self.configure(response, damping)

    def configure(self, response, damping):
        self.k = (2 * math.pi / max(response, 1e-3)) ** 2
        self.c = 4 * math.pi * damping / max(response, 1e-3)

    def set_target(self, target, velocity=None):
        self.target = float(target)
        if velocity is not None:
            self.velocity = float(velocity)
        if not qt_is_real() or QtWidgets.QApplication.instance() is None:
            self.jump(target)
            return
        _SpringDriver.get().add(self)

    def jump(self, value):
        self.value = self.target = float(value)
        self.velocity = 0.0
        _SpringDriver.get().remove(self) if _SpringDriver._instance else None
        if self.on_change:
            self.on_change(self.value)

    @property
    def running(self):
        return _SpringDriver._instance is not None and \
            self in _SpringDriver._instance._springs

    def _step(self, dt):
        h = 1 / 600
        n = max(1, int(round(dt / h)))
        h = dt / n
        for _ in range(n):
            a = -self.k * (self.value - self.target) - self.c * self.velocity
            self.velocity += a * h
            self.value += self.velocity * h
        done = abs(self.value - self.target) < 5e-4 and \
            abs(self.velocity) < 5e-3
        if done:
            self.value = self.target
            self.velocity = 0.0
        if self.on_change:
            self.on_change(self.value)
        if done and self.on_settle:
            self.on_settle(self.value)
        return done


# --------------------------------------------------------------------------- #
# Press feedback: active:scale-95
# --------------------------------------------------------------------------- #
class ScaleEffect(QtWidgets.QGraphicsEffect):
    """Draws its widget scaled about its centre."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scale = 1.0

    def set_scale(self, s):
        self.scale = s
        self.update()

    def draw(self, painter):
        s = self.scale
        if abs(s - 1.0) < 1e-4:
            self.drawSource(painter)
            return
        res = self.sourcePixmap(QtCore.Qt.LogicalCoordinates)
        pm, offset = (res if isinstance(res, tuple) else (res, QtCore.QPoint()))
        if pm.isNull():
            self.drawSource(painter)
            return
        size = QtCore.QSizeF(pm.width() / pm.devicePixelRatio(),
                             pm.height() / pm.devicePixelRatio())
        rect = QtCore.QRectF(QtCore.QPointF(offset), size)
        c = rect.center()
        painter.save()
        painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        painter.translate(c)
        painter.scale(s, s)
        painter.translate(-c)
        painter.drawPixmap(QtCore.QPointF(offset), pm)
        painter.restore()


class PressFeedback(QtCore.QObject):
    """App-wide: buttons shrink to 95 % while pressed and spring back."""

    PRESSED = 0.95

    def __init__(self, parent=None):
        super().__init__(parent)
        self._springs = {}

    def _eligible(self, obj):
        if not isinstance(obj, (QtWidgets.QPushButton, QtWidgets.QToolButton)):
            return False
        if not obj.isEnabled() or not obj.isVisible():
            return False
        # never fight another effect someone set on purpose
        eff = obj.graphicsEffect()
        return eff is None or isinstance(eff, ScaleEffect)

    def _spring_for(self, w):
        key = id(w)
        entry = self._springs.get(key)
        if entry is not None:
            return entry[1]
        eff = ScaleEffect(w)
        w.setGraphicsEffect(eff)

        def change(v, e=eff):
            try:
                e.set_scale(v)
            except RuntimeError:
                pass

        def settle(v, w=w, key=key):
            if v >= 0.9999 and key in self._springs:
                del self._springs[key]
                try:
                    w.setGraphicsEffect(None)   # back to direct painting
                except RuntimeError:
                    pass
        spring = Spring(1.0, response=0.30, damping=0.62,
                        on_change=change, on_settle=settle)
        self._springs[key] = (w, spring)
        w.destroyed.connect(lambda *_a, key=key: self._springs.pop(key, None))
        return spring

    def eventFilter(self, obj, event):          # noqa: N802 (Qt API)
        t = event.type()
        try:
            if t == QtCore.QEvent.MouseButtonPress and \
                    event.button() == QtCore.Qt.LeftButton and \
                    self._eligible(obj):
                sp = self._spring_for(obj)
                sp.configure(0.22, 0.9)          # quick, no bounce, going in
                sp.set_target(self.PRESSED)
            elif t in (QtCore.QEvent.MouseButtonRelease, QtCore.QEvent.Hide) \
                    and id(obj) in self._springs:
                sp = self._springs[id(obj)][1]
                sp.configure(0.38, 0.55)         # springy on the way out
                sp.set_target(1.0)
        except RuntimeError:
            pass
        return False


# --------------------------------------------------------------------------- #
# Switches (QCheckBox) and radio buttons, drawn by a proxy style
# --------------------------------------------------------------------------- #
class AppleStyle(QtWidgets.QProxyStyle):
    SWITCH_W, SWITCH_H = 36, 21

    def __init__(self, base="Fusion"):
        super().__init__(base)
        self._native = None
        if sys.platform == "darwin":
            try:
                self._native = QtWidgets.QStyleFactory.create("macos")
            except Exception:
                self._native = None

    # native message-box icons on the Mac
    def standardIcon(self, sp, opt=None, widget=None):  # noqa: N802
        if self._native is not None:
            try:
                return self._native.standardIcon(sp, opt, None)
            except Exception:
                pass
        return super().standardIcon(sp, opt, widget)

    def pixelMetric(self, m, opt=None, widget=None):    # noqa: N802
        PM = QtWidgets.QStyle.PixelMetric
        if m == PM.PM_IndicatorWidth:
            return self.SWITCH_W
        if m == PM.PM_IndicatorHeight:
            return self.SWITCH_H
        if m in (PM.PM_ExclusiveIndicatorWidth,
                 PM.PM_ExclusiveIndicatorHeight):
            return 18
        if m == PM.PM_CheckBoxLabelSpacing:
            return 8
        return super().pixelMetric(m, opt, widget)

    def styleHint(self, hint, opt=None, widget=None, ret=None):  # noqa: N802
        H = QtWidgets.QStyle.StyleHint
        if hint == H.SH_ComboBox_Popup:
            return 0                     # a plain rounded list, not a menu
        return super().styleHint(hint, opt, widget, ret)

    def _progress(self, w, checked):
        sp = getattr(w, "_apple_spring", None) if w is not None else None
        if sp is None and isinstance(w, QtWidgets.QAbstractButton):
            def change(_v, w=w):
                try:
                    w.update()
                except RuntimeError:
                    pass
            sp = Spring(1.0 if checked else 0.0, response=0.34, damping=0.74,
                        on_change=change)
            w._apple_spring = sp
            w.toggled.connect(lambda on, s=sp: s.set_target(1.0 if on else 0.0))
            w.pressed.connect(w.update)
            w.released.connect(w.update)
        if sp is None:
            return 1.0 if checked else 0.0
        return sp.value

    def drawPrimitive(self, el, opt, p, widget=None):   # noqa: N802
        PE = QtWidgets.QStyle.PrimitiveElement
        if el == PE.PE_IndicatorCheckBox and not isinstance(
                widget, (QtWidgets.QAbstractItemView, type(None))):
            self._draw_switch(opt, p, widget)
            return
        if el == PE.PE_IndicatorRadioButton:
            self._draw_radio(opt, p, widget)
            return
        if el == PE.PE_FrameFocusRect:
            return                       # Apple uses rings, not dotted boxes
        super().drawPrimitive(el, opt, p, widget)

    def _draw_switch(self, opt, p, w):
        S = QtWidgets.QStyle.StateFlag
        pal = palette()
        checked = bool(opt.state & S.State_On)
        t = self._progress(w, checked)
        enabled = bool(opt.state & S.State_Enabled)
        down = bool(opt.state & S.State_Sunken)
        r = QtCore.QRectF(opt.rect)
        h = min(r.height(), self.SWITCH_H)
        wdt = min(r.width(), self.SWITCH_W)
        track = QtCore.QRectF(r.x(), r.y() + (r.height() - h) / 2, wdt, h)
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        if not enabled:
            p.setOpacity(0.42)
        off = qcolor("#E9E9EB" if pal["mode"] == "light" else "#39393D")
        on = qcolor(ACCENT)
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(mix(off, on, t))
        p.drawRoundedRect(track, h / 2, h / 2)
        # knob: white, with a soft two-layer ambient shadow; it stretches a
        # little while pressed, as on iOS
        pad = 2.0
        d = h - 2 * pad
        stretch = 4.0 if down else 0.0
        kw = d + stretch
        x0 = track.x() + pad
        x1 = track.right() - pad - kw
        x = x0 + (x1 - x0) * max(-0.08, min(1.08, t))
        knob = QtCore.QRectF(x, track.y() + pad, kw, d)
        for grow, alpha, dy in ((1.6, 0.06, 1.4), (0.6, 0.10, 0.6)):
            p.setBrush(QtGui.QColor(0, 0, 0, int(255 * alpha)))
            p.drawRoundedRect(knob.adjusted(-grow, -grow + dy, grow, grow + dy),
                              d / 2 + grow, d / 2 + grow)
        p.setBrush(QtGui.QColor("#FFFFFF"))
        p.drawRoundedRect(knob, d / 2, d / 2)
        p.restore()

    def _draw_radio(self, opt, p, w):
        S = QtWidgets.QStyle.StateFlag
        pal = palette()
        checked = bool(opt.state & S.State_On)
        t = self._progress(w, checked) if isinstance(
            w, QtWidgets.QAbstractButton) else (1.0 if checked else 0.0)
        r = QtCore.QRectF(opt.rect).adjusted(1, 1, -1, -1)
        side = min(r.width(), r.height())
        r = QtCore.QRectF(r.center().x() - side / 2, r.center().y() - side / 2,
                          side, side)
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        if not opt.state & S.State_Enabled:
            p.setOpacity(0.42)
        p.setPen(QtGui.QPen(qcolor(pal["separator_strong"]), 1))
        p.setBrush(mix(qcolor(pal["card"]), qcolor(ACCENT), t))
        p.drawEllipse(r)
        dot = side * 0.38 * max(0.0, min(1.2, t))
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor("#FFFFFF"))
        p.drawEllipse(r.center(), dot / 2, dot / 2)
        p.restore()


# --------------------------------------------------------------------------- #
# Segmented control
# --------------------------------------------------------------------------- #
class SegmentedControl(QtWidgets.QWidget):
    """iOS / macOS segmented control with a spring-driven sliding thumb.

    ``activated(int)`` fires on a user choice; ``setCurrentIndex`` moves it
    from code (animated if the control is visible).
    """

    activated = QtCore.Signal(int)

    def __init__(self, items=(), parent=None, *, height=30, font_px=13,
                 pad=14, equal=True):
        super().__init__(parent)
        self._items = list(items)
        self._tips = []
        self._index = 0
        self._height = height
        self._font_px = font_px
        self._pad = pad
        self._equal = equal
        self._hover = -1
        self._pressed = -1
        self._pos = Spring(0.0, response=0.36, damping=0.80,
                           on_change=lambda _v: self._safe_update())
        self._squeeze = Spring(1.0, response=0.28, damping=0.70,
                               on_change=lambda _v: self._safe_update())
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAttribute(QtCore.Qt.WA_Hover, True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred,
                           QtWidgets.QSizePolicy.Fixed)

    # ---- API
    def setItems(self, items, tips=None):                     # noqa: N802
        self._items = list(items)
        self._tips = list(tips or [])
        self._index = max(0, min(self._index, len(self._items) - 1))
        self._pos.jump(self._index)
        self.updateGeometry()
        self._safe_update()

    def items(self):
        return list(self._items)

    def currentIndex(self):                                   # noqa: N802
        return self._index

    def setCurrentIndex(self, i, animate=True):               # noqa: N802
        if not self._items:
            return
        i = max(0, min(int(i), len(self._items) - 1))
        self._index = i
        if animate and self.isVisible():
            self._pos.set_target(i)
        else:
            self._pos.jump(i)
        self._safe_update()

    # ---- geometry
    def _font(self, bold=False):
        f = QtGui.QFont(self.font())
        f.setPixelSize(self._font_px)
        f.setWeight(QtGui.QFont.DemiBold if bold else QtGui.QFont.Medium)
        return f

    def _seg_widths(self):
        fm = QtGui.QFontMetricsF(self._font(True))
        ws = [fm.horizontalAdvance(t) + 2 * self._pad for t in self._items]
        if self._equal and ws:
            m = max(ws)
            ws = [m] * len(ws)
        return ws

    def sizeHint(self):                                       # noqa: N802
        ws = self._seg_widths()
        return QtCore.QSize(int(math.ceil(sum(ws) + 4)), self._height)

    def minimumSizeHint(self):                                # noqa: N802
        return self.sizeHint()

    def _rects(self):
        """Segment rectangles, scaled to the widget's actual width."""
        inset = 2.0
        ws = self._seg_widths()
        avail = self.width() - 2 * inset
        total = sum(ws) or 1.0
        k = avail / total
        x = inset
        out = []
        for wv in ws:
            out.append(QtCore.QRectF(x, inset, wv * k, self.height() - 2 * inset))
            x += wv * k
        return out

    def _index_at(self, pos):
        for i, r in enumerate(self._rects()):
            if r.contains(QtCore.QPointF(pos)):
                return i
        return -1

    # ---- painting
    def _safe_update(self):
        try:
            self.update()
        except RuntimeError:
            pass

    def paintEvent(self, _ev):                                # noqa: N802
        if not self._items:
            return
        pal = palette()
        dark = pal["mode"] == "dark"
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        p.setRenderHint(QtGui.QPainter.TextAntialiasing, True)
        if not self.isEnabled():
            p.setOpacity(0.45)
        full = QtCore.QRectF(self.rect())
        rad = full.height() / 2
        # track
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(qcolor("rgba(118, 118, 128, 0.24)" if dark
                          else "rgba(118, 118, 128, 0.12)"))
        p.drawRoundedRect(full, rad, rad)
        rects = self._rects()
        # hover wash on an unselected segment
        if 0 <= self._hover < len(rects) and self._hover != self._index:
            hr = rects[self._hover].adjusted(1, 1, -1, -1)
            p.setBrush(qcolor("rgba(118, 118, 128, 0.16)" if dark
                              else "rgba(118, 118, 128, 0.10)"))
            p.drawRoundedRect(hr, hr.height() / 2, hr.height() / 2)
        # separators between segments that touch neither side of the thumb
        pos = self._pos.value
        sep = qcolor("rgba(255, 255, 255, 0.16)" if dark
                     else "rgba(60, 60, 67, 0.18)")
        for i in range(1, len(rects)):
            near = min(abs(pos - i), abs(pos - (i - 1)))
            alpha = max(0.0, min(1.0, near - 0.3))
            if alpha <= 0:
                continue
            c = QtGui.QColor(sep)
            c.setAlphaF(sep.alphaF() * alpha)
            x = rects[i].x()
            p.setPen(QtGui.QPen(c, 1))
            p.drawLine(QtCore.QPointF(x, full.height() * 0.28),
                       QtCore.QPointF(x, full.height() * 0.72))
        # thumb, interpolated between segment rectangles
        lo = int(max(0, min(len(rects) - 1, math.floor(pos))))
        hi = min(len(rects) - 1, lo + 1)
        f = pos - lo
        a, b = rects[lo], rects[hi]
        thumb = QtCore.QRectF(a.x() + (b.x() - a.x()) * f, a.y(),
                              a.width() + (b.width() - a.width()) * f,
                              a.height())
        sq = self._squeeze.value
        if abs(sq - 1) > 1e-4:
            c = thumb.center()
            thumb = QtCore.QRectF(c.x() - thumb.width() * sq / 2,
                                  c.y() - thumb.height() * sq / 2,
                                  thumb.width() * sq, thumb.height() * sq)
        tr = thumb.height() / 2
        p.setPen(QtCore.Qt.NoPen)
        for grow, alpha, dy in ((3.0, 0.035, 2.0), (1.0, 0.07, 1.0)):
            p.setBrush(QtGui.QColor(0, 0, 0, int(255 * alpha * (2.2 if dark else 1))))
            p.drawRoundedRect(thumb.adjusted(-grow, -grow + dy, grow, grow + dy),
                              tr + grow, tr + grow)
        p.setBrush(qcolor("#636366" if dark else "#FFFFFF"))
        p.setPen(QtGui.QPen(qcolor("rgba(0, 0, 0, 0.04)"), 0.5))
        p.drawRoundedRect(thumb, tr, tr)
        # labels
        text = qcolor(pal["text"])
        for i, r in enumerate(rects):
            sel = (i == self._index)
            p.setFont(self._font(bold=sel))
            c = QtGui.QColor(text)
            if i == self._pressed and not sel:
                c.setAlphaF(0.45)
            elif not sel:
                c.setAlphaF(0.82)
            p.setPen(c)
            p.drawText(r, QtCore.Qt.AlignCenter, self._items[i])
        if self.hasFocus() and self.isEnabled():
            ring = QtGui.QColor(ACCENT)
            ring.setAlphaF(0.45)
            p.setPen(QtGui.QPen(ring, 2.5))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawRoundedRect(full.adjusted(1.25, 1.25, -1.25, -1.25),
                              rad - 1, rad - 1)
        p.end()

    # ---- interaction
    def mouseMoveEvent(self, ev):                             # noqa: N802
        i = self._index_at(ev.position().toPoint()
                           if hasattr(ev, "position") else ev.pos())
        if i != self._hover:
            self._hover = i
            tip = self._tips[i] if 0 <= i < len(self._tips) else ""
            if tip:
                self.setToolTip(tip)
            self._safe_update()
        super().mouseMoveEvent(ev)

    def leaveEvent(self, ev):                                 # noqa: N802
        self._hover = -1
        self._safe_update()
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):                            # noqa: N802
        if ev.button() != QtCore.Qt.LeftButton:
            return
        pt = ev.position().toPoint() if hasattr(ev, "position") else ev.pos()
        self._pressed = self._index_at(pt)
        if self._pressed == self._index:
            self._squeeze.configure(0.22, 0.9)
            self._squeeze.set_target(0.95)
        self._safe_update()

    def mouseReleaseEvent(self, ev):                          # noqa: N802
        pt = ev.position().toPoint() if hasattr(ev, "position") else ev.pos()
        i = self._index_at(pt)
        pressed, self._pressed = self._pressed, -1
        self._squeeze.configure(0.38, 0.55)
        self._squeeze.set_target(1.0)
        if i >= 0 and i == pressed:
            self._choose(i)
        self._safe_update()

    def keyPressEvent(self, ev):                              # noqa: N802
        k = ev.key()
        if k in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Up):
            self._choose(max(0, self._index - 1))
        elif k in (QtCore.Qt.Key_Right, QtCore.Qt.Key_Down):
            self._choose(min(len(self._items) - 1, self._index + 1))
        else:
            super().keyPressEvent(ev)

    def _choose(self, i):
        if i == self._index:
            return
        self.setCurrentIndex(i)
        self.activated.emit(i)


def _find_layout(layout, widget):
    """The (sub)layout that directly holds ``widget``, or None."""
    if layout is None:
        return None
    if layout.indexOf(widget) >= 0:
        return layout
    for i in range(layout.count()):
        child = layout.itemAt(i).layout()
        found = _find_layout(child, widget)
        if found is not None:
            return found
    return None


def segment_combo(combo, labels=None, tips=None, **kw):
    """Show ``combo`` as a segmented control, keeping the combo as the model.

    All code that reads or writes the combo keeps working unchanged: the
    combo stays alive (hidden) and its signals fire exactly as before.
    """
    parent = combo.parentWidget()
    lay = _find_layout(parent.layout() if parent else None, combo)
    if lay is None:
        return None
    seg = SegmentedControl(parent=parent, **kw)
    labels = labels or {}

    def rebuild():
        texts = [combo.itemText(i) for i in range(combo.count())]
        seg.setItems([labels.get(t, t) for t in texts],
                     tips=[(tips or {}).get(t, t) for t in texts])
        seg.setCurrentIndex(max(0, combo.currentIndex()), animate=False)

    rebuild()
    seg.setToolTip(combo.toolTip())
    seg.setEnabled(combo.isEnabled())
    combo.currentIndexChanged.connect(
        lambda i: seg.setCurrentIndex(max(0, i)))
    seg.activated.connect(combo.setCurrentIndex)
    m = combo.model()
    for sig in (m.rowsInserted, m.rowsRemoved, m.modelReset, m.dataChanged):
        sig.connect(lambda *_a: rebuild())

    class _Mirror(QtCore.QObject):
        def eventFilter(self, obj, ev):                    # noqa: N802
            if ev.type() == QtCore.QEvent.EnabledChange:
                seg.setEnabled(obj.isEnabled())
            elif ev.type() == QtCore.QEvent.ToolTipChange:
                seg.setToolTip(obj.toolTip())
            return False

    mirror = _Mirror(seg)
    combo.installEventFilter(mirror)
    lay.replaceWidget(combo, seg)
    combo.hide()
    combo._segmented = seg
    return seg


def segment_tabs(tabs, **kw):
    """A segmented control that drives ``tabs``; the tab bar is hidden."""
    labels = [tabs.tabText(i).replace("&&", "&") for i in range(tabs.count())]
    seg = SegmentedControl(labels, **kw)
    seg.setCurrentIndex(tabs.currentIndex(), animate=False)
    seg.activated.connect(tabs.setCurrentIndex)
    tabs.currentChanged.connect(lambda i: seg.setCurrentIndex(i))
    tabs.tabBar().hide()
    return seg


# --------------------------------------------------------------------------- #
# Page transition: a short cross-fade when a tab is changed
# --------------------------------------------------------------------------- #
def fade_in(widget, response=0.30):
    try:
        eff = QtWidgets.QGraphicsOpacityEffect(widget)
        eff.setOpacity(0.0)
        widget.setGraphicsEffect(eff)
    except Exception:
        return

    def change(v, eff=eff):
        try:
            eff.setOpacity(max(0.0, min(1.0, v)))
        except RuntimeError:
            pass

    def settle(_v, w=widget):
        try:
            w.setGraphicsEffect(None)
        except RuntimeError:
            pass
    sp = Spring(0.0, response=response, damping=1.0,
                on_change=change, on_settle=settle)
    widget._apple_fade = sp
    sp.set_target(1.0)


# --------------------------------------------------------------------------- #
# Diffuse ambient shadows behind cards
# --------------------------------------------------------------------------- #
def _box_blur(a, r):
    """Three box passes ≈ gaussian; separable, via cumulative sums."""
    if r < 1:
        return a
    for _ in range(3):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis)
            if axis == 0:
                a = (c[2 * r + 1:, :] - c[:-2 * r - 1, :]) / (2 * r + 1)
            else:
                a = (c[:, 2 * r + 1:] - c[:, :-2 * r - 1]) / (2 * r + 1)
    return a


_shadow_cache = {}


def shadow_image(w, h, radius, blur, alpha, dpr=2.0):
    """A soft shadow of a rounded rectangle, ``blur`` px wide each side."""
    key = (int(w), int(h), int(radius), int(blur), round(alpha, 3), dpr)
    img = _shadow_cache.get(key)
    if img is not None:
        return img
    s = dpr
    m = int(blur * 2)
    W, H = int((w + 2 * m) * s), int((h + 2 * m) * s)
    mask = QtGui.QImage(W, H, QtGui.QImage.Format_Grayscale8)
    mask.fill(0)
    p = QtGui.QPainter(mask)
    p.setRenderHint(QtGui.QPainter.Antialiasing, True)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(255, 255, 255))
    p.drawRoundedRect(QtCore.QRectF(m * s, m * s, w * s, h * s),
                      radius * s, radius * s)
    p.end()
    ptr = mask.constBits()
    arr = np.frombuffer(ptr, np.uint8, mask.bytesPerLine() * H)
    arr = arr.reshape(H, mask.bytesPerLine())[:, :W].astype(np.float32) / 255
    arr = _box_blur(arr, max(1, int(blur * s / 2)))
    a8 = np.clip(arr * alpha * 255, 0, 255).astype(np.uint8)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., 3] = a8                     # premultiplied black: rgb stay 0
    out = QtGui.QImage(rgba.data, W, H, W * 4,
                       QtGui.QImage.Format_ARGB32_Premultiplied).copy()
    out.setDevicePixelRatio(s)
    if len(_shadow_cache) > 64:
        _shadow_cache.clear()
    _shadow_cache[key] = (out, m)
    return out, m


def draw_shadow(p, rect, radius, blur, alpha, dpr):
    """Paint a soft shadow of ``rect`` by nine-slicing one small blurred
    tile: the blur is computed once per (radius, blur, alpha), never per card
    size, so resizing the window stays cheap."""
    m = int(blur * 2)
    core = int(2 * radius + 2 * m + 2)          # tile just big enough
    img, m = shadow_image(core, core, radius, blur, alpha, dpr)
    pm = _shadow_pixmaps.get(img.cacheKey())
    if pm is None:
        pm = QtGui.QPixmap.fromImage(img)
        _shadow_pixmaps[img.cacheKey()] = pm
    c = radius + 2 * m                          # corner slice, logical px
    full = core + 2 * m                         # tile size, logical px
    s = pm.devicePixelRatio()
    x0, y0 = rect.x() - m, rect.y() - m
    x1, y1 = rect.right() + m, rect.bottom() + m
    xs = (x0, x0 + c, x1 - c, x1)
    ys = (y0, y0 + c, y1 - c, y1)
    sx = (0, c, full - c, full)
    if xs[2] < xs[1] or ys[2] < ys[1]:
        return                                  # card smaller than corners
    for i in range(3):
        for j in range(3):
            dst = QtCore.QRectF(xs[i], ys[j], xs[i + 1] - xs[i],
                                ys[j + 1] - ys[j])
            src = QtCore.QRectF(sx[i] * s, sx[j] * s,
                                (sx[i + 1] - sx[i]) * s,
                                (sx[j + 1] - sx[j]) * s)
            p.drawPixmap(dst, pm, src)


_shadow_pixmaps = {}


class CardSurface(QtCore.QObject):
    """Paints a container's background plus soft shadows under its cards.

    Installed on a plain QWidget, it takes over that widget's paint event
    (which for a plain QWidget only draws the background) and draws, in
    order: the window colour, then for each registered card a wide ambient
    shadow and a tight contact shadow, offset downwards like light from
    above.  The cards themselves then paint on top as usual.
    """

    def __init__(self, host, fill=True):
        super().__init__(host)
        self.host = host
        self.fill = fill
        self.cards = []                       # (widget, top_inset, radius)
        host.installEventFilter(self)

    def add(self, widget, radius=18, top_inset=0):
        self.cards.append((widget, top_inset, radius))
        widget.installEventFilter(self)

    def eventFilter(self, obj, ev):                        # noqa: N802
        try:
            return self._filter(obj, ev)
        except RuntimeError:            # host or card already deleted
            return False

    def _filter(self, obj, ev):
        t = ev.type()
        if obj is not self.host:
            if t in (QtCore.QEvent.Move, QtCore.QEvent.Resize,
                     QtCore.QEvent.Show, QtCore.QEvent.Hide):
                self.host.update()
            return False
        if t != QtCore.QEvent.Paint:
            return False
        pal = palette()
        dark = pal["mode"] == "dark"
        p = QtGui.QPainter(self.host)
        if self.fill:
            p.fillRect(self.host.rect(), qcolor(pal["bg"]))
        dpr = self.host.devicePixelRatioF() or 1.0
        for w, inset, rad in self.cards:
            try:
                if not w.isVisible() or w.parentWidget() is None:
                    continue
                g = w.geometry()
                if w.parentWidget() is not self.host:
                    g.moveTopLeft(w.parentWidget().mapTo(self.host, g.topLeft()))
            except RuntimeError:
                continue
            g.setTop(g.top() + inset)
            layers = ((24, 0.10 if not dark else 0.55, 10),
                      (3, 0.05 if not dark else 0.40, 1))
            for blur, alpha, dy in layers:
                draw_shadow(p, QtCore.QRectF(g).translated(0, dy), rad,
                            blur, alpha, dpr)
        p.end()
        return True


# --------------------------------------------------------------------------- #
# Sheets: modal dialogs blur the window behind them and spring into place
# --------------------------------------------------------------------------- #
def blurred(pixmap: QtGui.QPixmap, radius_px=18) -> QtGui.QPixmap:
    """A gaussian-like blur of a window grab (downscale → box blur → up)."""
    if pixmap.isNull():
        return pixmap
    factor = 4
    small = pixmap.toImage().convertToFormat(
        QtGui.QImage.Format_RGBA8888).scaled(
        max(1, pixmap.width() // factor), max(1, pixmap.height() // factor),
        QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
    w, h = small.width(), small.height()
    arr = np.frombuffer(small.constBits(), np.uint8,
                        small.bytesPerLine() * h).reshape(
        h, small.bytesPerLine())[:, :w * 4].reshape(h, w, 4).astype(np.float32)
    r = max(1, radius_px // factor)
    for ch in range(3):
        arr[..., ch] = _box_blur(arr[..., ch], r)
    arr = np.ascontiguousarray(np.clip(arr, 0, 255).astype(np.uint8))
    img = QtGui.QImage(arr.data, w, h, w * 4,
                       QtGui.QImage.Format_RGBA8888).copy()
    out = QtGui.QPixmap.fromImage(img.scaled(
        pixmap.width(), pixmap.height(), QtCore.Qt.IgnoreAspectRatio,
        QtCore.Qt.SmoothTransformation))
    out.setDevicePixelRatio(pixmap.devicePixelRatio())
    return out


class _Backdrop(QtWidgets.QWidget):
    """Frosted copy of the window, laid over it while a sheet is open."""

    def __init__(self, window):
        super().__init__(window)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents, True)
        self.setGeometry(window.rect())
        self._pm = blurred(window.grab())
        self._t = 0.0
        self._spring = Spring(0.0, response=0.32, damping=1.0,
                              on_change=self._set)

    def _set(self, v):
        self._t = max(0.0, min(1.0, v))
        try:
            self.update()
        except RuntimeError:
            pass

    def paintEvent(self, _ev):                             # noqa: N802
        pal = palette()
        p = QtGui.QPainter(self)
        p.setOpacity(self._t)
        p.drawPixmap(0, 0, self._pm)
        tint = QtGui.QColor(0, 0, 0, 90) if pal["mode"] == "dark" \
            else QtGui.QColor(245, 245, 247, 110)
        p.fillRect(self.rect(), tint)
        p.end()


class SheetPresenter(QtCore.QObject):
    """App-wide: modal dialogs present as sheets over a frosted window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._open = {}

    def eventFilter(self, obj, ev):                        # noqa: N802
        t = ev.type()
        if t not in (QtCore.QEvent.Show, QtCore.QEvent.Hide):
            return False
        if not isinstance(obj, QtWidgets.QDialog) or \
                isinstance(obj, QtWidgets.QFileDialog) or \
                not obj.isWindow():
            return False
        try:
            if t == QtCore.QEvent.Show and id(obj) not in self._open \
                    and obj.isModal():
                self._present(obj)
            elif t == QtCore.QEvent.Hide and id(obj) in self._open:
                self._dismiss(obj)
        except RuntimeError:
            pass
        return False

    def _present(self, dlg):
        host = dlg.parentWidget().window() if dlg.parentWidget() else None
        back = None
        if isinstance(host, QtWidgets.QMainWindow) and host.isVisible():
            back = _Backdrop(host)
            back.show()
            back.raise_()
            back._spring.set_target(1.0)
        self._open[id(dlg)] = back
        dlg.setWindowOpacity(0.0)

        def start(dlg=dlg):
            try:
                home = dlg.pos()
            except RuntimeError:
                return

            def change(v, dlg=dlg, home=home):
                try:
                    dlg.setWindowOpacity(max(0.0, min(1.0, v * 1.4)))
                    dlg.move(home.x(), home.y() + int(round((1 - v) * 18)))
                except RuntimeError:
                    pass
            sp = Spring(0.0, response=0.42, damping=0.72, on_change=change)
            dlg._apple_sheet = sp
            sp.set_target(1.0)
        QtCore.QTimer.singleShot(0, start)

    def _dismiss(self, dlg):
        back = self._open.pop(id(dlg), None)
        if back is None:
            return

        def settle(_v, back=back):
            try:
                back.deleteLater()
            except RuntimeError:
                pass
        back._spring.on_settle = settle
        back._spring.configure(0.24, 1.0)
        back._spring.set_target(0.0)


# --------------------------------------------------------------------------- #
# Rounded, translucent popups (combo lists, menus)
# --------------------------------------------------------------------------- #
class PopupRounder(QtCore.QObject):
    def eventFilter(self, obj, ev):                        # noqa: N802
        if ev.type() == QtCore.QEvent.Polish:
            try:
                if obj.inherits("QComboBoxPrivateContainer") or \
                        isinstance(obj, QtWidgets.QMenu):
                    if not obj.property("_apple_round"):
                        obj.setProperty("_apple_round", True)
                        obj.setWindowFlag(QtCore.Qt.FramelessWindowHint, True)
                        obj.setWindowFlag(QtCore.Qt.NoDropShadowWindowHint,
                                          False)
                        obj.setAttribute(QtCore.Qt.WA_TranslucentBackground,
                                         True)
            except RuntimeError:
                pass
        return False


# --------------------------------------------------------------------------- #
# Installation
# --------------------------------------------------------------------------- #
def title_font(base: QtGui.QFont, px: int, weight=QtGui.QFont.Bold):
    f = QtGui.QFont(base)
    f.setPixelSize(px)
    f.setWeight(weight)
    # tracking-tight: display text is set slightly closer, as SF Pro Display
    f.setLetterSpacing(QtGui.QFont.PercentageSpacing, 97.5)
    return f


def install(app):
    """Style, palette and the app-wide interaction filters."""
    app.setStyle(AppleStyle("Fusion"))
    app.setPalette(qt_palette())
    f = app.font()
    if sys.platform == "darwin":
        f.setFamily(".AppleSystemUIFont")
    f.setPointSizeF(13 if sys.platform == "darwin" else 10)
    app.setFont(f)
    app._apple_press = PressFeedback(app)
    app._apple_sheet = SheetPresenter(app)
    app._apple_popup = PopupRounder(app)
    for flt in (app._apple_press, app._apple_sheet, app._apple_popup):
        app.installEventFilter(flt)


# --------------------------------------------------------------------------- #
# Liquid-glass capsules (V5): painted by hand, so the rounded shape does not
# depend on the platform style honouring a stylesheet border-radius.
# --------------------------------------------------------------------------- #
def _glass_colors():
    dark = mode() == "dark"
    if dark:
        return {"top": QtGui.QColor(255, 255, 255, 46),
                "bottom": QtGui.QColor(255, 255, 255, 18),
                "edge": QtGui.QColor(255, 255, 255, 60),
                "hi": QtGui.QColor(255, 255, 255, 110),
                "text": QtGui.QColor("#FFFFFF"),
                "shadow": 0.45}
    return {"top": QtGui.QColor(255, 255, 255, 235),
            "bottom": QtGui.QColor(255, 255, 255, 170),
            "edge": QtGui.QColor(0, 0, 0, 28),
            "hi": QtGui.QColor(255, 255, 255, 255),
            "text": QtGui.QColor("#1D1D1F"),
            "shadow": 0.16}


def paint_glass(p, rect, radius, tint=None, pressed=False, hover=False,
                shadow=True, dpr=2.0):
    """A translucent capsule: soft shadow, a vertical frosted gradient, a
    thin edge and a bright highlight along the top -- Apple's glass look.
    ``tint`` (QColor) fills it with a colour instead (e.g. the accent)."""
    c = _glass_colors()
    r = QtCore.QRectF(rect)
    if shadow:
        try:
            draw_shadow(p, r, radius, 6, c["shadow"], dpr)
        except Exception:
            pass
    path = QtGui.QPainterPath()
    path.addRoundedRect(r, radius, radius)
    g = QtGui.QLinearGradient(r.topLeft(), r.bottomLeft())
    if tint is not None:
        top = QtGui.QColor(tint).lighter(118 if not pressed else 100)
        bot = QtGui.QColor(tint).darker(100 if not pressed else 112)
        if hover and not pressed:
            top, bot = top.lighter(108), bot.lighter(108)
        g.setColorAt(0.0, top)
        g.setColorAt(1.0, bot)
    else:
        top, bot = QtGui.QColor(c["top"]), QtGui.QColor(c["bottom"])
        k = 1.6 if hover and not pressed else (0.7 if pressed else 1.0)
        top.setAlpha(min(255, int(top.alpha() * k)))
        bot.setAlpha(min(255, int(bot.alpha() * k)))
        g.setColorAt(0.0, top)
        g.setColorAt(1.0, bot)
    p.fillPath(path, QtGui.QBrush(g))
    # edge
    p.setPen(QtGui.QPen(c["edge"] if tint is None
                        else QtGui.QColor(255, 255, 255, 70), 1.0))
    p.setBrush(QtCore.Qt.NoBrush)
    p.drawPath(path)
    # specular highlight on the upper rim
    hg = QtGui.QLinearGradient(r.topLeft(), QtCore.QPointF(r.left(), r.center().y()))
    hi = QtGui.QColor(c["hi"])
    hg.setColorAt(0.0, hi)
    hi0 = QtGui.QColor(hi)
    hi0.setAlpha(0)
    hg.setColorAt(1.0, hi0)
    inner = QtGui.QPainterPath()
    inner.addRoundedRect(r.adjusted(1, 1, -1, -1), radius - 1, radius - 1)
    p.setPen(QtGui.QPen(QtGui.QBrush(hg), 1.0))
    p.drawPath(inner)


class GlassPill(QtWidgets.QWidget):
    """A frosted capsule container; children are laid out inside it."""

    SHADOW = 6

    def __init__(self, parent=None, flat=False):
        super().__init__(parent)
        self._flat = flat
        if flat:
            self.SHADOW = 0
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        m = self.SHADOW
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(m + 12, m + 3, m + 4, m + 3)
        lay.setSpacing(6)

    def paintEvent(self, ev):                                  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        m = self.SHADOW
        r = QtCore.QRectF(self.rect()).adjusted(m, m, -m, -m)
        if self._flat:
            paint_flat(p, r, r.height() / 2.0, palette()["fill"])
        else:
            paint_glass(p, r, r.height() / 2.0, dpr=self.devicePixelRatioF())
        p.end()


class GlassButton(QtWidgets.QPushButton):
    """A capsule button: frosted glass, or filled with ``tint``."""

    def __init__(self, text, tint=None, parent=None, height=24, flat=False,
                 font_px=12):
        super().__init__(text, parent)
        self._tint = QtGui.QColor(tint) if tint else None
        self._flat = flat
        self._hover = False
        f = self.font()
        f.setPixelSize(font_px)
        f.setWeight(QtGui.QFont.DemiBold)
        self.setFont(f)
        w = QtGui.QFontMetrics(f).horizontalAdvance(text) + 2 * max(13, height // 2 + 2)
        self.setFixedSize(w, height)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setFlat(True)
        self.setStyleSheet("QPushButton{background:transparent;border:none;"
                           "padding:0;min-height:0;}")

    def enterEvent(self, ev):                                  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(ev)

    def leaveEvent(self, ev):                                  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(ev)

    def paintEvent(self, ev):                                  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._flat:
            pal = palette()
            if self._tint is not None:
                c = QtGui.QColor(self._tint)
                if self.isDown():
                    c = c.darker(115)
                elif self._hover:
                    c = c.lighter(110)
            else:
                c = QtGui.QColor(pal["fill_pressed"] if self.isDown() else
                                 pal["fill_hover"] if self._hover else
                                 pal["separator_strong"])
            paint_flat(p, r, r.height() / 2.0, c)
            text = QtGui.QColor("#FFFFFF") if self._tint is not None \
                else QtGui.QColor(pal["text"])
        else:
            paint_glass(p, r, r.height() / 2.0, tint=self._tint,
                        pressed=self.isDown(), hover=self._hover, shadow=False,
                        dpr=self.devicePixelRatioF())
            text = QtGui.QColor("#FFFFFF") if self._tint is not None \
                else _glass_colors()["text"]
        p.setPen(text)
        p.setFont(self.font())
        p.drawText(self.rect(), QtCore.Qt.AlignCenter, self.text())
        p.end()


def paint_flat(p, rect, radius, color):
    """A plain rounded shape in one solid colour."""
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(rect), radius, radius)
    p.fillPath(path, QtGui.QColor(color))


class GlassPanel(QtWidgets.QWidget):
    """A rounded panel that holds other widgets (no shadow); frosted glass,
    or with ``flat`` a plain fill (the system tertiary fill)."""

    def __init__(self, radius=14, parent=None, margins=(6, 6, 6, 6), flat=False):
        super().__init__(parent)
        self._radius = radius
        self._flat = flat
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(*margins)
        lay.setSpacing(0)

    def paintEvent(self, ev):                                  # noqa: N802
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._flat:
            paint_flat(p, r, self._radius, palette()["fill"])
        else:
            paint_glass(p, r, self._radius, shadow=False,
                        dpr=self.devicePixelRatioF())
        p.end()


class GlassListDelegate(QtWidgets.QStyledItemDelegate):
    """Rows of a list as glass capsules: the selected row filled with the
    accent, the hovered one lightly frosted.  Each item may carry
    ``(title, detail, dot colour)`` in ``Qt.UserRole``."""

    ROW_H = 30

    def __init__(self, parent=None, flat=False):
        super().__init__(parent)
        self._flat = flat

    def sizeHint(self, option, index):                         # noqa: N802
        return QtCore.QSize(option.rect.width(), self.ROW_H)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(option.rect).adjusted(2, 2, -2, -2)
        sel = bool(option.state & QtWidgets.QStyle.State_Selected)
        hov = bool(option.state & QtWidgets.QStyle.State_MouseOver)
        if self._flat:
            if sel:
                paint_flat(p, r, r.height() / 2, palette()["accent"])
            elif hov:
                paint_flat(p, r, r.height() / 2, palette()["fill_hover"])
        elif sel:
            paint_glass(p, r, r.height() / 2, tint=QtGui.QColor(palette()["accent"]),
                        shadow=False)
        elif hov:
            paint_glass(p, r, r.height() / 2, hover=True, shadow=False)
        data = index.data(QtCore.Qt.UserRole)
        if isinstance(data, (tuple, list)) and len(data) == 3:
            title, detail, color = data
        else:
            title, detail, color = index.data(QtCore.Qt.DisplayRole) or "", "", None
        x = r.left() + 12
        if color:
            if sel:
                p.setPen(QtGui.QPen(QtGui.QColor("#FFFFFF"), 1.2))
            else:
                p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(color))
            p.drawEllipse(QtCore.QPointF(x + 5, r.center().y()), 5, 5)
            x += 18
        text_col = QtGui.QColor("#FFFFFF") if sel else QtGui.QColor(palette()["text"])
        f = QtGui.QFont(option.font)
        f.setPixelSize(13)
        f.setWeight(QtGui.QFont.DemiBold)
        p.setFont(f)
        p.setPen(text_col)
        tr = QtCore.QRectF(x, r.top(), r.width() - (x - r.left()) - 12, r.height())
        p.drawText(tr, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignLeft, str(title))
        if detail:
            f2 = QtGui.QFont(f)
            f2.setWeight(QtGui.QFont.Normal)
            p.setFont(f2)
            c2 = QtGui.QColor(text_col)
            c2.setAlpha(200 if sel else 150)
            p.setPen(c2)
            p.drawText(tr, QtCore.Qt.AlignVCenter | QtCore.Qt.AlignRight, str(detail))
        p.restore()


def glass_list(widget: QtWidgets.QListWidget, radius=14, flat=False):
    """Restyle a QListWidget as capsule rows inside a rounded panel (glass,
    or plain with ``flat``); returns the panel to put in the layout instead
    of the list."""
    widget.setItemDelegate(GlassListDelegate(widget, flat=flat))
    widget.setFrameShape(QtWidgets.QFrame.NoFrame)
    widget.setMouseTracking(True)
    widget.viewport().setAttribute(QtCore.Qt.WA_Hover, True)
    widget.setSpacing(1)
    widget.setStyleSheet(
        "QListWidget{background:transparent;border:none;outline:0;}"
        "QListWidget::item{background:transparent;border:none;}"
        "QListWidget::item:selected{background:transparent;}"
        "QListWidget::item:hover{background:transparent;}")
    widget.viewport().setAutoFillBackground(False)
    panel = GlassPanel(radius, flat=flat)
    panel.layout().addWidget(widget)
    return panel
