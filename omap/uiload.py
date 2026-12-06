"""
uiload.py -- load the Qt Designer layouts.

The panels the user is likely to want to rearrange live in ``omap/ui/*.ui``
and are loaded at run time, so editing them in Qt Designer and relaunching is
enough -- there is no compile step.

The application finds each control by ``objectName``.  If one is renamed or
deleted in Designer the failure would otherwise appear much later as an
obscure ``AttributeError``, so :func:`bind` checks up front and reports
exactly which names are missing and which file to fix.
"""

from __future__ import annotations

import os

UI_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui")


class UiError(RuntimeError):
    """A .ui file is missing, unreadable, or missing required controls."""


def ui_path(name: str) -> str:
    return os.path.join(UI_DIR, name)


def load(name: str):
    """Load a .ui file and return the root widget."""
    from PySide6.QtUiTools import QUiLoader
    from PySide6.QtCore import QFile, QIODevice

    path = ui_path(name)
    if not os.path.exists(path):
        raise UiError(
            f"Layout file not found:\n{path}\n\n"
            f"Restore it from {name}.default in the same folder.")

    f = QFile(path)
    if not f.open(QIODevice.ReadOnly):
        raise UiError(f"Cannot open layout file:\n{path}")
    try:
        widget = QUiLoader().load(f)
    finally:
        f.close()
    if widget is None:
        raise UiError(
            f"{name} could not be parsed by Qt.\n\n"
            f"It is probably malformed XML — restore it from "
            f"{name}.default in the same folder.")
    return widget


def bind(owner, widget, names, source: str):
    """Attach each named child of ``widget`` to ``owner`` as an attribute.

    Raises :class:`UiError` naming every control that is missing, rather than
    failing one at a time.
    """
    missing = []
    for n in names:
        child = widget.findChild(object, n)
        if child is None:
            missing.append(n)
        else:
            setattr(owner, n, child)
    if missing:
        raise UiError(
            f"{source} is missing these controls:\n\n  "
            + "\n  ".join(missing)
            + "\n\nThey were probably renamed or deleted in Qt Designer. "
              "Restore the original names, or copy "
              f"{source}.default over {source}.")
    return widget


# Controls the program looks up in each layout.  Keep in step with the .ui
# files; the construction test checks both directions.
CONTROL_PANEL_WIDGETS = [
    "btn_open", "lbl_file", "btn_channels",
    "sp_sigma", "sp_base", "sp_lp", "sp_snr",
    "sp_st_kernel", "sp_st_passes", "chk_raw_mode", "lbl_st_eq",
    "btn_reprocess",
    "cmb_ref", "sp_cycle", "sp_prom", "btn_beats", "lbl_beats", "sp_beat",
    "cmb_map", "cmb_show_chan", "sp_px",
    "btn_roi_csv", "btn_roi_csv_save_as", "btn_perf",
]

CHANNELS_PANEL_WIDGETS = [
    "cmb_vm", "chk_mirror", "cmb_pol_vm", "cmb_pol_ca", "lbl_align",
]
