"""
automation.py -- the automated analysis mode (V5).

One mouse = one experiment-log workbook (``Mice`` sheet + ``dOMAP`` sheet)
plus the folder of MiCAM recordings it describes.  This module does
everything that does not need a window:

1. :func:`read_experiment_log` reads the log: the mouse information, every
   recording (file number, protocol, pacing cycle length, note) and the
   experimental phases (baseline, after a drug ...) that the log separates
   with un-numbered rows such as "apamin 10 uL ... direct injection".
2. :func:`pick_paced_beats` chooses, in one ROI's voltage trace, the beat to
   measure: a beat whose interval to the previous *and* the next beat equals
   the file's PCL (so it is a captured, paced beat), outside the unpaced
   tail at the end of the recording, and -- among those -- the one whose
   shape is most typical of the paced train.
3. :func:`analyse_file` measures that beat in every ROI with the manual
   analysis' own ROI code (``analysis.roi_statistics`` with the OMAP2014
   rules), one value per ROI pixel.
4. :func:`write_summary` writes / appends the summary workbook: an ``ALL``
   sheet with one row of ROI means per mouse, one sheet of per-pixel values
   per mouse (named after its log file), and a ``QC`` sheet that records,
   for every file and ROI, which beat was used and why.

The column names follow the existing summary workbooks:
``<ROI><title><parameter><phase suffix>``, e.g. ``R150AT``, ``L130APD``,
``R100Caia`` (``a`` = after apamin).
"""

from __future__ import annotations

import datetime as _dt
import os
import re
from dataclasses import dataclass, field

import numpy as np

from . import analysis, pipeline
from . import omap2014 as o2014

# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Param:
    key: str            # column suffix in the summary workbook
    role: str           # "Vm" or "Ca"
    raw: str            # key in analysis.RoiResult.raw
    label: str          # shown in the interface
    default: bool = False
    digits: int = 2


PARAMS = [
    # the OMAP2014 set -- what the existing summary workbooks hold
    Param("AT", "Vm", "activation_ms",
          "AT – activation time (Vm, dF/dt max, ms from the earliest ROI pixel)",
          True),
    Param("APD", "Vm", "APD80", "APD – APD80 (OMAP2014 rules)", True, 0),
    Param("Cai", "Ca", "CaTD80", "Cai – CaTD80 (OMAP2014 rules)", True, 0),
    # extras
    Param("APD50", "Vm", "APD50", "APD50 (OMAP2014 rules)", digits=0),
    Param("APD90", "Vm", "APD90", "APD90 (OMAP2014 rules)", digits=0),
    Param("CaTD50", "Ca", "CaTD50", "CaTD50 (OMAP2014 rules)", digits=0),
    Param("CaTD90", "Ca", "CaTD90", "CaTD90 (OMAP2014 rules)", digits=0),
    Param("CaAT", "Ca", "activation_ms",
          "CaAT – Ca activation time (ms from the earliest ROI pixel)"),
    Param("CaTTP", "Ca", "time_to_peak_ms", "CaTTP – Ca time to peak (ms)"),
    Param("Catau", "Ca", "tau_ms", "Catau – Ca decay tau (ms)"),
    Param("CaAmp", "Ca", "amplitude", "CaAmp – Ca amplitude (ΔF/F)", digits=4),
    Param("TTP", "Vm", "time_to_peak_ms", "TTP – Vm time to peak (ms)"),
    Param("VmAmp", "Vm", "amplitude", "VmAmp – Vm amplitude (ΔF/F)", digits=4),
    Param("dVdt", "Vm", "dvdt_max_pct_per_ms",
          "dVdt – dV/dt max (% amplitude / ms, relative)"),
]
PARAM_BY_KEY = {p.key: p for p in PARAMS}
DEFAULT_PARAMS = [p.key for p in PARAMS if p.default]
LEVELS = (50, 80, 90)


@dataclass
class AutoSettings:
    tol_frac: float = 0.10      # |interval - PCL| <= max(tol_frac*PCL, 1.5 frames)
    tail_ms: float = 1000.0     # unpaced tail at the end of each recording
    n_beats: int = 1            # beats averaged per file (OMAP2014: one)
    vm_letter: str | None = None    # None = automatic Vm/Ca assignment
    # choose the beats of a mouse together so that APD80 and CaTD80 do not
    # lengthen as the PCL shortens (restitution)
    restitution: bool = True
    # a later (shorter-PCL) value may exceed the earlier one by at most this
    # much and still count as "not lengthened" -- one frame by default, the
    # resolution of the OMAP2014 durations
    restitution_tol_ms: float = 1.0
    # measurement window: "tight" (fitted to the transient, see
    # tight_window) or "foot" (foot to next foot, as V4 / OMAP2014 manual)
    window_mode: str = "tight"


# --------------------------------------------------------------------------- #
# Experiment log
# --------------------------------------------------------------------------- #
@dataclass
class LogEntry:
    row: int                    # worksheet row (1-based)
    file_no: str                # "001"
    time: str = ""
    action: str = ""            # protocol, e.g. "a S1S1", "a burst", "SR"
    pcl: float | None = None    # pacing cycle length (ms)
    srp: str = ""               # SR / P column
    note: str = ""
    phase: int = 0
    flags: list = field(default_factory=list)   # e.g. ["no AV 1:1"]
    title: str = ""             # column title (default: the PCL)
    selected: bool = False


@dataclass
class Phase:
    index: int
    label: str                  # "Baseline", "apamin 10uL + Tyrode ..."
    suffix: str                 # column suffix: "" for baseline, "a" ...
    header: str                 # separator header in ALL: "After apamin"


@dataclass
class ExperimentLog:
    path: str
    mouse_id: str               # the log file's name, e.g. "20200808-3"
    sheet: str
    mouse_info: dict = field(default_factory=dict)
    entries: list = field(default_factory=list)
    phases: list = field(default_factory=list)

    @property
    def group(self) -> str:
        for k in ("Mice", "Mouse", "mice", "Group"):
            v = self.mouse_info.get(k)
            if v not in (None, ""):
                return str(v).strip()
        return ""

    def entry(self, file_no: str):
        for e in self.entries:
            if e.file_no == file_no:
                return e
        return None


FILE_NO_RE = re.compile(r"^\s*(\d{1,4})\s*$")


def _cell_text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    if isinstance(v, (_dt.time, _dt.datetime)):
        return v.strftime("%H:%M")
    return str(v).strip()


def _time_text(v) -> str:
    """Log times are typed as '1241', as Excel times or as day fractions."""
    if v is None or v == "":
        return ""
    if isinstance(v, (_dt.time, _dt.datetime)):
        return v.strftime("%H:%M")
    if isinstance(v, float) and 0 < v < 1:
        m = int(round(v * 24 * 60))
        return f"{m // 60:02d}:{m % 60:02d}"
    return _cell_text(v)


def _file_no(v) -> str | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        if float(v).is_integer() and v >= 0:
            return f"{int(v):03d}"
        return None
    m = FILE_NO_RE.match(str(v))
    return f"{int(m.group(1)):03d}" if m else None


def _pcl(v) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v) if v > 0 else None
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:ms)?\s*", str(v))
    return float(m.group(1)) if m else None


def fmt_num(v) -> str:
    if v is None:
        return ""
    v = float(v)
    return str(int(v)) if v.is_integer() else f"{v:g}"


def _find_header(ws, max_rows=15):
    """Row and column map of the dOMAP header (the row holding 'OMAP#')."""
    for r, row in enumerate(ws.iter_rows(min_row=1, max_row=max_rows,
                                         values_only=True), start=1):
        names = [_cell_text(v).lower().replace(" ", "") for v in row]
        if any(n.startswith("omap#") or n in ("omap", "file", "file#",
                                              "omapno", "no.")
               for n in names):
            cols = {}
            for c, n in enumerate(names):
                if n.startswith("omap") or n in ("file", "file#", "no."):
                    cols.setdefault("file", c)
                elif n.startswith("time"):
                    cols.setdefault("time", c)
                elif n.startswith("action") or n in ("mode", "protocol"):
                    cols.setdefault("action", c)
                elif n in ("cl", "pcl") or n.startswith("cl(") \
                        or n.startswith("pcl"):
                    cols.setdefault("pcl", c)
                elif n.startswith("sr/p") or n == "sr":
                    cols.setdefault("srp", c)
                elif n.startswith("note"):
                    cols.setdefault("note", c)
            return r, cols
    return None, {}


def log_sheet_candidates(path: str) -> list:
    """Sheets that look like an OMAP recording log, best first ('dOMAP'
    before the others, as that is the sheet the lab fills for dual
    mapping)."""
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        out = []
        for ws in wb.worksheets:
            r, cols = _find_header(ws)
            if r is not None and "file" in cols:
                out.append(ws.title)
    finally:
        wb.close()
    out.sort(key=lambda s: (s.lower() != "domap", s.lower() != "omap"))
    return out


def _read_mouse_info(wb) -> dict:
    """The first data row of the 'Mice' sheet, keyed by its header."""
    ws = None
    for name in wb.sheetnames:
        if name.strip().lower() in ("mice", "mouse"):
            ws = wb[name]
            break
    if ws is None:
        return {}
    rows = list(ws.iter_rows(min_row=1, max_row=6, values_only=True))
    if not rows:
        return {}
    header = [_cell_text(v) for v in rows[0]]
    for row in rows[1:]:
        vals = [_cell_text(v) for v in row]
        if any(vals):
            return {h: v for h, v in zip(header, vals) if h}
    return {h: "" for h in header if h}


def _phase_suffix(label: str, used: set) -> tuple[str, str]:
    """('a', 'After apamin') from 'apamin 10uL + Tyrode 100 ...'."""
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]*", label)
    stop = {"add", "added", "start", "inject", "injection", "direct", "the",
            "wash", "after", "post", "p", "drug"}
    word = next((w for w in words if w.lower() not in stop), "")
    base = word[:1].lower() if word else "p"
    suffix, k = base, 2
    while suffix in used:
        suffix = f"{base}{k}"
        k += 1
    return suffix, (f"After {word}" if word else f"Phase {len(used) + 1}")


def read_experiment_log(path: str, sheet: str | None = None) -> ExperimentLog:
    """Read a mouse's experiment-log workbook.

    The recording sheet (``dOMAP`` by default) has a header row with
    ``OMAP#``; each row with a file number is one recording: protocol
    (Action), pacing cycle length (CL) and note.  Rows without a file number
    that come *after* the first recording separate experimental phases
    (consecutive ones form one separator): everything after
    "apamin ... injection" is the apamin phase.

    ``no 1:1`` notes: within a phase the first one marks a file without AV
    1:1 conduction (the atrium still follows the pacing), the second and
    later ones a file where the atrium could not follow -- those are left
    unselected by default.
    """
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if sheet is None:
            cands = log_sheet_candidates(path)
            if not cands:
                raise ValueError(
                    "No recording sheet found: the log needs a sheet with an "
                    "'OMAP#' header (e.g. 'dOMAP').")
            sheet = cands[0]
        ws = wb[sheet]
        hdr_row, cols = _find_header(ws)
        if hdr_row is None:
            raise ValueError(f"Sheet '{sheet}' has no 'OMAP#' header row.")
        # the user's description of the sheet, used where a header is missing
        cols.setdefault("time", 0)
        cols.setdefault("file", 1)
        cols.setdefault("action", 2)
        cols.setdefault("pcl", 3)
        cols.setdefault("note", max(cols.values()) + 1
                        if "note" not in cols else cols["note"])

        def get(row, key):
            c = cols.get(key)
            return row[c] if c is not None and c < len(row) else None

        log = ExperimentLog(path=path,
                            mouse_id=os.path.splitext(os.path.basename(path))[0],
                            sheet=sheet, mouse_info=_read_mouse_info(wb))
        phases = [Phase(0, "Baseline", "", "")]
        used = {""}
        pending_sep = []
        seen_file = False
        for r, row in enumerate(ws.iter_rows(min_row=hdr_row + 1,
                                             values_only=True),
                                start=hdr_row + 1):
            fno = _file_no(get(row, "file"))
            action = _cell_text(get(row, "action"))
            pcl_raw = get(row, "pcl")
            note = _cell_text(get(row, "note"))
            if fno is None:
                if seen_file and action:
                    pending_sep.append(action)
                continue
            if not action and _pcl(pcl_raw) is None:
                continue                      # an unused placeholder row
            if pending_sep:
                label = pending_sep[0]
                suf, head = _phase_suffix(label, used)
                used.add(suf)
                phases.append(Phase(len(phases), label, suf, head))
                pending_sep = []
            seen_file = True
            log.entries.append(LogEntry(
                row=r, file_no=fno, time=_time_text(get(row, "time")),
                action=action, pcl=_pcl(pcl_raw),
                srp=_cell_text(get(row, "srp")), note=note,
                phase=len(phases) - 1))
        log.phases = phases
    finally:
        wb.close()
    _apply_note_flags(log)
    assign_default_titles(log)
    _default_selection(log)
    return log


NO11_RE = re.compile(r"no\s*1\s*[:：]\s*1", re.I)


def _apply_note_flags(log: ExperimentLog):
    count = {}
    for e in log.entries:
        if NO11_RE.search(e.note or ""):
            n = count.get(e.phase, 0) + 1
            count[e.phase] = n
            e.flags.append("no AV 1:1" if n == 1 else "A not 1:1")


def is_s1s1(action: str) -> bool:
    return "S1S1" in (action or "").upper().replace(" ", "")


def _default_selection(log: ExperimentLog):
    """S1S1 recordings with a PCL, except those whose note says the atrium
    did not follow (OMAP2014 summaries are S1S1 restitution data)."""
    any_s1 = any(is_s1s1(e.action) and e.pcl for e in log.entries)
    for e in log.entries:
        ok = e.pcl is not None and "A not 1:1" not in e.flags
        if any_s1:
            ok = ok and is_s1s1(e.action)
        e.selected = bool(ok)


def assign_default_titles(log: ExperimentLog, entries=None):
    """Title = the PCL ('150'); a PCL repeated within a phase becomes
    '150-2', '150-3' ...; a file without a PCL is titled by its protocol."""
    entries = log.entries if entries is None else entries
    seen = {}
    for e in entries:
        base = fmt_num(e.pcl) if e.pcl else _safe_title(e.action) or e.file_no
        key = (e.phase, base)
        n = seen.get(key, 0) + 1
        seen[key] = n
        e.title = base if n == 1 else f"{base}-{n}"


def _safe_title(text: str) -> str:
    t = re.sub(r"[^A-Za-z0-9\-]+", "", (text or "").replace(" ", ""))
    return t[:16]


# --------------------------------------------------------------------------- #
# Recordings
# --------------------------------------------------------------------------- #
def find_recording(folder: str, file_no: str) -> str | None:
    """The .rsh of recording ``file_no`` in ``folder`` (camera A preferred;
    the partner camera is paired by the loader)."""
    if not folder or not os.path.isdir(folder):
        return None
    hits = {}
    pat = re.compile(rf"(?:^|[^0-9]){re.escape(file_no)}([AB])\.rsh$", re.I)
    for f in os.listdir(folder):
        m = pat.search(f)
        if m and not f.startswith("._"):
            hits[m.group(1).upper()] = os.path.join(folder, f)
    return hits.get("A") or hits.get("B")


def guess_data_folder(log_path: str) -> str:
    """The folder holding the recordings: the log's own folder if it has
    .rsh files, else a sub-folder named after the log, else the log's
    folder."""
    folder = os.path.dirname(os.path.abspath(log_path))
    stem = os.path.splitext(os.path.basename(log_path))[0]
    for cand in (folder, os.path.join(folder, stem)):
        try:
            if any(f.lower().endswith(".rsh") for f in os.listdir(cand)):
                return cand
        except OSError:
            continue
    return folder


def load_session(rsh_path: str, settings: AutoSettings, opts=None,
                 progress=None) -> pipeline.Session:
    from .preprocess import PreprocessOptions
    opts = opts or PreprocessOptions()
    force = settings.vm_letter if settings.vm_letter in ("A", "B") else None
    return pipeline.load_dual(rsh_path, opts, auto_assign=force is None,
                              force_vm_letter=force, progress=progress)


# --------------------------------------------------------------------------- #
# Beat selection
# --------------------------------------------------------------------------- #
@dataclass
class BeatPick:
    ok: bool = False
    status: str = ""            # "OK", "PCL mismatch", "no beats", "no PCL"
    message: str = ""
    peaks: np.ndarray = field(default_factory=lambda: np.array([], int))
    candidates: np.ndarray = field(default_factory=lambda: np.array([], int))
    chosen: list = field(default_factory=list)       # peak frames
    detected_cl_ms: float = float("nan")
    paced_until_ms: float = float("nan")
    tail_from_ms: float = float("nan")
    manual: bool = False
    # APD80 of each candidate beat on the ROI-mean trace (OMAP2014 rule) and
    # the alternans check made from it
    cand_apd: np.ndarray = field(default_factory=lambda: np.array([], float))
    cand_scores: np.ndarray = field(default_factory=lambda: np.array([], float))
    alternans_ms: float = float("nan")
    alternans: bool = False


def _tolerance(pcl_ms, dt):
    return max(1.5 * dt, 0.10 * pcl_ms)


def _segments(trace, peaks, pre, post):
    n = len(trace)
    segs = []
    for p in peaks:
        a, b = p - pre, p + post
        if a < 0 or b > n:
            segs.append(None)
            continue
        s = np.asarray(trace[a:b], float)
        sd = s.std()
        segs.append((s - s.mean()) / sd if sd > 0 else None)
    return segs


def pick_paced_beats(trace, fps: float, pcl_ms: float | None,
                     settings: AutoSettings | None = None) -> BeatPick:
    """Choose the beat(s) to measure in one ROI voltage trace.

    A beat qualifies when the interval to the previous **and** to the next
    beat both equal the PCL (``|interval - PCL| <= max(10 % PCL, 1.5
    frames)``) -- i.e. it is captured by the pacing and is not the last
    paced beat -- and it lies before the unpaced tail at the end of the
    recording (``settings.tail_ms``, usually the last second).  Among the
    qualifying beats, the one(s) whose waveform correlates best with the
    median paced beat are chosen, so a beat distorted by motion or noise is
    not picked.

    No qualifying beat means the tissue did not follow the pacing at this
    PCL (2:1 capture, the atrium unable to keep up, a wrong PCL in the log):
    the file is reported, not measured.
    """
    st = settings or AutoSettings()
    tr = np.asarray(trace, float)
    out = BeatPick()
    dt = 1000.0 / fps
    n = len(tr)
    out.tail_from_ms = max(0.0, n * dt - st.tail_ms)
    tail_frame = out.tail_from_ms / dt
    if n < 10 or not np.all(np.isfinite(tr)):
        out.status, out.message = "no beats", "trace is empty or invalid"
        return out

    if not pcl_ms:
        # no pacing (sinus rhythm): the regular rhythm itself is the target
        pk, cl = analysis.local_rhythm(tr, fps, float("nan"))
        if pk is None:
            pk = analysis.detect_beats(tr, fps, min_cycle_ms=60.0,
                                       prominence_frac=0.2)
            cl = float(np.median(np.diff(pk)) * dt) if len(pk) > 2 else np.nan
        if not np.isfinite(cl):
            out.peaks = np.asarray(pk, int)
            out.status, out.message = "no beats", "no regular rhythm found"
            return out
        pcl_eff, status = cl, "no PCL"
    else:
        pcl_eff, status = float(pcl_ms), "OK"

    tol = _tolerance(pcl_eff, dt)
    best = None
    for prom in (0.3, 0.2, 0.15, 0.1, 0.07):
        pk = analysis.detect_beats(tr, fps, min_cycle_ms=max(8.0, 0.6 * pcl_eff),
                                   prominence_frac=prom)
        pk = np.asarray(pk, int)
        if len(pk) < 3:
            cand = np.array([], int)
        else:
            d = np.diff(pk) * dt
            okd = np.abs(d - pcl_eff) <= tol
            idx = np.where(okd[:-1] & okd[1:])[0] + 1
            idx = idx[pk[idx] < tail_frame]
            cand = pk[idx]
        if best is None or len(cand) > len(best[1]):
            best = (pk, cand)
    pk, cand = best
    out.peaks = pk
    out.candidates = cand

    if len(cand) == 0:
        out.status = "PCL mismatch" if pcl_ms else "no beats"
        body = pk[pk < tail_frame] if len(pk) else pk
        if len(body) >= 3:
            dcl = float(np.median(np.diff(body)) * dt)
            out.detected_cl_ms = dcl
            ratio = dcl / pcl_eff
            hint = ""
            if abs(ratio - round(ratio)) < 0.15 and round(ratio) >= 2:
                hint = f"（約 {int(round(ratio))}:1，心房未 1:1 跟上 pacing）"
            out.message = (f"偵測到的週期約 {dcl:.0f} ms，與 PCL "
                           f"{fmt_num(pcl_eff)} ms 不符{hint}")
        else:
            out.message = "找不到足夠的心跳"
        return out

    # the paced run, for reporting
    d = np.diff(pk) * dt
    okd = np.abs(d - pcl_eff) <= tol
    if okd.any():
        last = np.where(okd)[0].max() + 1
        out.paced_until_ms = float(pk[last] * dt)
    near = [x for i, x in enumerate(d) if okd[i]]
    out.detected_cl_ms = float(np.median(near)) if near else float("nan")

    # most typical beat: correlation with the median paced beat
    pf = max(1, int(round(pcl_eff / dt)))
    pre, post = max(2, int(round(0.35 * pf))), max(3, int(round(0.65 * pf)))
    segs = _segments(tr, cand, pre, post)
    good = [s for s in segs if s is not None]
    scores = np.full(len(cand), -np.inf)
    if good:
        tmpl = np.median(np.vstack(good), axis=0)
        for i, s in enumerate(segs):
            if s is not None:
                scores[i] = float(np.corrcoef(s, tmpl)[0, 1])

    out.cand_scores = scores
    # alternans: APD80 of every candidate on the ROI-mean trace, with the
    # same window and rule as the per-pixel measurement (replaced by the
    # exact per-pixel ROI mean in prepare_file)
    out.cand_apd = _beat_apds(tr, pk, cand, pf, dt)
    _check_alternans(out, pk, cand)

    k = max(1, int(st.n_beats))
    if k == 1:
        out.chosen = [int(cand[int(np.argmax(scores))])]
    else:
        # k *consecutive* paced beats with the best mean score, so that under
        # alternans a long and a short beat are averaged together
        pos = {int(p): i for i, p in enumerate(pk)}
        best_run, best_score = None, -np.inf
        for j in range(len(cand) - k + 1):
            run = cand[j:j + k]
            if pos[int(run[-1])] - pos[int(run[0])] != k - 1:
                continue
            sc = float(np.mean(scores[j:j + k]))
            if sc > best_score:
                best_run, best_score = run, sc
        if best_run is None:
            order = np.argsort(-scores, kind="stable")
            best_run = cand[np.sort(order[:k])]
        out.chosen = sorted(int(c) for c in best_run)
    out.ok = True
    out.status = status
    rr = ", ".join(f"{c * dt:.0f}" for c in out.chosen)
    out.message = (f"paced CL {out.detected_cl_ms:.1f} ms · beat at {rr} ms"
                   + (f" · paced until {out.paced_until_ms:.0f} ms"
                      if np.isfinite(out.paced_until_ms) else ""))
    if out.alternans:
        idx = {int(c): i for i, c in enumerate(cand)}
        ch = [out.cand_apd[idx[c]] for c in out.chosen if c in idx]
        med = float(np.nanmedian(out.cand_apd))
        kind = ""
        if len(ch) == 1 and np.isfinite(ch[0]):
            kind = "，此拍為長 APD" if ch[0] > med else "，此拍為短 APD"
        out.message += (f" · ⚠ APD alternans（相鄰心跳 APD80 差約 "
                        f"{out.alternans_ms:.0f} ms{kind}；可把「每檔分析心跳數」"
                        f"設為 2 取長短兩拍平均）")
    if status == "no PCL":
        out.message = f"無 PCL（以自身節律 {pcl_eff:.0f} ms 為準）· " + out.message
    return out


def _beat_apds(tr, peaks, cand, pf, dt):
    """APD80 (OMAP2014 rule, foot-to-next-foot window) of each candidate beat
    on one trace."""
    out = np.full(len(cand), np.nan)
    peaks = list(int(p) for p in peaks)
    for i, c in enumerate(cand):
        c = int(c)
        j = peaks.index(c) if c in peaks else -1
        nxt = peaks[j + 1] if 0 <= j < len(peaks) - 1 else None
        a, b = o2014.beat_window(tr, c, nxt, pf)
        if b - a >= 3:
            out[i] = o2014.durations(tr[a:b + 1], [80], dt)[80][0]
    return out


def _check_alternans(out: BeatPick, peaks, cand):
    """Flag beat-to-beat alternation of APD among consecutive paced beats:
    the differences between neighbours alternate in sign and are large
    (median >= max(4 ms, 10 % of the APD))."""
    d = out.cand_apd
    if len(d) < 4:
        return
    pos = {int(p): i for i, p in enumerate(peaks)}
    diffs = []
    for i in range(len(cand) - 1):
        if pos[int(cand[i + 1])] - pos[int(cand[i])] == 1 and \
                np.isfinite(d[i]) and np.isfinite(d[i + 1]):
            diffs.append(d[i + 1] - d[i])
        else:
            diffs.append(np.nan)
    diffs = np.asarray(diffs)
    ok = np.isfinite(diffs)
    if ok.sum() < 3:
        return
    mag = float(np.nanmedian(np.abs(diffs)))
    pairs = ok[:-1] & ok[1:]
    if not pairs.any():
        return
    flips = float(np.mean(np.sign(diffs[:-1][pairs]) != np.sign(diffs[1:][pairs])))
    out.alternans_ms = mag
    med = float(np.nanmedian(d))
    out.alternans = bool(flips >= 0.7 and mag >= max(4.0, 0.10 * med))


def manual_pick(trace, fps, pcl_ms, frame: int, peaks=None) -> BeatPick:
    """A beat chosen by hand in the review step (snapped to its peak)."""
    tr = np.asarray(trace, float)
    dt = 1000.0 / fps
    half = max(2, int(round(0.3 * (pcl_ms or 100) / dt)))
    lo, hi = max(0, frame - half), min(len(tr), frame + half + 1)
    p = lo + int(np.argmax(tr[lo:hi]))
    out = BeatPick(ok=True, status="manual", manual=True,
                   peaks=np.asarray(peaks if peaks is not None else [], int),
                   chosen=[p])
    out.message = f"手動選擇 · beat at {p * dt:.0f} ms"
    out.detected_cl_ms = float(pcl_ms) if pcl_ms else float("nan")
    return out


# --------------------------------------------------------------------------- #
# Per-file analysis
# --------------------------------------------------------------------------- #
@dataclass
class Unit:
    """One choice of beat(s) for a file and ROI, with what it would report."""
    frames: list                 # peak frame(s), consecutive paced beats
    apd: float = float("nan")    # ROI mean of the per-pixel APD80 (2014 rule)
    catd: float = float("nan")   # ROI mean of the per-pixel CaTD80
    score: float = 0.0           # how typical of the paced train (0..1)
    forced: bool = False         # chosen by hand


@dataclass
class RoiFileResult:
    roi: str
    pick: BeatPick
    n_pixels: int = 0
    values: dict = field(default_factory=dict)    # param key -> (n_px,) array
    windows: list = field(default_factory=list)   # [{"Vm": (t0,t1), "Ca": ...}]
    vm_trace: np.ndarray | None = None
    ca_trace: np.ndarray | None = None
    ca_peaks: list = field(default_factory=list)
    units: list = field(default_factory=list)     # candidate Units
    restitution: str = ""        # "", "ok", "violation", "skipped"
    restitution_msg: str = ""
    # measurement windows adjusted by hand: beat index -> {"Vm": (t0, t1),
    # "Ca": (t0, t1)} in ms.  Vm (APD) and Ca (CaTD) have their own start
    # and end; a role missing here uses the automatic foot-to-foot window.
    custom_windows: dict = field(default_factory=dict)
    # values set by hand on the manual Calcium / APD tabs (landmarks moved on
    # the ROI-mean waveform): param key -> ROI value; written as one value
    overrides: dict = field(default_factory=dict)
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.pick.ok and not self.error and bool(self.values)


@dataclass
class FileResult:
    file_no: str
    rsh_path: str = ""
    pcl: float | None = None
    fps: float = 1000.0
    rois: dict = field(default_factory=dict)      # name -> RoiFileResult
    error: str = ""
    vm_name: str = ""
    ca_name: str = ""
    lite: object = None          # compact session: the ROI pixels only
    lite_rois: dict = field(default_factory=dict)
    window_mode: str = "tight"


def roi_traces(session, mask):
    """Mean Vm and Ca traces over the ROI's tissue pixels (the trace the ROI
    analysis itself uses), falling back to every ROI pixel."""
    out = {}
    for role, ch in session.channels.items():
        proc = ch.processed
        m = np.asarray(mask, bool)
        tissue = m & proc.mask
        use = tissue if tissue.sum() >= 3 else m
        out[role] = proc.dff[:, use].mean(axis=1).astype(np.float64)
    return out


class _RecName:
    """Stands in for a Recording once its frames have been dropped."""

    def __init__(self, rec):
        self.name = getattr(rec, "name", "")
        self.channel_letter = getattr(rec, "channel_letter", "")


def lite_session(session, rois: dict):
    """A compact copy of a loaded recording holding only the ROI pixels.

    Every ROI pixel of every channel is kept as one column of a 1 x N
    "image" (row-major order, so each ROI's pixels keep the order they have
    in the full frame).  The ROI analysis is purely per pixel, so it gives
    the same numbers on this copy as on the full recording, while taking a
    few MB instead of hundreds -- enough to keep every file of a mouse in
    memory, choose the beats of all files together, and re-measure a file
    instantly when a different beat is picked by hand.

    Returns ``(lite_session, lite_rois)``.
    """
    from .preprocess import Processed
    names = list(rois)
    union = np.zeros_like(np.asarray(rois[names[0]], bool))
    for n in names:
        union |= np.asarray(rois[n], bool)
    ys, xs = np.where(union)
    lite = pipeline.Session(opts=session.opts)
    lite.kinetics_manual = dict(getattr(session, "kinetics_manual", {}) or {})
    lite.pixel_size_mm = session.pixel_size_mm
    for role, ch in session.channels.items():
        pr = ch.processed
        dff = np.ascontiguousarray(pr.dff[:, ys, xs])[:, None, :]
        rest = getattr(pr, "rest_level", None)
        proc = Processed(
            dff=dff, mask=np.asarray(pr.mask)[ys, xs][None, :],
            fps=pr.fps, frame_interval_ms=pr.frame_interval_ms,
            amplitude=np.asarray(pr.amplitude)[ys, xs][None, :],
            inverted=pr.inverted,
            rest_level=(None if rest is None
                        else np.asarray(rest)[ys, xs][None, :]))
        lite.channels[role] = pipeline.ChannelResult(
            role=role, recording=_RecName(ch.recording), processed=proc,
            trace=dff[:, 0, :].mean(axis=1))
    lrois = {n: np.asarray(rois[n], bool)[ys, xs][None, :] for n in names}
    return lite, lrois


def _ca_peak(ca, vm_peak, pcl_frames, n):
    """The calcium peak belonging to a voltage beat (it lags by ~10-30 ms)."""
    a = max(0, vm_peak - max(1, int(round(0.1 * pcl_frames))))
    b = min(n, vm_peak + max(3, int(round(0.85 * pcl_frames))) + 1)
    return a + int(np.argmax(ca[a:b]))


# How the measurement window is placed around a beat (see tight_window)
WINDOW_FOOT_PCT = 10.0     # foot / return = 10 % of the beat's amplitude
WINDOW_PRE_MS = 5.0        # window starts this long before the foot
WINDOW_POST_MS = 10.0      # ... and ends this long after the return
WINDOW_PIXEL_Q = 99.0      # ... or after this % of ROI pixels reach 80 %
WINDOW_PIXEL_MARGIN_MS = 3.0


def tight_window(trace, peak, a0, b0, dt, pre_ms=None, post_ms=None):
    """Window that hugs one transient instead of spanning the whole
    diastole.

    ``[a0, b0]`` is the foot-to-next-foot interval (lowest point before the
    upstroke to the lowest point before the next upstroke), which only
    bounds the search: diastole is flat and noisy, so "the lowest point"
    can fall tens of ms before the upstroke or long after the trace has
    recovered.  Inside it, on a lightly smoothed copy of the trace:

    * **start** = the last frame before the peak still at the diastolic
      level (<= baseline + 10 % of the amplitude, baseline = 10th
      percentile before the peak), minus ``pre_ms`` (5 ms);
    * **end** = the first frame after the peak back at that level (90 %
      recovery), plus ``post_ms`` (10 ms) so that pixels that repolarise
      later than the ROI mean still reach their 80 % point inside the
      window; if the trace never recovers that far before the next beat
      (fast pacing), the next foot.

    Returns frame indices ``(a, b)``.
    """
    pre = WINDOW_PRE_MS if pre_ms is None else pre_ms
    post = WINDOW_POST_MS if post_ms is None else post_ms
    x = np.asarray(trace, float)
    a0, b0, peak = int(a0), int(b0), int(peak)
    if not (a0 < peak < b0):
        return a0, b0
    k = max(1, int(round(3.0 / dt)))                   # ~3 ms smoothing
    lo, hi = max(0, a0 - k), min(len(x), b0 + k + 1)
    seg = np.convolve(x[lo:hi], np.ones(k) / k, mode="same")
    sm = lambda i: seg[i - lo]                          # noqa: E731
    pk = a0 + int(np.argmax([sm(i) for i in range(a0, b0 + 1)]))
    pre_vals = np.array([sm(i) for i in range(a0, pk + 1)])
    base = float(np.percentile(pre_vals, 10))
    amp = sm(pk) - base
    if amp <= 0:
        return a0, b0
    level = base + WINDOW_FOOT_PCT / 100.0 * amp
    foot = a0
    for i in range(pk, a0 - 1, -1):
        if sm(i) <= level:
            foot = i
            break
    ret = None
    for i in range(pk, b0 + 1):
        if sm(i) <= level:
            ret = i
            break
    a = max(a0, foot - int(round(pre / dt)))
    b = b0 if ret is None else min(b0, ret + int(round(post / dt)))
    if b - a < 4:
        return a0, b0
    return int(a), int(b)


def _pixel_end(dff, mask, a, b_tight, b0, dt):
    """End of the window late enough for the ROI's slowest pixels: the
    time by which ``WINDOW_PIXEL_Q`` % of the pixels that recover to their
    80 % point inside the foot-to-foot window have done so (+3 ms).  The
    ROI-mean trace recovers before its latest pixels, so a window ended on
    the mean alone would cut those pixels off and shorten their APD."""
    m = np.asarray(mask, bool)
    if b0 <= b_tight or not m.any():
        return b_tight
    W = np.asarray(dff[a:b0 + 1][:, m], np.float64)        # (T, Npx)
    if W.shape[0] < 4:
        return b_tight
    mn = W.min(axis=0)
    rng = W.max(axis=0) - mn
    ok = rng > 0
    N = (W - mn) / np.where(ok, rng, 1.0)
    pk = np.argmax(N, axis=0)
    k = np.arange(W.shape[0])[:, None]
    fall = (N <= 0.2) & (k > pk[None, :])
    has = fall.any(axis=0) & ok
    if not has.any():
        return b_tight
    cross = np.argmax(fall, axis=0)[has]
    e = a + int(np.ceil(np.percentile(cross, WINDOW_PIXEL_Q))) + \
        int(round(WINDOW_PIXEL_MARGIN_MS / dt))
    return int(min(b0, max(b_tight, e)))


def beat_windows(vm, ca, peak, pcl_ms, dt, peaks=None, tight=True,
                 session=None, mask=None):
    """Measurement windows (ms) for one beat, one per channel: the voltage
    window for APD, the calcium window for CaTD (the calcium transient
    starts and ends later, so each has its own start and end).

    The search is bounded by the foot-to-next-foot interval; with ``tight``
    the window is then fitted to the transient (:func:`tight_window`) and,
    when ``session`` and ``mask`` are given, its end is moved later if the
    ROI's slowest pixels need it (:func:`_pixel_end`).  ``tight=False``
    gives the plain foot-to-next-foot windows (V4 / OMAP2014 manual)."""
    pf = (pcl_ms or 150.0) / dt
    n = len(vm)
    nxt = peak + int(round(pf))
    if peaks is not None and len(peaks):
        later = [int(p) for p in peaks if p > peak + 0.5 * pf]
        if later and later[0] <= peak + 1.5 * pf:
            nxt = later[0]
    nxt = int(analysis.refine_beats(vm, [min(nxt, n - 1)], 1000.0 / dt,
                                    search_ms=0.25 * pf * dt)[0])
    nxt_arg = nxt if nxt > peak + 2 and nxt < n else None

    def fit(role, trace, pk, a0, b0):
        if not tight:
            return a0, b0
        a, b = tight_window(trace, pk, a0, b0, dt)
        if session is not None and mask is not None and role in session.channels:
            b = _pixel_end(session.channels[role].processed.dff, mask, a, b, b0, dt)
        return a, b

    va, vb = o2014.beat_window(vm, int(peak), nxt_arg, pf)
    va, vb = fit("Vm", vm, int(peak), va, vb)
    out = {"Vm": (va * dt, vb * dt)}
    ca_peak = None
    if ca is not None:
        ca_peak = _ca_peak(ca, int(peak), pf, n)
        ca_next = (_ca_peak(ca, nxt, pf, n) if nxt_arg is not None else None)
        if ca_next is not None and ca_next <= ca_peak + 2:
            ca_next = None
        ca_a, ca_b = o2014.beat_window(ca, ca_peak, ca_next, pf)
        ca_a, ca_b = fit("Ca", ca, ca_peak, ca_a, ca_b)
        out["Ca"] = (ca_a * dt, ca_b * dt)
    return out, ca_peak


def _beat_durations(session, mask, vm, ca, beat, pcl_ms, dt, peaks, tight=True):
    """ROI mean of the per-pixel APD80 / CaTD80 for one beat, computed
    exactly as the ROI analysis does with the OMAP2014 rules (same window,
    same pixels, same rule) -- but without the rest of the analysis, so
    every candidate beat can be scored."""
    wins, _ = beat_windows(vm, ca, int(beat), pcl_ms, dt, peaks=peaks,
                           session=session, mask=mask, tight=tight)
    m = np.asarray(mask, bool)
    out = {}
    for role, key in (("Vm", "apd"), ("Ca", "catd")):
        ch = session.channels.get(role)
        if ch is None or role not in wins:
            out[key] = np.nan
            continue
        d = ch.processed.dff
        n = d.shape[0]
        a = max(0, int(round(wins[role][0] / dt)))
        b = min(n - 1, int(round(wins[role][1] / dt)))
        if b - a < 3:
            out[key] = np.nan
            continue
        v = o2014.durations(d[a:b + 1][:, m], [80], dt)[80]
        out[key] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
    return out["apd"], out["catd"]


def candidate_units(session, mask, rr: RoiFileResult, pcl_ms, dt, n_beats=1,
                    tight=True):
    """Every admissible choice of beat(s) for one file and ROI."""
    pick = rr.pick
    vm = np.asarray(rr.vm_trace, float)
    ca = None if rr.ca_trace is None else np.asarray(rr.ca_trace, float)
    cand = [int(c) for c in pick.candidates]
    if not cand:
        return []
    scores = (pick.cand_scores if len(pick.cand_scores) == len(cand)
              else np.zeros(len(cand)))
    apd, catd = [], []
    for c in cand:
        a, b = _beat_durations(session, mask, vm, ca, c, pcl_ms, dt, pick.peaks,
                               tight)
        apd.append(a)
        catd.append(b)
    apd, catd = np.asarray(apd), np.asarray(catd)
    pick.cand_apd = apd
    _check_alternans(pick, pick.peaks, np.asarray(cand))
    k = max(1, int(n_beats))
    pos = {int(p): i for i, p in enumerate(pick.peaks)}
    units = []
    for j in range(len(cand) - k + 1):
        run = cand[j:j + k]
        if pos.get(run[-1], -99) - pos.get(run[0], 0) != k - 1:
            continue
        with np.errstate(invalid="ignore"):
            units.append(Unit(frames=list(run),
                              apd=float(np.nanmean(apd[j:j + k])),
                              catd=float(np.nanmean(catd[j:j + k])),
                              score=float(np.nanmean(np.where(
                                  np.isfinite(scores[j:j + k]),
                                  scores[j:j + k], 0.0)))))
    if not units and k > 1:          # no consecutive run: best single beats
        order = np.argsort(-np.asarray(scores), kind="stable")[:k]
        order = np.sort(order)
        units.append(Unit(frames=[cand[i] for i in order],
                          apd=float(np.nanmean(apd[order])),
                          catd=float(np.nanmean(catd[order])),
                          score=float(np.nanmean(scores[order]))))
    return units


def _best_unit(units):
    return max(range(len(units)), key=lambda i: units[i].score) if units else None


def prepare_file(session, rois: dict, pcl_ms, settings=None,
                 forced: dict | None = None, progress=None) -> FileResult:
    """Step 1 for one recording: find the paced beats in every ROI, score
    every admissible beat, and keep a compact copy of the ROI pixels so that
    the file can be measured later without reloading it.

    The beat provisionally chosen is the most typical one (or the one
    chosen by hand: ``forced`` maps ROI -> frame); :func:`choose_restitution`
    may change it once every file of the mouse is prepared."""
    st = settings or AutoSettings()
    fr = FileResult(file_no="", pcl=pcl_ms)
    if "Vm" not in session.channels:
        fr.error = "no voltage channel"
        return fr
    vm_ch, ca_ch = session.channels["Vm"], session.channels.get("Ca")
    fr.vm_name = vm_ch.recording.name
    fr.ca_name = ca_ch.recording.name if ca_ch else ""
    fr.fps = vm_ch.processed.fps
    dt = vm_ch.processed.frame_interval_ms
    lite, lrois = lite_session(session, rois)
    fr.lite, fr.lite_rois = lite, lrois
    fr.window_mode = st.window_mode
    for i, name in enumerate(lrois):
        if progress:
            progress(i / max(1, len(lrois)), f"ROI {name}: choosing the beat")
        mask = lrois[name]
        tr = roi_traces(lite, mask)
        vm, ca = tr.get("Vm"), tr.get("Ca")
        pick = pick_paced_beats(vm, fr.fps, pcl_ms, st)
        rr = RoiFileResult(roi=name, pick=pick, n_pixels=int(mask.sum()),
                           vm_trace=vm.astype(np.float32),
                           ca_trace=None if ca is None else ca.astype(np.float32))
        fr.rois[name] = rr
        pcl_eff = pcl_ms or pick.detected_cl_ms
        if pick.ok:
            rr.units = candidate_units(lite, mask, rr, pcl_eff, dt, st.n_beats,
                                       fr.window_mode != "foot")
            b = _best_unit(rr.units)
            if b is not None:
                pick.chosen = list(rr.units[b].frames)
        f = (forced or {}).get(name)
        if f is not None:
            set_manual_beat(fr, name, int(f), pcl_ms, st)
    if progress:
        progress(1.0, "prepared")
    return fr


def set_manual_beat(fr: FileResult, roi: str, frame: int, pcl_ms, settings=None):
    """Use the beat nearest ``frame`` (snapped to its peak) for one ROI."""
    st = settings or AutoSettings()
    rr = fr.rois[roi]
    auto = rr.pick
    pick = manual_pick(rr.vm_trace, fr.fps, pcl_ms, int(frame))
    pick.peaks, pick.candidates = auto.peaks, auto.candidates
    pick.cand_scores, pick.tail_from_ms = auto.cand_scores, auto.tail_from_ms
    pick.cand_apd, pick.alternans = auto.cand_apd, auto.alternans
    pick.alternans_ms = auto.alternans_ms
    dt = 1000.0 / fr.fps
    pcl_eff = pcl_ms or auto.detected_cl_ms
    k = max(1, int(st.n_beats))
    frames = [pick.chosen[0]]
    if k > 1 and len(auto.peaks):         # and the following paced beats
        pk = [int(p) for p in auto.peaks]
        later = [p for p in pk if p > frames[0]]
        frames += later[:k - 1]
    pick.chosen = frames
    vm = np.asarray(rr.vm_trace, float)
    ca = None if rr.ca_trace is None else np.asarray(rr.ca_trace, float)
    ad = [_beat_durations(fr.lite, fr.lite_rois[roi], vm, ca, f, pcl_eff, dt,
                          auto.peaks, fr.window_mode != "foot") for f in frames]
    u = Unit(frames=frames, apd=float(np.nanmean([x[0] for x in ad])),
             catd=float(np.nanmean([x[1] for x in ad])), score=1.0, forced=True)
    rr.units = [x for x in rr.units if not x.forced] + [u]
    rr.pick = pick
    rr.custom_windows = {}
    rr.overrides = {}
    return rr


def measure_file(fr: FileResult, params, roi_names=None, progress=None):
    """Step 3: every requested parameter for the chosen beat(s), per ROI
    pixel, with the manual analysis' own ROI code (OMAP2014 rules)."""
    keys = [k for k in params if k in PARAM_BY_KEY]
    s = fr.lite
    if s is None:
        return fr
    dt = s.channels["Vm"].processed.frame_interval_ms
    for i, name in enumerate(roi_names or list(fr.rois)):
        rr = fr.rois.get(name)
        if rr is None:
            continue
        rr.values, rr.windows, rr.ca_peaks, rr.error = {}, [], [], ""
        if not rr.pick.ok or not rr.pick.chosen:
            continue
        if progress:
            progress(i / max(1, len(fr.rois)), f"ROI {name}: measuring")
        mask = fr.lite_rois[name]
        vm = np.asarray(rr.vm_trace, float)
        ca = None if rr.ca_trace is None else np.asarray(rr.ca_trace, float)
        pcl_eff = fr.pcl or rr.pick.detected_cl_ms
        run = np.asarray(rr.pick.candidates if len(rr.pick.candidates)
                         else rr.pick.chosen, int)
        stacks = {k: [] for k in keys}
        try:
            for bi, beat in enumerate(rr.pick.chosen):
                wins, ca_pk = beat_windows(vm, ca, int(beat), pcl_eff, dt,
                                           peaks=rr.pick.peaks, session=s,
                                           mask=mask,
                                           tight=fr.window_mode != "foot")
                for role, w in (rr.custom_windows.get(bi) or {}).items():
                    if role in wins and w is not None:
                        wins[role] = (float(w[0]), float(w[1]))
                rr.windows.append(wins)
                rr.ca_peaks.append(ca_pk)
                res = {}
                for role, ch in s.channels.items():
                    if role not in wins:
                        continue
                    t0, t1 = wins[role]
                    res[role] = analysis.roi_statistics(
                        ch.processed, mask, run, t_start_ms=t0, t_end_ms=t1,
                        levels=LEVELS, role=role,
                        baseline_offset=pipeline.baseline_offset(s, role),
                        omap2014_rules=True)
                for k in keys:
                    p = PARAM_BY_KEY[k]
                    r = res.get(p.role)
                    if r is None or p.raw not in r.raw or r.raw[p.raw].shape[0] < 1:
                        stacks[k].append(np.full(int(mask.sum()), np.nan))
                    else:
                        stacks[k].append(np.asarray(r.raw[p.raw][0], float))
        except Exception as exc:                       # pragma: no cover
            rr.error = f"{type(exc).__name__}: {exc}"
            continue
        import warnings
        for k, rows in stacks.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rr.values[k] = np.nanmean(np.vstack(rows), axis=0)
        for k, v in rr.overrides.items():
            rr.values[k] = np.array([v], float)
        # what this choice reports, for the restitution check
        ap, ct = [], []
        for w in rr.windows:
            a, c = window_durations(s, mask, w, dt)
            ap.append(a)
            ct.append(c)
        u = _unit_of(rr)
        with np.errstate(invalid="ignore"):
            u.apd = float(np.nanmean(ap)) if np.isfinite(ap).any() else np.nan
            u.catd = float(np.nanmean(ct)) if np.isfinite(ct).any() else np.nan
        if "APD" in rr.overrides:
            u.apd = float(rr.overrides["APD"])
        if "Cai" in rr.overrides:
            u.catd = float(rr.overrides["Cai"])
        if u not in rr.units:
            rr.units.append(u)
    return fr


def window_durations(session, mask, wins, dt):
    """ROI mean of the per-pixel APD80 (Vm window) and CaTD80 (Ca window)
    for the given windows (ms), OMAP2014 rule."""
    m = np.asarray(mask, bool)
    out = []
    for role in ("Vm", "Ca"):
        ch = session.channels.get(role)
        if ch is None or role not in wins:
            out.append(np.nan)
            continue
        d = ch.processed.dff
        a = max(0, int(round(wins[role][0] / dt)))
        b = min(d.shape[0] - 1, int(round(wins[role][1] / dt)))
        if b - a < 3:
            out.append(np.nan)
            continue
        v = o2014.durations(d[a:b + 1][:, m], [80], dt)[80]
        out.append(float(np.nanmean(v)) if np.isfinite(v).any() else np.nan)
    return out[0], out[1]


def kinetics_overrides(role: str, params, touched) -> dict:
    """Parameters changed by landmarks moved by hand on the manual Calcium
    (``role`` "Ca", calcium.CaParams) or APD (``role`` "Vm", apd.APParams)
    tab.  Only the parameters that depend on a moved landmark are returned
    (ROI-mean waveform values, V4 kinetics definitions)."""
    t = set(touched or ())
    out = {}

    def put(key, v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return
        if np.isfinite(v):
            out[key] = v
    # strict: a value is taken over only when its own landmark was moved,
    # so fixing the peak for TTP never swaps the OMAP2014 APD / CaTD for the
    # waveform definition behind the user's back
    if role == "Ca":
        if t & {"t0", "peak"}:
            put("CaTTP", params.ttp_ms)
        for lvl, key in ((50, "CaTD50"), (80, "Cai"), (90, "CaTD90")):
            if t & {f"CaD{lvl}", "baseline"}:
                put(key, (params.cad or {}).get(lvl))
        if t & {"T50", "CaD50", "CaD80", "CaD90", "baseline"}:
            put("Catau", params.tau_fall_ms)
        if t & {"peak", "baseline"}:
            put("CaAmp", params.amplitude)
    else:
        if t & {"t0", "peak"}:
            put("TTP", params.ttp_ms)
        for lvl, key in ((50, "APD50"), (80, "APD"), (90, "APD90")):
            if t & {f"APD{lvl}", "activation", "baseline"}:
                put(key, (params.apd or {}).get(lvl))
        if t & {"peak", "baseline"}:
            put("VmAmp", params.amplitude)
    return out


def set_overrides(fr: FileResult, roi: str, role: str, values: dict):
    """Replace the hand-set values of one channel (``values`` empty clears
    them)."""
    rr = fr.rois[roi]
    keep = {k: v for k, v in rr.overrides.items()
            if PARAM_BY_KEY.get(k) is None or PARAM_BY_KEY[k].role != role}
    keep.update(values or {})
    rr.overrides = keep


def auto_windows(fr: FileResult, roi: str, beat_index: int = 0) -> dict:
    """The automatic measurement windows of a chosen beat."""
    rr = fr.rois[roi]
    dt = 1000.0 / fr.fps
    beat = rr.pick.chosen[beat_index]
    pcl_eff = fr.pcl or rr.pick.detected_cl_ms
    wins, _ = beat_windows(np.asarray(rr.vm_trace, float),
                           None if rr.ca_trace is None
                           else np.asarray(rr.ca_trace, float),
                           int(beat), pcl_eff, dt, peaks=rr.pick.peaks,
                           session=fr.lite, mask=fr.lite_rois.get(roi),
                           tight=fr.window_mode != "foot")
    return wins


def set_window(fr: FileResult, roi: str, role: str, t0: float, t1: float,
               beat_index: int = 0):
    """Adjust one channel's measurement window by hand (ms, snapped to whole
    frames).  ``None`` for ``t0`` restores the automatic window."""
    rr = fr.rois[roi]
    cw = rr.custom_windows.setdefault(beat_index, {})
    if t0 is None:
        cw.pop(role, None)
    else:
        dt = 1000.0 / fr.fps
        a, b = sorted((float(t0), float(t1)))
        cw[role] = (round(a / dt) * dt, round(b / dt) * dt)
    if not cw:
        rr.custom_windows.pop(beat_index, None)


def analyse_file(session, rois: dict, pcl_ms, params, settings=None,
                 forced: dict | None = None, progress=None) -> FileResult:
    """One recording on its own (no restitution across files)."""
    fr = prepare_file(session, rois, pcl_ms, settings, forced, progress)
    return measure_file(fr, params)


# --------------------------------------------------------------------------- #
# Restitution: APD / CaTD must shorten as the PCL shortens
# --------------------------------------------------------------------------- #
_PENALTY = 1000.0      # per ms beyond the tolerance (reported as a violation)
_SOFT = 20.0           # per ms of any lengthening (avoided whenever possible)


def _group_combos(files, top=4):
    """All combinations of unit choices within one PCL group (files with the
    same PCL are not ordered against each other).  ``files``: [(id, units)]."""
    import itertools
    opts = []
    for _, units in files:
        idx = list(range(len(units)))
        if len(files) > 1 and len(idx) > top:
            idx = sorted(idx, key=lambda i: -units[i].score)[:top]
        opts.append(idx)
    out = []
    for combo in itertools.product(*opts):
        us = [files[j][1][i] for j, i in enumerate(combo)]
        out.append({
            "choice": combo,
            "apd_max": max(u.apd for u in us), "apd_min": min(u.apd for u in us),
            "catd_max": max(u.catd for u in us),
            "catd_min": min(u.catd for u in us),
            "score": sum(u.score for u in us)})
    return out


def _violation(prev, cur, tol=0.0):
    """Cost of following ``prev`` (longer PCL) by ``cur``: any lengthening
    is avoided if at all possible; lengthening beyond ``tol`` is a
    violation."""
    v = 0.0
    for key in ("apd", "catd"):
        hi, lo = cur[f"{key}_max"], prev[f"{key}_min"]
        if np.isfinite(hi) and np.isfinite(lo):
            d = hi - lo
            v += _PENALTY * max(0.0, d - tol) + _SOFT * max(0.0, d)
    return v


def choose_restitution(log: ExperimentLog, results: dict, roi_names,
                       entries=None, keep_current: bool = False,
                       tol_ms: float = 1.0) -> list:
    """Choose, for every phase and ROI, one beat per file so that APD80 and
    CaTD80 (the ROI means that will be reported) do not lengthen as the PCL
    shortens -- and, among the choices that satisfy that, the most typical
    beats.  Beats chosen by hand are kept as they are.

    Solved exactly by dynamic programming over the files ordered by PCL
    (files with the same PCL form one step).  When no choice satisfies the
    rule, the one with the smallest total violation is kept and the ROI is
    reported: the usual cause is a ROI that takes in pixels from outside the
    tissue or from the other atrium.

    Returns a list of problems: ``{"roi", "phase", "pairs": [(long_entry,
    short_entry, "APD"/"CaTD", long_value, short_value)]}``.
    """
    problems = []
    entries = [e for e in (entries or log.entries) if e.selected]
    phase_of = {p.index: p for p in log.phases}
    for ph_idx in sorted({e.phase for e in entries}):
        ph_entries = [e for e in entries if e.phase == ph_idx and e.pcl]
        for roi in roi_names:
            files = []
            for e in ph_entries:
                fr = results.get(e.file_no)
                rr = fr.rois.get(roi) if fr else None
                if rr is None or not rr.pick.ok or not rr.units:
                    continue
                if keep_current:
                    opts = [_unit_of(rr)]
                else:
                    opts = [u for u in rr.units if u.forced] or \
                        [u for u in rr.units if np.isfinite(u.apd)
                         or np.isfinite(u.catd)] or rr.units
                files.append((e, rr, opts))
            for _, rr, _ in files:
                rr.restitution, rr.restitution_msg = "", ""
            if len(files) < 2:
                continue
            groups = {}
            for e, rr, opts in files:
                groups.setdefault(e.pcl, []).append((e, rr, opts))
            order = sorted(groups, reverse=True)           # long -> short
            layers = [_group_combos([(e.file_no, o) for e, _, o in groups[p]])
                      for p in order]
            # DP: cost = penalty * violation - typicality
            cost = [[-c["score"] for c in layers[0]]]
            back = [[None] * len(layers[0])]
            for li in range(1, len(layers)):
                row, brow = [], []
                for c in layers[li]:
                    best, arg = np.inf, None
                    for pi, pc in enumerate(layers[li - 1]):
                        v = cost[li - 1][pi] + _violation(pc, c, tol_ms)
                        if v < best:
                            best, arg = v, pi
                    row.append(best - c["score"])
                    brow.append(arg)
                cost.append(row)
                back.append(brow)
            ci = int(np.argmin(cost[-1]))
            picks = [None] * len(layers)
            for li in range(len(layers) - 1, -1, -1):
                picks[li] = ci
                ci = back[li][ci] if li > 0 else None
            # apply, and list the violations of the solution
            pairs = []
            for li, p in enumerate(order):
                combo = layers[li][picks[li]]
                for (e, rr, opts), ui in zip(groups[p], combo["choice"]):
                    if list(opts[ui].frames) != list(rr.pick.chosen):
                        rr.custom_windows = {}
                        rr.overrides = {}
                    rr.pick.chosen = list(opts[ui].frames)
                    rr.restitution = "ok"
            for li in range(1, len(order)):
                prev_files, cur_files = groups[order[li - 1]], groups[order[li]]
                for (e1, r1, _) in prev_files:
                    u1 = _unit_of(r1)
                    for (e2, r2, _) in cur_files:
                        u2 = _unit_of(r2)
                        for lab, a, b in (("APD", u1.apd, u2.apd),
                                          ("CaTD", u1.catd, u2.catd)):
                            if np.isfinite(a) and np.isfinite(b) and \
                                    b > a + tol_ms:
                                pairs.append((e1, e2, lab, a, b))
                                for rr_ in (r1, r2):
                                    rr_.restitution = "violation"
            for e1, e2, lab, a, b in pairs:
                txt = (f"{lab}80 在 PCL {fmt_num(e1.pcl)}→{fmt_num(e2.pcl)} ms 沒有縮短"
                       f"（{a:.1f} → {b:.1f} ms），建議重新圈選 ROI")
                for e in (e1, e2):
                    rr = results[e.file_no].rois[roi]
                    if txt not in rr.restitution_msg:
                        rr.restitution_msg = "; ".join(
                            x for x in [rr.restitution_msg, txt] if x)
            if pairs:
                problems.append({"roi": roi,
                                 "phase": phase_of.get(ph_idx).label
                                 if phase_of.get(ph_idx) else "",
                                 "pairs": pairs})
    return problems


def _unit_of(rr: RoiFileResult) -> Unit:
    for u in rr.units:
        if list(u.frames) == list(rr.pick.chosen):
            return u
    return Unit(frames=list(rr.pick.chosen))


def check_restitution(log, results, roi_names, entries=None,
                      tol_ms: float = 1.0) -> list:
    """Re-check the current choices (after a beat was changed by hand)
    without choosing anew."""
    return choose_restitution(log, results, roi_names, entries,
                              keep_current=True, tol_ms=tol_ms)


def reset_auto_beat(fr: FileResult, roi: str, settings=None):
    """Drop a hand-chosen beat and score the candidates again."""
    st = settings or AutoSettings()
    rr = fr.rois[roi]
    mask = fr.lite_rois[roi]
    pick = pick_paced_beats(np.asarray(rr.vm_trace, float), fr.fps, fr.pcl, st)
    rr.pick = pick
    rr.units = []
    rr.custom_windows = {}
    rr.overrides = {}
    if pick.ok:
        dt = 1000.0 / fr.fps
        rr.units = candidate_units(fr.lite, mask, rr, fr.pcl or
                                   pick.detected_cl_ms, dt, st.n_beats,
                                   fr.window_mode != "foot")
        b = _best_unit(rr.units)
        if b is not None:
            pick.chosen = list(rr.units[b].frames)
    return rr


# --------------------------------------------------------------------------- #
# Summary workbook
# --------------------------------------------------------------------------- #
ALL_SHEET = "ALL"
QC_SHEET = "QC"
MICE_SHEET = "Mice"          # the log's mouse information, one row per mouse
COLUMNS_SHEET = "Columns"    # what each column of a mouse sheet holds
FIXED_COLS = ["Group", "ID", "Condition"]
COLUMN_COLS = ["ID", "Column", "ROI", "Title", "PCL", "Param", "Suffix",
               "Phase", "File", "Pixels"]
QC_COLS = ["ID", "Phase", "File", "Title", "Protocol", "PCL (ms)", "ROI",
           "Status", "Paced CL (ms)", "Beat (ms)", "Vm window (ms)",
           "Ca window (ms)", "ROI pixels", "Message", "Analysed"]


def _round(v, digits):
    if v is None or not np.isfinite(v):
        return None
    r = round(float(v), digits)
    return int(r) if digits == 0 else r


def _entry_order(e: LogEntry, i: int):
    return (-(e.pcl or -1e9) if e.pcl else 1e9, i)


def mouse_columns(log: ExperimentLog, results: dict, roi_names, params,
                  entries=None):
    """Columns of one mouse's sheet: [(header, [values...]), ...].

    Per phase: the voltage block (for each ROI, for each file by PCL
    descending: its Vm parameters), then the calcium block; phases are
    separated by an empty column.  ``header`` is None for a separator.
    """
    entries = [e for e in (entries or log.entries)
               if e.selected and e.file_no in results]
    cols = []            # (header, values, phase, (roi, entry, param))
    vm_keys = [k for k in params if PARAM_BY_KEY[k].role == "Vm"]
    ca_keys = [k for k in params if PARAM_BY_KEY[k].role == "Ca"]
    by_phase = {}
    for i, e in enumerate(entries):
        by_phase.setdefault(e.phase, []).append((i, e))
    phase_of = {p.index: p for p in log.phases}
    first = True
    for ph_idx in sorted(by_phase):
        ph = phase_of.get(ph_idx) or Phase(ph_idx, "", "", "")
        items = [e for _, e in sorted(by_phase[ph_idx],
                                      key=lambda t: _entry_order(t[1], t[0]))]
        if not first:
            cols.append((None, [], ph, None))
        first = False
        for keys in (vm_keys, ca_keys):
            for roi in roi_names:
                for e in items:
                    fr = results.get(e.file_no)
                    rr = fr.rois.get(roi) if fr else None
                    for k in keys:
                        head = f"{roi}{e.title}{k}{ph.suffix}"
                        if rr is not None and rr.ok and k in rr.values:
                            dig = PARAM_BY_KEY[k].digits
                            vals = [_round(v, dig) for v in rr.values[k]]
                        else:
                            vals = []
                        cols.append((head, vals, ph, (roi, e, k)))
    return cols


def qc_rows(log: ExperimentLog, results: dict, roi_names, entries=None):
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = []
    phase_of = {p.index: p for p in log.phases}
    for e in (entries or log.entries):
        if not e.selected:
            continue
        fr = results.get(e.file_no)
        ph = phase_of.get(e.phase)
        for roi in roi_names:
            rr = fr.rois.get(roi) if fr else None
            if fr is None:
                status, msg = "not analysed", ""
            elif fr.error:
                status, msg = "error", fr.error
            elif rr is None:
                status, msg = "not analysed", ""
            else:
                status = rr.pick.status if rr.ok else (
                    "error" if rr.error else rr.pick.status)
                msg = rr.error or rr.pick.message
                if rr.restitution == "violation":
                    status = f"{status} · restitution ✗"
                if rr.restitution_msg:
                    msg = f"{msg}; {rr.restitution_msg}"
                if rr.custom_windows:
                    roles = sorted({k for w in rr.custom_windows.values() for k in w})
                    msg = f"{msg}; 量測窗手動調整（{'、'.join(roles)}）"
                if rr.overrides:
                    msg = (f"{msg}; 手動 landmark（ROI 平均波形）："
                           + "、".join(f"{k}={v:.1f}" for k, v in rr.overrides.items()))
            dt = 1000.0 / fr.fps if fr else 1.0

            def wtxt(role):
                if not rr or not rr.windows:
                    return ""
                return "; ".join(f"{w[role][0]:.0f}-{w[role][1]:.0f}"
                                 for w in rr.windows if role in w)
            rows.append([
                log.mouse_id, ph.label if ph else "", e.file_no, e.title,
                e.action, e.pcl, roi, status,
                _round(rr.pick.detected_cl_ms, 1) if rr else None,
                ", ".join(f"{c * dt:.0f}" for c in rr.pick.chosen) if rr else "",
                wtxt("Vm"), wtxt("Ca"),
                rr.n_pixels if rr else None,
                "; ".join(x for x in [", ".join(e.flags), msg] if x), now])
    return rows


def _sheet_title(name: str) -> str:
    t = re.sub(r"[\[\]\*\?/\\:]", "_", name).strip("'") or "mouse"
    return t[:31]


def write_summary(path: str, log: ExperimentLog, results: dict, roi_names,
                  params, condition: str = "", group: str | None = None,
                  entries=None) -> dict:
    """Create or update the summary workbook at ``path``.

    * ``ALL`` (first sheet): one row per mouse -- Group, ID, Condition and
      the ROI mean of every column.  An existing row with the same ID is
      replaced; new columns are added at the right.
    * one sheet per mouse, named after its log file: one row per ROI pixel,
      and an ``=AVERAGE`` row at the bottom.  An existing sheet of that name
      is replaced in place.
    * ``QC``: which beat each value came from and why a file was skipped.

    Other sheets of an existing workbook are left untouched.
    """
    import openpyxl
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    group = log.group if group is None else group
    cols = mouse_columns(log, results, roi_names, params, entries)
    rows_qc = qc_rows(log, results, roi_names, entries)
    bold = Font(bold=True)
    sep_fill = PatternFill("solid", fgColor="FFF2CC")

    if os.path.exists(path):
        wb = openpyxl.load_workbook(path)
    else:
        wb = openpyxl.Workbook()
        wb.active.title = ALL_SHEET

    # ---- ALL ----------------------------------------------------------
    if ALL_SHEET in wb.sheetnames:
        ws_all = wb[ALL_SHEET]
    else:
        ws_all = wb.create_sheet(ALL_SHEET, 0)
    header = [c.value for c in ws_all[1]] if ws_all.max_row >= 1 else []
    while header and header[-1] in (None, ""):
        header.pop()
    if not header or all(h in (None, "") for h in header):
        header = list(FIXED_COLS)
    for fc in FIXED_COLS:
        if fc not in header:
            header.append(fc)
    col_of = {h: i for i, h in enumerate(header) if h not in (None, "")}

    def need(name):
        if name not in col_of:
            header.append(name)
            col_of[name] = len(header) - 1
        return col_of[name]

    means = {}
    for head, vals, ph, _src in cols:
        if head is None:
            if ph.header:
                need(ph.header)
            continue
        v = np.array([x for x in vals if x is not None], float)
        need(head)
        means[head] = float(v.mean()) if v.size else None
    for c, h in enumerate(header, start=1):
        cell = ws_all.cell(row=1, column=c, value=h)
        cell.font = bold
    id_col = col_of["ID"] + 1
    target = None
    for r in range(2, ws_all.max_row + 1):
        if str(ws_all.cell(row=r, column=id_col).value or "").strip() == \
                log.mouse_id:
            target = r
            break
    if target is None:
        target = ws_all.max_row + 1
        while target > 2 and all(ws_all.cell(row=target - 1, column=c).value
                                 in (None, "")
                                 for c in range(1, len(header) + 1)):
            target -= 1
    else:
        for c in range(1, len(header) + 1):
            name = header[c - 1]
            if name in means or name in ("Group", "ID"):
                ws_all.cell(row=target, column=c, value=None)
    ws_all.cell(row=target, column=col_of["Group"] + 1, value=group or None)
    ws_all.cell(row=target, column=id_col, value=log.mouse_id)
    if condition or ws_all.cell(row=target,
                                column=col_of["Condition"] + 1).value is None:
        ws_all.cell(row=target, column=col_of["Condition"] + 1,
                    value=condition or None)
    for head, m in means.items():
        ws_all.cell(row=target, column=col_of[head] + 1, value=m)
    ws_all.freeze_panes = "D2"

    # ---- mouse sheet ----------------------------------------------------
    title = _sheet_title(log.mouse_id)
    ids = set()
    for r in range(2, ws_all.max_row + 1):
        v = ws_all.cell(row=r, column=id_col).value
        if v not in (None, ""):
            ids.add(_sheet_title(str(v).strip()))
    if title in wb.sheetnames:
        pos = wb.sheetnames.index(title)
        wb.remove(wb[title])
    else:
        mouse_pos = [i for i, n in enumerate(wb.sheetnames) if n in ids]
        pos = (max(mouse_pos) + 1) if mouse_pos else \
            wb.sheetnames.index(ALL_SHEET) + 1
    ws = wb.create_sheet(title, pos)
    n_rows = max([len(v) for _, v, _, _ in cols] + [0])
    for c, (head, vals, ph, _src) in enumerate(cols, start=1):
        letter = get_column_letter(c)
        if head is None:
            ws.column_dimensions[letter].width = 3
            continue
        ws.cell(row=1, column=c, value=head).font = bold
        for r, v in enumerate(vals, start=2):
            if v is not None:
                ws.cell(row=r, column=c, value=v)
        if n_rows:
            cell = ws.cell(row=n_rows + 2, column=c,
                           value=f"=AVERAGE({letter}2:{letter}{n_rows + 1})")
            cell.font = bold
            cell.fill = sep_fill
        ws.column_dimensions[letter].width = max(9, len(head) + 2)
    ws.freeze_panes = "A2"

    # ---- Mice: the log's mouse information, for the statistics template --
    info = {"ID": log.mouse_id, "Group": group or "", "Condition": condition or ""}
    for k, v in (log.mouse_info or {}).items():
        k = str(k).strip()
        if k and k not in info:
            info[k] = v
    if MICE_SHEET in wb.sheetnames:
        wm = wb[MICE_SHEET]
        head = [c.value for c in wm[1] if c.value not in (None, "")]
        keep = [[c.value for c in row] for row in wm.iter_rows(min_row=2)
                if row and str(row[0].value or "").strip() != log.mouse_id
                and any(c.value not in (None, "") for c in row)]
        wb.remove(wm)
    else:
        head, keep = [], []
    for k in info:
        if k not in head:
            head.append(k)
    wm = wb.create_sheet(MICE_SHEET)
    for c, h in enumerate(head, start=1):
        wm.cell(row=1, column=c, value=h).font = bold
    for r, row in enumerate(keep, start=2):
        for c, v in enumerate(row, start=1):
            wm.cell(row=r, column=c, value=v)
    for c, h in enumerate(head, start=1):
        if h in info:
            wm.cell(row=len(keep) + 2, column=c, value=info[h])
    wm.freeze_panes = "A2"

    # ---- Columns: what each column of this mouse's sheet holds -----------
    crows = []
    for head_name, vals, ph, src in cols:
        if head_name is None or src is None:
            continue
        roi, e, k = src
        crows.append([log.mouse_id, head_name, roi, e.title,
                      e.pcl if e.pcl else None, k, ph.suffix, ph.label,
                      e.file_no, len(vals)])
    if COLUMNS_SHEET in wb.sheetnames:
        wc = wb[COLUMNS_SHEET]
        keep = [[c.value for c in row] for row in wc.iter_rows(min_row=2)
                if row and str(row[0].value or "").strip() != log.mouse_id
                and any(c.value not in (None, "") for c in row)]
        wb.remove(wc)
    else:
        keep = []
    wc = wb.create_sheet(COLUMNS_SHEET)
    for c, h in enumerate(COLUMN_COLS, start=1):
        wc.cell(row=1, column=c, value=h).font = bold
    for r, row in enumerate(keep + crows, start=2):
        for c, v in enumerate(row, start=1):
            wc.cell(row=r, column=c, value=v)
    wc.freeze_panes = "A2"

    # ---- QC ------------------------------------------------------------
    if QC_SHEET in wb.sheetnames:
        wq = wb[QC_SHEET]
        keep = [[c.value for c in row] for row in wq.iter_rows(min_row=2)
                if row and str(row[0].value or "").strip() != log.mouse_id
                and any(c.value not in (None, "") for c in row)]
        wb.remove(wq)
    else:
        keep = []
    wq = wb.create_sheet(QC_SHEET)
    for c, h in enumerate(QC_COLS, start=1):
        wq.cell(row=1, column=c, value=h).font = bold
    for r, row in enumerate(keep + rows_qc, start=2):
        for c, v in enumerate(row, start=1):
            wq.cell(row=r, column=c, value=v)
    for c, w in enumerate([12, 22, 6, 9, 12, 8, 6, 13, 12, 14, 16, 16, 9,
                           60, 16], start=1):
        wq.column_dimensions[get_column_letter(c)].width = w
    wq.freeze_panes = "A2"

    # keep the order: ALL first, QC last
    if wb.sheetnames[0] != ALL_SHEET:
        wb.move_sheet(ALL_SHEET, offset=-wb.sheetnames.index(ALL_SHEET))
    for name in (MICE_SHEET, COLUMNS_SHEET, QC_SHEET):
        if name in wb.sheetnames:
            wb.move_sheet(name, offset=len(wb.sheetnames) - 1
                          - wb.sheetnames.index(name))
    for wsx in wb.worksheets:
        wsx.sheet_view.tabSelected = False
    wb.active = 0
    wb[ALL_SHEET].sheet_view.tabSelected = True
    wb.save(path)
    n_ok = sum(1 for r in rows_qc
               if str(r[7]).split(" ·")[0] in ("OK", "manual", "no PCL"))
    return {"path": path, "sheet": title,
            "columns": sum(1 for c in cols if c[0]),
            "pixels": n_rows, "qc_ok": n_ok, "qc_total": len(rows_qc)}
