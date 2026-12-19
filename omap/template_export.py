"""
template_export.py -- write the summary workbook into the lab's statistics
input template (OMAP_input_template.xlsx).

The automated mode's summary workbook holds, per mouse, one sheet of
per-pixel values with columns named ``<ROI><title><parameter><phase>``
(e.g. ``R150APD``, ``L130Caia``).  The statistics template instead wants one
row per animal and region, with columns named
``<indicator>_<treatment>_<PCL>`` (e.g. ``APD80_Baseline_150``,
``CaTD80_Apamin_130``).  This module converts the first into the second:

* ``Data``: APD80 and CaTD80 -- the ROI mean of the per-pixel values, the
  same number the summary workbook's ``ALL`` sheet carries.
* ``APD_Heterogeneity``: APD80 Max-Min, SD and COV across the ROI's pixels
  (computed here from the per-pixel values; nothing else can supply them).

The other sheets of the template (Alternans_CV, AA_Induction,
PatchClamp_IV, qPCR) are left as they are: the optical-mapping analysis
does not produce them.

A copy of the template is filled **in its own XML**, not through openpyxl,
because the template's Diet / Region drop-downs are stored in an Excel
extension that openpyxl discards when it saves.  Everything the template
has -- the 說明 and 選項 sheets, the drop-downs, the number rules, the
column widths -- survives.  With no template file, a plain workbook with
the same sheets and headers is written instead.
"""

from __future__ import annotations

import datetime as _dt
import os
import posixpath
import re
import zipfile
from dataclasses import dataclass, field

import numpy as np

from . import automation as au

# --------------------------------------------------------------------------- #
# The template's own layout
# --------------------------------------------------------------------------- #
HEADER_ROW = 2          # the row the statistics program reads
FIRST_DATA_ROW = 3
DATA_SHEET = "Data"
HET_SHEET = "APD_Heterogeneity"
OPTION_SHEET = "選項"

REGIONS = ["LCa", "HCa", "RA", "LA"]
DIETS = ["CTL", "HFD"]
SEXES = ["M", "F"]
DEFAULT_PCLS = [150.0, 130.0, 100.0, 70.0, 50.0]

# built-in headers, used when no template file is available
DATA_FIXED = ["Animal_ID", "Date", "Diet", "Region", "Sex", "Age_wk"]
DATA_TAIL = ["AF", "AF_type", "AF_duration_s", "Note"]
HET_FIXED = ["Animal_ID", "Diet", "Region"]
HET_TAIL = ["Note"]
HET_KINDS = ["APD80MaxMin", "APD80SD", "APD80COV"]
OTHER_SHEETS = {
    "Alternans_CV": (["Animal_ID", "Diet", "Region"],
                     ["APDAltThr", "CaTDAltThr", "CV", "STDangle"], ["Note"]),
    "AA_Induction": (["Animal_ID", "Diet"], ["AA", "AAdur"],
                     ["AA_type", "Note"]),
}

# the summary workbook's parameter key for each template indicator
INDICATORS = [("APD80", "APD"), ("CaTD80", "Cai")]


def treatment_name(suffix: str, phase_label: str = "") -> str:
    """A treatment name the template accepts (letters and digits, starting
    with a letter) from a phase: '' -> Baseline, 'a' + 'apamin 10uL ...' ->
    Apamin."""
    if not suffix:
        return "Baseline"
    word = next((w for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", phase_label or "")
                 if w.lower() not in ("add", "added", "direct", "injection",
                                      "start", "inject", "the", "after",
                                      "post", "and", "then")), "")
    if word and word[:1].lower() == suffix[:1].lower():
        return word[:1].upper() + word[1:]
    return suffix[:1].upper() + suffix[1:] if suffix[:1].isalpha() else f"P{suffix}"


def guess_diet(group: str) -> str:
    g = (group or "").lower()
    if "hfd" in g or "high" in g:
        return "HFD"
    if "ctl" in g or "ctrl" in g or "control" in g or "chow" in g:
        return "CTL"
    return ""


def guess_region(roi: str) -> str:
    r = (roi or "").strip()
    if r.upper() in (x.upper() for x in REGIONS):
        return next(x for x in REGIONS if x.upper() == r.upper())
    return {"R": "RA", "L": "LA", "RIGHT": "RA", "LEFT": "LA",
            "RAA": "RA", "LAA": "LA"}.get(r.upper(), "")


def guess_date(mouse_id: str) -> str:
    m = re.match(r"\s*(\d{4})(\d{2})(\d{2})", mouse_id or "")
    if not m:
        return ""
    try:
        return _dt.date(*(int(x) for x in m.groups())).isoformat()
    except ValueError:
        return ""


# --------------------------------------------------------------------------- #
# Reading the summary workbook
# --------------------------------------------------------------------------- #
@dataclass
class Col:
    """One column of a mouse's sheet."""
    column: str
    roi: str
    title: str
    param: str
    suffix: str
    pcl: float | None = None
    phase: str = ""


@dataclass
class Mouse:
    mouse_id: str
    sheet: str
    group: str = ""
    condition: str = ""
    info: dict = field(default_factory=dict)      # from the Mice sheet
    cols: list = field(default_factory=list)      # [Col]
    values: dict = field(default_factory=dict)    # column -> np.ndarray
    means: dict = field(default_factory=dict)     # column -> ALL sheet value


@dataclass
class Summary:
    path: str
    mice: list = field(default_factory=list)
    rois: list = field(default_factory=list)
    phases: dict = field(default_factory=dict)    # suffix -> phase label
    pcls: list = field(default_factory=list)

    def mouse(self, mouse_id):
        return next((m for m in self.mice if m.mouse_id == mouse_id), None)


_PARAMS_RE = "|".join(sorted((re.escape(k) for k in au.PARAM_BY_KEY),
                             key=len, reverse=True))
_COL_RE = re.compile(rf"^(?P<roi>.+?)(?P<title>\d+(?:[-.]\d+)?)"
                     rf"(?P<param>{_PARAMS_RE})(?P<suffix>[A-Za-z0-9]*)$")


def parse_column(name: str, rois=()) -> Col | None:
    """Split ``R150APDa`` into ROI R, title 150, parameter APD, phase a.

    The ROI names are matched first when they are known (they may contain
    digits, e.g. ``RA2``); otherwise the shortest leading ROI name that
    leaves a numeric title is taken."""
    if not name:
        return None
    for roi in sorted(rois, key=len, reverse=True):
        if name.startswith(roi):
            rest = name[len(roi):]
            m = re.match(rf"^(?P<title>\d+(?:[-.]\d+)?)(?P<param>{_PARAMS_RE})"
                         rf"(?P<suffix>[A-Za-z0-9]*)$", rest)
            if m:
                return Col(name, roi, m.group("title"), m.group("param"),
                           m.group("suffix"), _title_pcl(m.group("title")))
    m = _COL_RE.match(name)
    if not m:
        return None
    return Col(name, m.group("roi"), m.group("title"), m.group("param"),
               m.group("suffix"), _title_pcl(m.group("title")))


def _title_pcl(title: str) -> float | None:
    m = re.match(r"^(\d+(?:\.\d+)?)$", title or "")
    return float(m.group(1)) if m else None


def read_summary(path: str) -> Summary:
    """Read a summary workbook written by the automated mode."""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=False)
    try:
        out = Summary(path=path)
        meta = {}          # (mouse, column) -> Col, from the Columns sheet
        rois, phases = [], {}
        if au.COLUMNS_SHEET in wb.sheetnames:
            ws = wb[au.COLUMNS_SHEET]
            head = [str(c.value or "") for c in ws[1]]
            idx = {h: i for i, h in enumerate(head)}

            def g(row, key):
                i = idx.get(key)
                return row[i] if i is not None and i < len(row) else None
            for row in ws.iter_rows(min_row=2, values_only=True):
                if not row or not g(row, "ID"):
                    continue
                c = Col(column=str(g(row, "Column") or ""),
                        roi=str(g(row, "ROI") or ""),
                        title=str(g(row, "Title") or ""),
                        param=str(g(row, "Param") or ""),
                        suffix=str(g(row, "Suffix") or ""),
                        pcl=(float(g(row, "PCL")) if g(row, "PCL") not in
                             (None, "") else None),
                        phase=str(g(row, "Phase") or ""))
                meta[(str(g(row, "ID")), c.column)] = c
                if c.roi and c.roi not in rois:
                    rois.append(c.roi)
                phases.setdefault(c.suffix, c.phase)
        # the mice and their group / condition
        ids, all_means = [], {}
        if au.ALL_SHEET in wb.sheetnames:
            ws = wb[au.ALL_SHEET]
            head = [str(c.value or "") for c in ws[1]]
            ci = {h: i for i, h in enumerate(head)}
            for row in ws.iter_rows(min_row=2, values_only=True):
                mid = row[ci.get("ID", 1)] if len(row) > ci.get("ID", 1) else None
                if mid in (None, ""):
                    continue
                mid = str(mid).strip()
                ids.append((mid,
                            str(row[ci.get("Group", 0)] or "")
                            if len(row) > ci.get("Group", 0) else "",
                            str(row[ci.get("Condition", 2)] or "")
                            if len(row) > ci.get("Condition", 2) else ""))
                all_means[mid] = {
                    h: v for h, v in zip(head, row)
                    if h and isinstance(v, (int, float)) and not isinstance(v, bool)}
        info = {}
        if au.MICE_SHEET in wb.sheetnames:
            ws = wb[au.MICE_SHEET]
            head = [str(c.value or "") for c in ws[1]]
            for row in ws.iter_rows(min_row=2, values_only=True):
                d = {h: v for h, v in zip(head, row) if h}
                mid = str(d.get("ID") or "").strip()
                if mid:
                    info[mid] = d
        for mid, group, cond in ids:
            sheet = au._sheet_title(mid)
            if sheet not in wb.sheetnames:
                continue
            m = Mouse(mouse_id=mid, sheet=sheet, group=group, condition=cond,
                      info=info.get(mid, {}), means=all_means.get(mid, {}))
            ws = wb[sheet]
            head = [c.value for c in ws[1]]
            cols, keep = [], []
            for i, h in enumerate(head):
                if h in (None, ""):
                    continue
                c = meta.get((mid, str(h))) or parse_column(str(h), rois)
                if c is None:
                    continue
                c.phase = c.phase or phases.get(c.suffix, "")
                cols.append(c)
                keep.append(i)
                if c.roi and c.roi not in rois:
                    rois.append(c.roi)
                phases.setdefault(c.suffix, c.phase)
            vals = {c.column: [] for c in cols}
            for row in ws.iter_rows(min_row=2, values_only=True):
                for c, i in zip(cols, keep):
                    v = row[i] if i < len(row) else None
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        vals[c.column].append(float(v))
            m.cols = cols
            m.values = {k: np.asarray(v, float) for k, v in vals.items()}
            out.mice.append(m)
        out.rois = rois
        out.phases = phases
        pcls = sorted({c.pcl for m in out.mice for c in m.cols if c.pcl},
                      reverse=True)
        out.pcls = pcls
    finally:
        wb.close()
    return out


# --------------------------------------------------------------------------- #
# What goes into the template
# --------------------------------------------------------------------------- #
@dataclass
class Mapping:
    """How the summary's mice, ROIs and phases become template rows."""
    animal_id: dict = field(default_factory=dict)     # mouse -> Animal_ID
    diet: dict = field(default_factory=dict)
    date: dict = field(default_factory=dict)
    sex: dict = field(default_factory=dict)
    age: dict = field(default_factory=dict)
    region: dict = field(default_factory=dict)        # ROI -> Region
    treatment: dict = field(default_factory=dict)     # phase suffix -> name
    mice: list = field(default_factory=list)          # mice to export
    rois: list = field(default_factory=list)          # ROIs to export
    pcls: list = field(default_factory=list)
    heterogeneity: bool = True
    append: bool = True        # keep rows already in the template / output


def default_mapping(s: Summary) -> Mapping:
    m = Mapping(mice=[x.mouse_id for x in s.mice], rois=list(s.rois),
                pcls=[p for p in s.pcls if p in DEFAULT_PCLS] or list(s.pcls))
    for x in s.mice:
        info = {str(k).strip().lower(): v for k, v in (x.info or {}).items()}
        m.animal_id[x.mouse_id] = x.mouse_id
        m.diet[x.mouse_id] = guess_diet(x.group) or guess_diet(x.condition)
        m.date[x.mouse_id] = str(info.get("date") or "") or guess_date(x.mouse_id)
        sex = str(info.get("gender") or info.get("sex") or "").strip().upper()
        m.sex[x.mouse_id] = sex[:1] if sex[:1] in ("M", "F") else ""
        age = info.get("age_wk") or info.get("age") or info.get("week")
        m.age[x.mouse_id] = _num_text(age)
    for roi in s.rois:
        m.region[roi] = guess_region(roi)
    for suf, label in s.phases.items():
        m.treatment[suf] = treatment_name(suf, label)
    return m


def _num_text(v):
    if v in (None, ""):
        return ""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return au.fmt_num(v)
    m = re.search(r"\d+(?:\.\d+)?", str(v))
    return m.group(0) if m else ""


def _stats(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    if v.size == 0:
        return {}
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if v.size > 1 else 0.0
    return {"mean": mean, "maxmin": float(v.max() - v.min()), "sd": sd,
            "cov": (sd / mean * 100.0) if mean else float("nan")}


def data_column(indicator: str, treatment: str, pcl) -> str:
    return f"{indicator}_{treatment}_{au.fmt_num(pcl)}"


def build_rows(s: Summary, mp: Mapping):
    """``{sheet: (headers_needed, [row dicts])}`` for the template."""
    data_rows, het_rows = [], []
    needed_data, needed_het = [], []
    for mid in mp.mice:
        m = s.mouse(mid)
        if m is None:
            continue
        for roi in mp.rois:
            cols = [c for c in m.cols if c.roi == roi]
            if not cols:
                continue
            row = {"Animal_ID": mp.animal_id.get(mid, mid),
                   "Date": mp.date.get(mid, ""),
                   "Diet": mp.diet.get(mid, ""),
                   "Region": mp.region.get(roi, ""),
                   "Sex": mp.sex.get(mid, ""),
                   "Age_wk": mp.age.get(mid, "")}
            hrow = {"Animal_ID": row["Animal_ID"], "Diet": row["Diet"],
                    "Region": row["Region"]}
            got = False
            for c in cols:
                if c.pcl is None or c.pcl not in mp.pcls:
                    continue
                treat = mp.treatment.get(c.suffix) or treatment_name(c.suffix,
                                                                     c.phase)
                st = _stats(m.values.get(c.column, []))
                mean = m.means.get(c.column, st.get("mean"))
                if not st and mean is None:
                    continue
                for ind, key in INDICATORS:
                    if c.param != key or mean is None:
                        continue
                    name = data_column(ind, treat, c.pcl)
                    row[name] = round(float(mean), 2)
                    needed_data.append(name)
                    got = True
                if not st:
                    continue
                if mp.heterogeneity and c.param == "APD":
                    for kind, k in (("APD80MaxMin", "maxmin"),
                                    ("APD80SD", "sd"), ("APD80COV", "cov")):
                        name = f"{kind}_{treat}_{au.fmt_num(c.pcl)}"
                        if np.isfinite(st[k]):
                            hrow[name] = round(st[k], 2)
                            needed_het.append(name)
            if got:
                data_rows.append(row)
                if mp.heterogeneity and len(hrow) > 3:
                    het_rows.append(hrow)
    out = {DATA_SHEET: (_dedup(needed_data), data_rows)}
    if mp.heterogeneity and het_rows:
        out[HET_SHEET] = (_dedup(needed_het), het_rows)
    return out


def _dedup(seq):
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# --------------------------------------------------------------------------- #
# Writing into a copy of the template (its own XML)
# --------------------------------------------------------------------------- #
def _col_letter(i: int) -> str:
    s = ""
    while i >= 0:
        s = chr(ord("A") + i % 26) + s
        i = i // 26 - 1
    return s


def _col_index(letter: str) -> int:
    n = 0
    for ch in letter:
        n = n * 26 + (ord(ch.upper()) - 64)
    return n - 1


def repair_zip(path: str) -> dict:
    """Read an .xlsx whose parts may be missing (the lab's template
    references drawings that are not in the file, which makes openpyxl
    refuse it): returns the members with every dangling relationship
    removed."""
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        out = {}
        for it in z.infolist():
            data = z.read(it.filename)
            if it.filename.endswith(".rels"):
                base = posixpath.dirname(posixpath.dirname(it.filename))
                dropped = []

                def keep(m, base=base, dropped=dropped):
                    tag = m.group(0)
                    tgt = re.search(r'Target="([^"]+)"', tag)
                    if not tgt or "://" in tgt.group(1):
                        return tag
                    p = posixpath.normpath(posixpath.join(base, tgt.group(1)))
                    if p in names:
                        return tag
                    rid = re.search(r'Id="([^"]+)"', tag)
                    if rid:
                        dropped.append(rid.group(1))
                    return ""
                text = re.sub(r"<Relationship [^>]*/>", keep,
                              data.decode("utf-8"))
                data = text.encode("utf-8")
                if dropped:
                    sheet = it.filename.replace("_rels/", "").replace(".rels", "")
                    out.setdefault("_dropped", {})[sheet] = dropped
            out[it.filename] = data
    dropped = out.pop("_dropped", {})
    for sheet, rids in dropped.items():
        if sheet in out:
            text = out[sheet].decode("utf-8")
            for rid in rids:
                text = re.sub(rf'<(\w+:)?(drawing|legacyDrawing|picture)[^>]*'
                              rf'r:id="{re.escape(rid)}"[^>]*/>', "", text)
            out[sheet] = text.encode("utf-8")
    return out


def _sheet_paths(parts: dict) -> dict:
    wb = parts["xl/workbook.xml"].decode("utf-8")
    rels = parts["xl/_rels/workbook.xml.rels"].decode("utf-8")
    target = {m.group(1): m.group(2) for m in
              re.finditer(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels)}
    out = {}
    for m in re.finditer(r'<sheet[^>]*name="([^"]+)"[^>]*r:id="(rId\d+)"', wb):
        t = target.get(m.group(2), "")
        if t:
            out[m.group(1)] = posixpath.normpath(posixpath.join("xl", t))
    return out


def _shared_strings(parts: dict) -> list:
    raw = parts.get("xl/sharedStrings.xml")
    if not raw:
        return []
    return ["".join(re.findall(r"<t[^>]*>(.*?)</t>", si, re.S))
            for si in re.findall(r"<si>(.*?)</si>", raw.decode("utf-8"), re.S)]


def _unescape(s: str) -> str:
    return (s.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", '"')
            .replace("&apos;", "'").replace("&amp;", "&"))


def _escape(s: str) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def read_headers(parts: dict, sheet_xml: bytes, shared) -> dict:
    """``{header text: column letter}`` of the template's header row."""
    text = sheet_xml.decode("utf-8")
    m = re.search(rf'<row[^>]*r="{HEADER_ROW}"[^>]*>(.*?)</row>', text, re.S)
    out = {}
    if not m:
        return out
    for ref, attrs, body in re.findall(r'<c r="([A-Z]+)\d+"([^>]*)>(.*?)</c>',
                                       m.group(1), re.S):
        v = re.search(r"<v>(.*?)</v>", body, re.S)
        if v is not None and 't="s"' in attrs:
            txt = shared[int(v.group(1))]
        elif v is not None:
            txt = v.group(1)
        else:
            inline = re.search(r"<is>.*?<t[^>]*>(.*?)</t>", body, re.S)
            txt = inline.group(1) if inline else ""
        txt = _unescape(txt).strip()
        if txt:
            out[txt] = ref
    return out


def _cell_xml(ref: str, value, style: str = "") -> str:
    """One cell: a number as a number, anything else as an inline string
    (so no entry has to be added to the workbook's shared strings)."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        v = float(value)
        text = str(int(v)) if v.is_integer() else repr(round(v, 6))
        return f'<c r="{ref}"{style}><v>{text}</v></c>'
    return (f'<c r="{ref}"{style} t="inlineStr"><is><t xml:space="preserve">'
            f'{_escape(value)}</t></is></c>')


def _write_rows(sheet_xml: bytes, cells: dict) -> bytes:
    """``cells``: {row number: {column letter: value}} into a sheet's XML,
    keeping every other cell, style and setting."""
    text = sheet_xml.decode("utf-8")
    rows = {}
    for m in re.finditer(r'<row[^>]*\br="(\d+)"[^>]*(?:/>|>.*?</row>)', text, re.S):
        rows[int(m.group(1))] = (m.start(), m.end(), m.group(0))
    pieces, last = [], 0
    for rn in sorted(cells):
        if rn not in rows:
            continue
        start, end, raw = rows[rn]
        head = re.match(r"<row[^>]*?(/?)>", raw).group(0)
        self_closing = head.endswith("/>")
        head_open = head[:-2] + ">" if self_closing else head
        body = "" if self_closing else raw[len(head):-len("</row>")]
        have = {}
        for cm in re.finditer(r'<c r="([A-Z]+)\d+"([^>]*)(?:/>|>.*?</c>)',
                              body, re.S):
            have[cm.group(1)] = (cm.group(0), cm.group(2))
        for letter, value in cells[rn].items():
            old = have.get(letter)
            sm = re.search(r'\ss="\d+"', old[1]) if old else None
            style = sm.group(0) if sm else ""
            have[letter] = (_cell_xml(f"{letter}{rn}", value, style), style)
        ordered = "".join(have[k][0] for k in sorted(have, key=_col_index))
        pieces.append(text[last:start])
        pieces.append(head_open + ordered + "</row>")
        last = end
    pieces.append(text[last:])
    out = "".join(pieces)
    # rows past the template's own range
    extra = [rn for rn in sorted(cells) if rn not in rows]
    if extra:
        add = []
        for rn in extra:
            cs = "".join(_cell_xml(f"{k}{rn}", v)
                         for k, v in sorted(cells[rn].items(), key=lambda kv:
                                            _col_index(kv[0])))
            add.append(f'<row r="{rn}">{cs}</row>')
        out = out.replace("</sheetData>", "".join(add) + "</sheetData>", 1)
    return out.encode("utf-8")


def last_filled_row(sheet_xml: bytes, letter: str) -> int:
    """Last row of a column that holds a value (so an export can append to
    a template that already has rows in it)."""
    text = sheet_xml.decode("utf-8")
    best = HEADER_ROW
    for m in re.finditer(rf'<c r="{letter}(\d+)"[^>]*>(.*?)</c>', text, re.S):
        if re.search(r"<v>|<is>", m.group(2)):
            best = max(best, int(m.group(1)))
    return best


def fill_template(template_path: str, out_path: str, sheets: dict,
                  append: bool = True) -> dict:
    """Write ``{sheet: (headers, rows)}`` into a copy of the template.

    Headers the template does not have (an extra PCL, another treatment)
    are added to the right of the sheet's last header, so the statistics
    program still finds every ``<indicator>_<treatment>_<PCL>`` column.
    """
    parts = repair_zip(template_path)
    shared = _shared_strings(parts)
    paths = _sheet_paths(parts)
    report = {"sheets": {}, "added_columns": []}
    for name, (needed, rows) in sheets.items():
        path = paths.get(name)
        if not path or path not in parts:
            report["sheets"][name] = {"error": "找不到這個分頁"}
            continue
        headers = read_headers(parts, parts[path], shared)
        used = {_col_index(v) for v in headers.values()}
        nxt = (max(used) + 1) if used else 0
        cells = {}
        new_cols = []
        for h in needed:
            if h not in headers:
                letter = _col_letter(nxt)
                headers[h] = letter
                cells.setdefault(HEADER_ROW, {})[letter] = h
                new_cols.append(f"{name}:{h}")
                nxt += 1
        key = headers.get("Animal_ID", "A")
        start = (last_filled_row(parts[path], key) + 1) if append \
            else FIRST_DATA_ROW
        start = max(start, FIRST_DATA_ROW)
        for i, row in enumerate(rows):
            rn = start + i
            for h, v in row.items():
                letter = headers.get(h)
                if letter is None or v in (None, ""):
                    continue
                cells.setdefault(rn, {})[letter] = v
        parts[path] = _write_rows(parts[path], cells)
        report["sheets"][name] = {"rows": len(rows), "first_row": start}
        report["added_columns"] += new_cols
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    report["path"] = out_path
    return report


# --------------------------------------------------------------------------- #
# Without a template file: the same sheets, written from scratch
# --------------------------------------------------------------------------- #
def write_plain(out_path: str, sheets: dict, mp: Mapping) -> dict:
    import openpyxl
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    treats = [mp.treatment.get(s, treatment_name(s)) for s in
              sorted(mp.treatment, key=lambda x: (x != "", x))]
    pcls = [au.fmt_num(p) for p in mp.pcls]
    plan = {
        DATA_SHEET: (DATA_FIXED,
                     [f"{ind}_{t}_{p}" for ind, _ in INDICATORS
                      for t in treats for p in pcls], DATA_TAIL),
        HET_SHEET: (HET_FIXED,
                    [f"{k}_{t}_{p}" for k in HET_KINDS for t in treats
                     for p in pcls], HET_TAIL),
    }
    for name, (fixed, mid, tail) in OTHER_SHEETS.items():
        plan[name] = (fixed, [f"{k}_{t}" for k in mid for t in treats], tail)
    report = {"sheets": {}, "added_columns": [], "path": out_path}
    for name, (fixed, mid, tail) in plan.items():
        ws = wb.create_sheet(name)
        needed, rows = sheets.get(name, ([], []))
        head = fixed + _dedup(list(mid) + list(needed)) + tail
        ws.cell(row=1, column=1, value="基本資料")
        for c, h in enumerate(head, start=1):
            cell = ws.cell(row=HEADER_ROW, column=c, value=h)
            cell.font = Font(bold=True)
            ws.column_dimensions[get_column_letter(c)].width = max(10, len(h) + 2)
        for r, row in enumerate(rows, start=FIRST_DATA_ROW):
            for h, v in row.items():
                if h in head and v not in (None, ""):
                    ws.cell(row=r, column=head.index(h) + 1, value=v)
        for key, opts in (("Diet", DIETS), ("Region", REGIONS), ("Sex", SEXES)):
            if key in head:
                letter = get_column_letter(head.index(key) + 1)
                dv = DataValidation(type="list",
                                    formula1='"' + ",".join(opts) + '"',
                                    allow_blank=True)
                ws.add_data_validation(dv)
                dv.add(f"{letter}{FIRST_DATA_ROW}:{letter}302")
        ws.freeze_panes = f"A{FIRST_DATA_ROW}"
        report["sheets"][name] = {"rows": len(rows), "first_row": FIRST_DATA_ROW}
    wb.save(out_path)
    return report


def export(summary_path: str, out_path: str, mp: Mapping | None = None,
           template_path: str | None = None, summary: Summary | None = None):
    """Summary workbook -> statistics template."""
    s = summary or read_summary(summary_path)
    mp = mp or default_mapping(s)
    sheets = build_rows(s, mp)
    if template_path and os.path.exists(template_path):
        rep = fill_template(template_path, out_path, sheets, append=mp.append)
        rep["template"] = template_path
    else:
        rep = write_plain(out_path, sheets, mp)
        rep["template"] = ""
    rep["mice"] = len(mp.mice)
    rep["rows"] = len(sheets.get(DATA_SHEET, ([], []))[1])
    return rep
