"""
pipeline.py -- high-level orchestration used by the GUI and CLI.

Ties together loading, preprocessing, beat detection and mapping for single
and dual (voltage + calcium) recordings, and handles CSV / image export.
For dual recordings the beats are detected once on a chosen reference
channel and re-used for both channels, because the two cameras are triggered
simultaneously and share the same pacing.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field, replace

import numpy as np

from . import analysis, calcium, apd
from . import omap2014 as o2014
from .preprocess import PreprocessOptions, Processed, preprocess
from .rsd_io import (Recording, load_recording, find_channel_pair,
                     guess_vm_ca)


@dataclass
class ChannelResult:
    role: str                       # "Vm" or "Ca"
    recording: Recording
    processed: Processed
    trace: np.ndarray               # amplitude-weighted global trace
    maps: analysis.MapResult | None = None
    params: analysis.TraceParams | None = None   # ensemble-beat parameters


@dataclass
class Session:
    channels: dict = field(default_factory=dict)   # role -> ChannelResult
    beats: np.ndarray = field(default_factory=lambda: np.array([], int))
    reference_role: str = ""
    cycle_length_ms: float = float("nan")
    opts: PreprocessOptions = field(default_factory=PreprocessOptions)
    # MiCAM Ultima 05: 0.35 x 0.35 mm per pixel with the optics described in
    # the methods.  There is no spatial calibration anywhere in the .rsh
    # header, so this cannot be read from the recording -- it is a property of
    # the lens and working distance, and every conduction velocity scales
    # linearly with it, which is why it is shown and editable in the interface
    # rather than left as an invisible default.
    pixel_size_mm: float = 0.35
    beat_index: int = 0
    # hand adjustments made on the Calcium / APD tabs, per role (see
    # set_manual_kinetics).  Kept on the session so that every page that
    # measures the same ROI waveform -- the tab, the ROI results, the Excel
    # summary -- uses them and reports the same numbers.
    kinetics_manual: dict = field(default_factory=dict)

    def roles(self):
        return list(self.channels.keys())


# --------------------------------------------------------------------------- #
def _opts_for(opts: PreprocessOptions, polarity, role) -> PreprocessOptions:
    """Copy the options, applying a per-channel polarity override if given."""
    if not polarity or role not in polarity or polarity[role] is None:
        return opts
    return replace(opts, force_invert=bool(polarity[role]))


def load_dual(rsh_path: str, opts: PreprocessOptions,
              auto_assign: bool = True,
              force_vm_letter: str | None = None,
              polarity: dict | None = None,
              progress=None) -> Session:
    """Load a simultaneous Vm+Ca pair from one camera's .rsh path.

    ``force_vm_letter`` ("A"/"B") overrides the automatic Vm/Ca assignment.
    ``polarity`` maps a role ("Vm"/"Ca") to True (invert), False (keep) or
    None (auto-detect).
    """
    def note(frac, msg):
        if progress is not None:
            progress(frac, msg)

    note(0.0, "reading camera A")
    rec1 = load_recording(rsh_path)
    partner = find_channel_pair(rsh_path)
    if partner is None:
        return load_single(rsh_path, opts, role="Vm", polarity=polarity,
                           progress=progress)

    note(0.04, "reading camera B")
    rec2 = load_recording(partner)
    # order by channel letter for determinism
    recs = {rec1.channel_letter: rec1, rec2.channel_letter: rec2}

    if force_vm_letter and force_vm_letter in recs:
        vm = recs[force_vm_letter]
        ca = recs["B" if force_vm_letter == "A" else "A"]
    elif auto_assign:
        vm, ca = guess_vm_ca(rec1, rec2)
    else:
        vm, ca = rec1, rec2

    session = Session(opts=opts)
    # preprocessing dominates the load, so it owns most of the progress span
    spans = {"Vm": (0.08, 0.53), "Ca": (0.53, 0.98)}
    for role, rec in (("Vm", vm), ("Ca", ca)):
        lo, hi = spans[role]

        def sub(frac, msg, lo=lo, hi=hi, role=role):
            note(lo + (hi - lo) * frac, f"{role}: {msg}")

        proc = preprocess(rec, _opts_for(opts, polarity, role), progress=sub)
        tr = analysis.global_trace(proc, hot_fraction=0.2)
        session.channels[role] = ChannelResult(role=role, recording=rec,
                                                processed=proc, trace=tr)
    note(1.0, "ready")
    return session


def load_single(rsh_path: str, opts: PreprocessOptions,
                role: str = "Vm", polarity: dict | None = None,
                progress=None) -> Session:
    rec = load_recording(rsh_path)
    proc = preprocess(rec, _opts_for(opts, polarity, role), progress=progress)
    tr = analysis.global_trace(proc, hot_fraction=0.2)
    session = Session(opts=opts)
    session.channels[role] = ChannelResult(role=role, recording=rec,
                                            processed=proc, trace=tr)
    return session


# --------------------------------------------------------------------------- #
def _rhythm_score(peaks: np.ndarray) -> float:
    """Coefficient of variation of the beat intervals (lower = more regular)."""
    if len(peaks) < 3:
        return np.inf
    d = np.diff(peaks).astype(float)
    m = d.mean()
    return float(d.std() / m) if m > 0 else np.inf


def detect_session_beats(session: Session, reference_role: str,
                         min_cycle_ms: float = 80.0,
                         prominence_frac: float = 0.2,
                         adaptive: bool = True) -> Session:
    """Find the paced beats, re-used for every channel.

    Averaging a channel over many pixels can smear the transient and lower
    its prominence, so when ``adaptive`` is set the threshold is relaxed step
    by step -- and, failing that, the other channel is tried -- until a run of
    beats with a regular cycle length is found.
    """
    if reference_role not in session.channels:
        reference_role = session.roles()[0]

    roles = [reference_role] + [r for r in session.roles()
                                if r != reference_role]
    if not adaptive:
        roles = [reference_role]
        proms = [prominence_frac]
    else:
        proms = [p for p in (prominence_frac, 0.15, 0.10, 0.07, 0.05)
                 if p <= prominence_frac or p < 0.2]
        seen = set()
        proms = [p for p in proms if not (p in seen or seen.add(p))]

    best = (np.array([], int), reference_role, np.inf)
    for role in roles:
        ch = session.channels[role]
        for prom in proms:
            peaks = analysis.detect_beats(ch.trace, ch.processed.fps,
                                          min_cycle_ms=min_cycle_ms,
                                          prominence_frac=prom)
            score = _rhythm_score(peaks)
            if len(peaks) >= 3 and score < 0.25:
                best = (peaks, role, score)
                break
            if len(peaks) >= 3 and score < best[2]:
                best = (peaks, role, score)
        if len(best[0]) >= 3 and best[2] < 0.25:
            break

    peaks, role, _ = best
    session.beats = peaks
    session.reference_role = role
    if len(peaks) > 1:
        fi = session.channels[role].processed.frame_interval_ms
        session.cycle_length_ms = float(np.median(np.diff(peaks)) * fi)
    if len(peaks):
        session.beat_index = int(peaks[len(peaks) // 2])
    return session


def compute_session_maps(session: Session, beat_frame: int | None = None,
                         pre_ms: float = 40.0, post_ms: float | None = None,
                         levels=(50, 80, 90),
                         compute_tau: bool = True) -> Session:
    if beat_frame is None:
        beat_frame = session.beat_index
    if post_ms is None:
        cl = session.cycle_length_ms
        post_ms = (cl * 0.95) if np.isfinite(cl) else 300.0
    session.beat_index = int(beat_frame)
    cl = session.cycle_length_ms
    search = cl * 0.4 if np.isfinite(cl) else 50.0
    for role, ch in session.channels.items():
        # the beat marker comes from the reference channel; snap it onto this
        # channel's own peak so the window sits on the intended beat
        frame = int(analysis.refine_beats(ch.trace, [beat_frame],
                                          ch.processed.fps,
                                          search_ms=search)[0])
        # follow repolarisation up to the next beat, so APDs are filled in
        # even where the trace has not returned to 80 % within post_ms
        search_ms = (cl * 0.98 if np.isfinite(cl) else post_ms)
        ch.maps = analysis.compute_maps(ch.processed, frame,
                                        pre_ms=pre_ms, post_ms=post_ms,
                                        levels=levels, compute_tau=compute_tau,
                                        post_search_ms=search_ms,
                                        cycle_length_ms=(cl if np.isfinite(cl)
                                                         else None),
                                        duration_start=analysis
                                        .duration_start_for(role),
                                        baseline_offset=baseline_offset(
                                            session, role))
        # Representative single-value parameters are taken from the MEDIAN of
        # the per-pixel maps -- far more robust than fitting one global trace,
        # especially on a channel where motion artefact dominates the mean.
        ch.params = _params_from_maps(ch.maps, levels)
    return session


def _params_from_maps(mr, levels) -> analysis.TraceParams:
    p = analysis.TraceParams()
    act = analysis.map_stats(mr.activation)
    if act["n"]:
        p.activation_ms = act["median"]
    for lvl in levels:
        if lvl in mr.apd:
            s = analysis.map_stats(mr.apd[lvl])
            if s["n"]:
                setattr(p, f"apd{lvl}_ms", s["median"])
    if mr.tau is not None:
        s = analysis.map_stats(mr.tau)
        if s["n"]:
            p.tau_ms = s["median"]
    if mr.amplitude is not None:
        s = analysis.map_stats(mr.amplitude)
        if s["n"]:
            p.amplitude = s["median"]
    if mr.ttp is not None:
        s = analysis.map_stats(mr.ttp)
        if s["n"]:
            p.time_to_peak_ms = s["median"]
    return p


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def summary_rows(session: Session, levels=(50, 80, 90)) -> list[dict]:
    rows = []
    for role, ch in session.channels.items():
        if ch.maps is None:
            continue
        base = {
            "channel": role,
            "file": ch.recording.name,
            "cycle_length_ms": round(session.cycle_length_ms, 2),
            "n_beats": int(len(session.beats)),
        }
        act = analysis.map_stats(ch.maps.activation)
        base["activation_spread_ms"] = round(act["max"] - act["min"], 2) \
            if act["n"] else float("nan")
        for lvl in levels:
            if lvl in ch.maps.apd:
                s = analysis.map_stats(ch.maps.apd[lvl])
                key = "CaTD" if role == "Ca" else "APD"
                base[f"{key}{lvl}_mean_ms"] = round(s["mean"], 2)
                base[f"{key}{lvl}_std_ms"] = round(s["std"], 2)
        if ch.maps.tau is not None:
            s = analysis.map_stats(ch.maps.tau)
            base["tau_mean_ms"] = round(s["mean"], 2)
            base["tau_std_ms"] = round(s["std"], 2)
        amp = analysis.map_stats(ch.maps.amplitude)
        base["amplitude_mean"] = round(amp["mean"], 4)
        rows.append(base)
    return rows


def export_csv(session: Session, path: str, levels=(50, 80, 90)) -> str:
    rows = summary_rows(session, levels)
    if not rows:
        raise ValueError("Nothing to export -- compute maps first.")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


def export_pixelwise_csv(session: Session, role: str, path: str,
                         levels=(50, 80, 90)) -> str:
    """Write every tissue pixel's parameters for one channel."""
    ch = session.channels[role]
    mr = ch.maps
    if mr is None:
        raise ValueError("Compute maps first.")
    ys, xs = np.where(mr.mask)
    cols = ["y", "x", "activation_ms", "amplitude", "ttp_ms"]
    for lvl in levels:
        cols.append(f"dur{lvl}_ms")
    if mr.tau is not None:
        cols.append("tau_ms")
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(cols)
        for y, x in zip(ys, xs):
            row = [int(y), int(x),
                   _f(mr.activation[y, x]),
                   _f(mr.amplitude[y, x]),
                   _f(mr.ttp[y, x])]
            for lvl in levels:
                row.append(_f(mr.apd[lvl][y, x]) if lvl in mr.apd else "")
            if mr.tau is not None:
                row.append(_f(mr.tau[y, x]))
            writer.writerow(row)
    return path


def _f(v):
    return "" if v is None or not np.isfinite(v) else round(float(v), 3)


# --------------------------------------------------------------------------- #
# Region-of-interest analysis
# --------------------------------------------------------------------------- #
def _foot_lead_ms(trace, peaks, cl_ms, dt, margin_frac=0.05):
    """How long before its peak a beat's diastolic minimum sits.

    The lead the analysis window needs cannot be a fixed number: a calcium
    upstroke measured over a whole ROI takes far longer than a voltage one
    (regions activate at different times and the indicator is slow), so a
    25 ms lead cuts the foot off and t0 / TTP / rise time are then measured
    from the window edge instead of from the real start of the transient.

    Measuring it instead: for each beat, the minimum in the cycle before the
    peak is the diastolic level from which that beat departed.  The median
    offset across beats, plus a small margin, is the lead the window needs.
    Returns ``None`` when it cannot be measured.
    """
    trace = np.asarray(trace, float)
    peaks = np.asarray(peaks, int)
    if peaks.size == 0 or not np.isfinite(cl_ms) or cl_ms <= 0:
        return None
    span = max(3, int(round(cl_ms * 0.85 / dt)))
    offs = []
    for pk in peaks:
        a = max(0, int(pk) - span)
        if int(pk) - a < 3:
            continue
        offs.append((int(pk) - (a + int(np.argmin(trace[a:int(pk)])))) * dt)
    if not offs:
        return None
    return float(np.median(offs)) + margin_frac * cl_ms


def roi_ensemble_transient(session: Session, role: str,
                           roi_mask: np.ndarray | None = None,
                           t_start_ms: float | None = None,
                           t_end_ms: float | None = None):
    """ROI-averaged transient for one channel, ready for kinetic analysis.

    Shared by the calcium and the action-potential tabs.  Returns
    ``(time_ms, trace, baseline, info)``; ``info`` says which beats were used.
    The trace is the ROI mean ensemble-averaged over the chosen beats (or a
    single hand-bracketed beat) and trimmed to one cycle.
    """
    ch = session.channels[role]
    proc = ch.processed
    dt = proc.frame_interval_ms
    m = proc.mask if roi_mask is None else (roi_mask & proc.mask)
    # ``align_ms`` is where inside the returned window the analysed beat's
    # peak sits; the kinetics code needs it to tell this beat from a
    # neighbour that the window happens to touch.
    info = {"n_beats": 0, "single": False, "beat_ms": None, "align_ms": None}
    if not m.any():
        return None, None, np.nan, info

    roi_trace = proc.dff[:, m].mean(axis=1)
    cl = session.cycle_length_ms
    beats = np.asarray(session.beats, dtype=int)
    avg = None
    # When this ROI beats faster than the session's beat detection says
    # (missed reference beats, or a region on its own rhythm), use the ROI's
    # own beats and cycle length: a window sized from the session cycle
    # length would hold several transients, and the foot, peak and APD could
    # each be found on a different one.
    local_pk, cl_local = analysis.local_rhythm(roi_trace, proc.fps, cl)
    if local_pk is None:
        # A noisy channel (calcium) may hide a rhythm the other camera, which
        # records the same tissue at the same instants, shows clearly: take
        # the rhythm from that channel's ROI and re-pick the peaks on this one.
        for other, och in session.channels.items():
            if other == role:
                continue
            op = och.processed
            om = op.mask if roi_mask is None else (roi_mask & op.mask)
            if not om.any() or op.dff.shape[0] != proc.dff.shape[0]:
                continue
            o_pk, o_cl = analysis.local_rhythm(
                op.dff[:, om].mean(axis=1), op.fps, cl)
            if o_pk is not None:
                local_pk = analysis.refine_beats(roi_trace, o_pk, proc.fps,
                                                 search_ms=o_cl * 0.4)
                cl_local = o_cl
                break
    if local_pk is not None:
        beats, cl = local_pk, cl_local
        info["local_rhythm_ms"] = round(float(cl_local), 1)

    if len(beats) >= 1 and np.isfinite(cl):
        beats = analysis.refine_beats(roi_trace, beats, proc.fps,
                                      search_ms=cl * 0.4)
        ranged = t_start_ms is not None and t_end_ms is not None
        if ranged:
            times = beats * dt
            use = beats[(times >= t_start_ms) & (times <= t_end_ms)]
        else:
            use = beats[1:-1] if len(beats) >= 3 else beats
        # The window has to hold the whole transient *and* stop short of the
        # next beat.  The old fixed 25 ms lead cut the foot off the calcium
        # upstroke, and 25 + 0.92*CL is longer than the cycle, so the next
        # beat's foot was dragged in and the peak search could land on that
        # truncated rising edge.  The lead is now measured from the signal
        # and the total kept just under one cycle.
        # measured over *all* beats, never just the one being analysed: a
        # single beat's minimum can sit anywhere in the preceding diastole,
        # and a lead taken from it would leave no room for the decay.  The
        # median across beats also keeps a hand-bracketed beat's window the
        # same size as the ensemble one, so the two are comparable.
        lead = _foot_lead_ms(roi_trace, beats, cl, dt)
        if lead is None:
            lead = cl * 0.35
        pre_ms = float(np.clip(lead, 25.0, cl * 0.6))
        post_ms = max(cl * 0.4, cl * 0.97 - pre_ms)

        # a hand-drawn range whose refined peak sits just outside it: find the
        # peak inside the range rather than dropping to the whole recording
        if ranged and len(use) == 0:
            lo = max(0, int(round(t_start_ms / dt)))
            hi = min(len(roi_trace) - 1, int(round(t_end_ms / dt)))
            if hi - lo >= 3:
                use = np.array([lo + int(np.argmax(roi_trace[lo:hi + 1]))],
                               int)

        if len(use) >= 2:
            # Line the beats up on their upstrokes, not on their maxima: a
            # notched AP or a broad Ca plateau peaks on different humps from
            # beat to beat, and peak-aligned beats are then shifted against
            # each other by tens of ms (smeared upstroke, too little
            # amplitude, wrong durations).  The window is placed relative to
            # the upstroke too -- the lead from the diastolic minimum to the
            # upstroke, measured over all beats -- so as much of the cycle as
            # possible is left for repolarisation / decay.
            look = cl * 0.4
            ups_all = analysis.upstrokes(roi_trace, beats, proc.fps, look)
            ups = analysis.upstrokes(roi_trace, use, proc.fps, look)
            lead_u = _foot_lead_ms(roi_trace, ups_all, cl, dt)
            pre_u = float(np.clip(lead_u if lead_u is not None
                                  else cl * 0.25, 10.0, cl * 0.6))
            post_u = max(cl * 0.4, cl * 0.97 - pre_u)
            _, avg = analysis.ensemble_beat(roi_trace, ups, pre_u, post_u,
                                            proc.fps)
            peak_off = float(np.median(use - ups)) * dt
            info.update(n_beats=int(len(use)), single=False,
                        align_ms=pre_u + peak_off)
        if avg is None and len(use) >= 1 and ranged:
            # A single hand-bracketed beat is measured over exactly the range
            # the user drew -- nothing outside it -- so no neighbouring
            # transient can enter the window, whatever the detected cycle
            # length is.  The analysed peak is the highest point in the range.
            lo = max(0, int(round(t_start_ms / dt)))
            hi = min(len(roi_trace) - 1, int(round(t_end_ms / dt)))
            if hi - lo >= 5:
                pk = lo + int(np.argmax(roi_trace[lo:hi + 1]))
                avg = roi_trace[lo:hi + 1]
                info.update(n_beats=1, single=True, beat_ms=float(pk * dt),
                            align_ms=float((pk - lo) * dt), drawn=True,
                            window_ms=(float(lo * dt), float(hi * dt)))
        if avg is None and len(use) >= 1:
            pk = int(use[0])
            pre = int(round(pre_ms * proc.fps / 1000.0))
            post = int(round(post_ms * proc.fps / 1000.0))
            lo, hi = max(0, pk - pre), min(len(roi_trace), pk + post)
            avg = roi_trace[lo:hi]
            # clipped at the recording start the peak is nearer the window
            # start than pre_ms, so report where it actually landed
            info.update(n_beats=1, single=True, beat_ms=float(pk * dt),
                        align_ms=float((pk - lo) * dt))

    if avg is None:
        span = int(round(cl * 1.2 / dt)) if np.isfinite(cl) else len(roi_trace)
        avg = roi_trace[:min(len(roi_trace), span)]
        info.update(n_beats=0, single=False)

    t = np.arange(len(avg)) * dt
    # Resting level of *this* beat, read from the analysed window rather than
    # from the whole recording.  A whole-recording percentile sits below the
    # local diastolic floor as soon as the baseline drifts, which puts the
    # 5%-of-amplitude foot level under the trace (t0 is never crossed, so it
    # collapses onto the window start) and drops the CaD80/90 targets below
    # anything the window contains.
    base = float(np.percentile(avg, 5))
    return t, avg, base, info


def _omap2014_on_trace(session, role, roi_mask, avg, info, t_start_ms,
                       t_end_ms, levels):
    """OMAP2014-compatible durations for the Calcium / APD tabs.

    A hand-bracketed single beat is measured on the ROI mean over exactly the
    drawn range (OMAP2014 is window-dependent, so the window must be the one
    the user drew); otherwise on the ensemble-averaged cycle.
    """
    proc = session.channels[role].processed
    dt = proc.frame_interval_ms
    trace = avg
    if info.get("single") and t_start_ms is not None and t_end_ms is not None:
        m = proc.mask if roi_mask is None else (roi_mask & proc.mask)
        a = max(0, int(round(t_start_ms / dt)))
        b = min(proc.dff.shape[0] - 1, int(round(t_end_ms / dt)))
        if b - a >= 5 and m.any():
            trace = proc.dff[a:b + 1][:, m].mean(axis=1)
    od = o2014.durations(np.asarray(trace, float), levels, dt)
    return {lv: float(v[0]) for lv, v in od.items()}


def ap_transient(session: Session, role: str = "Vm",
                 roi_mask: np.ndarray | None = None,
                 levels=(30, 50, 80, 90),
                 t_start_ms: float | None = None,
                 t_end_ms: float | None = None,
                 baseline: float | None = None,
                 manual: dict | None = None):
    """Ensemble-averaged action potential for a ROI and its kinetics.

    Returns ``(time_ms, trace, APParams, info)``.
    """
    proc = session.channels[role].processed
    t, avg, base, info = roi_ensemble_transient(
        session, role, roi_mask, t_start_ms, t_end_ms)
    if avg is None:
        return None, None, apd.APParams(), info
    # ``baseline``/``manual``: hand-set baseline and landmarks from the APD
    # tab; None = automatic (local diastolic level, analysis.diastolic_level)
    params = apd.analyse_ap(avg, proc.fps, baseline=baseline, levels=levels,
                            peak_hint_ms=info.get("align_ms"), manual=manual,
                            cycle_length_ms=session.cycle_length_ms)
    params.omap2014 = _omap2014_on_trace(session, role, roi_mask, avg, info,
                                         t_start_ms, t_end_ms, levels)
    return t, avg, params, info


def export_ap(params, path: str, levels=(30, 50, 80, 90)) -> str:
    """Write the action-potential parameter table to CSV or XLSX."""
    rows = apd.params_table(params, levels)
    if path.lower().endswith(".xlsx"):
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill
        except ImportError as exc:                    # pragma: no cover
            raise ImportError("Excel export needs 'openpyxl'.") from exc
        wb = Workbook()
        ws = wb.active
        ws.title = "AP kinetics"
        head = ["Parameter", "Value", "Unit", "Note", "Source"]
        ws.append(head)
        for c in range(1, len(head) + 1):
            ws.cell(row=1, column=c).font = Font(bold=True)
            ws.cell(row=1, column=c).fill = PatternFill("solid",
                                                        fgColor="DDE7F0")
        for row in rows:
            ws.append(list(row))
        # a hand-adjusted row is highlighted, not merely annotated: the note
        # is easy to scroll past, the colour is not
        for r, row in enumerate(rows, start=2):
            if row[-1]:
                for c in range(1, len(head) + 1):
                    ws.cell(row=r, column=c).fill = PatternFill(
                        "solid", fgColor="FFF2CC")
        for col, w in zip("ABCDE", (28, 12, 14, 44, 22)):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "A2"
        wb.save(path)
    else:
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["Parameter", "Value", "Unit", "Note", "Source"])
            for r in rows:
                wr.writerow(r)
    return path


def calcium_transient(session: Session, role: str = "Ca",
                      roi_mask: np.ndarray | None = None,
                      levels=(30, 50, 80, 90),
                      t_start_ms: float | None = None,
                      t_end_ms: float | None = None,
                      baseline: float | None = None,
                      manual: dict | None = None):
    """Calcium transient for a ROI and its kinetics.

    The transient analysed is the ROI mean (whole tissue if ``roi_mask`` is
    None) **ensemble-averaged over the beats**, aligned on each beat's upstroke, so
    the derivative and exponential fits work on a low-noise waveform.

    By default every detected beat is used except the first and last (they can
    be truncated at the recording edges).  ``t_start_ms``/``t_end_ms`` restrict
    the average to the beats whose peak falls in that range -- draw a sampling
    range to pick steady-state beats, or bracket one beat to analyse it alone.

    Returns ``(time_ms, trace, CaParams, info)`` where ``info`` reports which
    beats were used.
    """
    proc = session.channels[role].processed
    t, avg, base, info = roi_ensemble_transient(
        session, role, roi_mask, t_start_ms, t_end_ms)
    if avg is None:
        return None, None, calcium.CaParams(), info
    # ``baseline``/``manual``: hand-set baseline and landmarks from the
    # Calcium tab; None = automatic (local diastolic level)
    params = calcium.analyse_ca_transient(
        avg, proc.fps, baseline=baseline, levels=levels,
        peak_hint_ms=info.get("align_ms"), manual=manual,
        cycle_length_ms=session.cycle_length_ms)
    params.omap2014 = _omap2014_on_trace(session, role, roi_mask, avg, info,
                                         t_start_ms, t_end_ms, levels)
    return t, avg, params, info


def export_calcium(params, path: str, levels=(30, 50, 80, 90)) -> str:
    """Write the calcium-transient parameter table to CSV or XLSX."""
    rows = calcium.params_table(params, levels)
    if path.lower().endswith(".xlsx"):
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill
        except ImportError as exc:                    # pragma: no cover
            raise ImportError("Excel export needs 'openpyxl'.") from exc
        wb = Workbook()
        ws = wb.active
        ws.title = "Calcium kinetics"
        head = ["Parameter", "Value", "Unit", "Physiological inference",
                "Source"]
        ws.append(head)
        for c in range(1, len(head) + 1):
            ws.cell(row=1, column=c).font = Font(bold=True)
            ws.cell(row=1, column=c).fill = PatternFill("solid",
                                                        fgColor="DDE7F0")
        for row in rows:
            ws.append(list(row))
        for r, row in enumerate(rows, start=2):
            if row[-1]:                      # rests on a hand-placed landmark
                for c in range(1, len(head) + 1):
                    ws.cell(row=r, column=c).fill = PatternFill(
                        "solid", fgColor="FFF2CC")
        for col, w in zip("ABCDE", (24, 12, 10, 40, 22)):
            ws.column_dimensions[col].width = w
        ws.freeze_panes = "A2"
        wb.save(path)
    else:
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["Parameter", "Value", "Unit",
                         "Physiological inference", "Source"])
            for r in rows:
                wr.writerow(r)
    return path


# --------------------------------------------------------------------------- #
# One measurement for every page
#
# The Calcium tab, the APD tab, the ROI results dialog and the ROI Excel
# summary all report the kinetics of "the ROI waveform": the ROI mean,
# ensemble-averaged over the beats in that channel's range.  They all call
# kinetics() below, which looks up the hand adjustments stored on the session,
# so the same ROI + range gives the same CaTD / APD wherever it is shown.
# --------------------------------------------------------------------------- #
def roi_key(roi_mask) -> str:
    """Short fingerprint of a ROI (``None`` = whole tissue)."""
    if roi_mask is None:
        return "tissue"
    import hashlib
    m = np.ascontiguousarray(np.asarray(roi_mask, bool))
    return hashlib.sha1(m.tobytes() + str(m.shape).encode()).hexdigest()[:12]


def _range_key(t0, t1):
    if t0 is None or t1 is None:
        return None
    return (round(float(t0), 1), round(float(t1), 1))


def manual_kinetics(session: Session, role: str, roi_mask=None,
                    t_start_ms=None, t_end_ms=None):
    """``(baseline, marks)`` set by hand for this role, ROI and range, or
    ``(None, None)`` when nothing was adjusted for exactly this waveform."""
    st = (getattr(session, "kinetics_manual", None) or {}).get(role)
    if not st or st.get("roi") != roi_key(roi_mask) or \
            st.get("range") != _range_key(t_start_ms, t_end_ms):
        return None, None
    return st.get("baseline"), (dict(st["marks"]) if st.get("marks")
                                else None)


def baseline_offset(session: Session, role: str) -> float:
    """A hand-set baseline as a fraction of the amplitude above the automatic
    one ((manual - auto) / (peak - auto)); 0 when the baseline is automatic.
    This is what carries the adjustment over to the per-pixel maps, whose
    pixels each have their own automatic baseline."""
    st = (getattr(session, "kinetics_manual", None) or {}).get(role) or {}
    v = st.get("offset")
    return float(v) if v is not None and np.isfinite(v) else 0.0


def set_manual_kinetics(session: Session, role: str, roi_mask=None,
                        t_start_ms=None, t_end_ms=None, baseline=None,
                        marks=None, params=None) -> None:
    """Store the Calcium / APD tab's hand adjustments for ``role``.

    ``baseline`` None = automatic; ``marks`` = ``{landmark: time_ms}``;
    ``params`` = the automatic result for the same waveform, used to express
    the baseline as an offset for the maps.  With nothing set, the entry is
    removed."""
    marks = {k: float(v) for k, v in (marks or {}).items()}
    if getattr(session, "kinetics_manual", None) is None:
        session.kinetics_manual = {}
    if baseline is None and not marks:
        session.kinetics_manual.pop(role, None)
        return
    off = None
    if baseline is not None and params is not None:
        auto = getattr(params, "baseline_auto", np.nan)
        peak = getattr(params, "peak_value", np.nan)
        if np.isfinite(auto) and np.isfinite(peak) and peak - auto > 1e-12:
            off = (float(baseline) - auto) / (peak - auto)
    session.kinetics_manual[role] = {
        "roi": roi_key(roi_mask), "range": _range_key(t_start_ms, t_end_ms),
        "baseline": None if baseline is None else float(baseline),
        "marks": marks, "offset": off}


def kinetics(session: Session, role: str, roi_mask=None,
             t_start_ms=None, t_end_ms=None, levels=(30, 50, 80, 90),
             baseline="session", manual="session"):
    """Kinetics of the ROI waveform of ``role`` -- the single function behind
    every page.  ``baseline`` / ``manual`` default to what is stored on the
    session for this ROI and range; pass None for the automatic result.

    Returns ``(time_ms, trace, params, info)`` (CaParams for a calcium role,
    APParams otherwise)."""
    b, m = manual_kinetics(session, role, roi_mask, t_start_ms, t_end_ms)
    if isinstance(baseline, str):
        baseline = b
    if isinstance(manual, str):
        manual = m
    fn = calcium_transient if is_calcium_role(role) else ap_transient
    return fn(session, role, roi_mask=roi_mask, levels=levels,
              t_start_ms=t_start_ms, t_end_ms=t_end_ms,
              baseline=baseline, manual=manual)


def is_calcium_role(role: str) -> bool:
    return str(role).lower().startswith("ca")


def roi_analysis(session: Session, roi_mask: np.ndarray,
                 t_start_ms: float | None = None,
                 t_end_ms: float | None = None,
                 levels=(50, 80, 90), progress=None,
                 ranges: dict | None = None,
                 omap2014_rules: bool = False) -> dict:
    """Regional APD / CaTD for every channel inside ``roi_mask``.

    The ROI is shared by all channels.  ``ranges`` may give each channel its
    own sampling window (``{"Vm": (t0, t1), "Ca": (t0, t1)}``), which matters
    because the calcium transient lags the action potential -- bracketing one
    beat on screen gives different start/end times for the two channels.
    A role missing from ``ranges`` falls back to ``t_start_ms``/``t_end_ms``.

    ``omap2014_rules=True``: OMAP2014's point set and durations with no
    plausibility checks (see analysis.roi_statistics) -- every channel uses
    exactly the ROI's pixels and the same beats, so the point counts match.

    Returns ``{role: analysis.RoiResult}``.
    """
    out = {}
    roles = list(session.channels.keys())
    for i, role in enumerate(roles):
        ch = session.channels[role]
        rng = (ranges or {}).get(role)
        t0, t1 = rng if rng else (t_start_ms, t_end_ms)

        def sub(frac, msg, i=i):
            if progress is not None:
                progress((i + frac) / len(roles), msg)

        res = analysis.roi_statistics(
            ch.processed, roi_mask, session.beats,
            t_start_ms=t0, t_end_ms=t1,
            levels=levels, role=role, progress=sub,
            baseline_offset=baseline_offset(session, role),
            omap2014_rules=omap2014_rules)
        # the ROI waveform: exactly what the Calcium / APD tab measures for
        # this ROI and range, hand adjustments included
        lv = tuple(sorted(set((30, 50, 80, 90)) | set(levels)))
        _, _, wp, winfo = kinetics(session, role, roi_mask, t0, t1, levels=lv)
        res.waveform = wp
        res.waveform_info = winfo
        res.baseline_offset = baseline_offset(session, role)
        out[role] = res
    return out


def combined_points_table(roi_results: dict, levels=(50, 80, 90)):
    """Merge every channel's per-point measurements into one table.

    Returns ``(columns, row_iterator, n_rows)``.  One row per pixel per beat,
    with the voltage and calcium columns side by side so APD and CaTD for the
    same point can be compared directly.

    The channels are matched by beat number and by pixel coordinate: their
    tissue masks can differ slightly, so the union of pixels is used and a
    channel that has no data for a point leaves those cells blank.
    """
    roles = [r for r in ("Vm", "Ca") if r in roi_results]
    roles += [r for r in roi_results if r not in roles]
    if not roles:
        return [], iter(()), 0

    shape = next((roi_results[r].shape for r in roles
                  if roi_results[r].shape), None)
    if shape is None:
        return [], iter(()), 0
    h, w = shape

    # per-channel lookup from (y, x) to its column position
    index = {}
    present = np.zeros((h, w), bool)
    for role in roles:
        res = roi_results[role]
        idx = np.full((h, w), -1, int)
        if res.pixels:
            ys, xs = res.pixels["y"], res.pixels["x"]
            idx[ys, xs] = np.arange(len(ys))
            present[ys, xs] = True
        index[role] = idx

    uy, ux = np.where(present)
    n_px = len(uy)
    n_beats = max((len(roi_results[r].beat_times_ms) for r in roles),
                  default=0)
    if n_px == 0 or n_beats == 0:
        return [], iter(()), 0

    params = ["tau_ms", "amplitude", "activation_ms", "time_to_peak_ms",
              "dvdt_max_pct_per_ms"]
    cols = ["beat_no", "beat_ms", "y", "x"]
    spec = []                      # (role, source_key, column_name)
    for role in roles:
        lab = "CaTD" if role == "Ca" else "APD"
        for lvl in levels:
            key = f"{lab}{lvl}"
            if key in roi_results[role].raw:
                cols.append(key)
                spec.append((role, key, key))
    # OMAP2014-compatible values (see omap2014.py) after the V3 ones
    for role in roles:
        lab = "CaTD" if role == "Ca" else "APD"
        for lvl in levels:
            key = f"{lab}{lvl}{o2014.SUFFIX}"
            if key in roi_results[role].raw:
                cols.append(key)
                spec.append((role, key, key))
    for role in roles:
        for p in params:
            if p in roi_results[role].raw:
                cols.append(f"{role}_{p}")
                spec.append((role, p, f"{role}_{p}"))

    ref_times = next((roi_results[r].ref_beat_times_ms for r in roles
                      if len(roi_results[r].ref_beat_times_ms)), None)

    def rows():
        take = {role: index[role][uy, ux] for role in roles}
        for b in range(n_beats):
            block = np.empty((n_px, len(spec)), dtype=object)
            for j, (role, key, _) in enumerate(spec):
                res = roi_results[role]
                arr = res.raw.get(key)
                col = np.full(n_px, np.nan)
                if arr is not None and b < arr.shape[0]:
                    pos = take[role]
                    ok = pos >= 0
                    col[ok] = arr[b][pos[ok]]
                col = np.round(col.astype(np.float64), 3)
                oc = col.astype(object)
                oc[~np.isfinite(col)] = None
                block[:, j] = oc
            t = (round(float(ref_times[b]), 1)
                 if ref_times is not None and b < len(ref_times) else "")
            head = np.empty((n_px, 4), dtype=object)
            head[:, 0] = b + 1
            head[:, 1] = t
            head[:, 2] = uy
            head[:, 3] = ux
            for row in np.hstack([head, block]).tolist():
                yield row

    return cols, rows(), n_px * n_beats


def coverage_report(roi_results: dict, levels=(50, 80, 90)) -> dict:
    """How many of the requested measurements actually succeeded.

    A duration is undefined when the analysis window does not contain the
    whole transient, so a low fill rate almost always means the sampling
    range was too short (or started after the foot of the upstroke).  The
    numbers are reported so the user is told this rather than left with a
    column of blanks.
    """
    out = {"per_level": {}, "worst": 1.0, "messages": [], "rejected": {}}
    for role, res in roi_results.items():
        lab = "CaTD" if role == "Ca" else "APD"
        for lvl in levels:
            key = f"{lab}{lvl}"
            arr = res.raw.get(key)
            if arr is None or arr.size == 0:
                continue
            frac = float(np.isfinite(arr).sum()) / arr.size
            out["per_level"][f"{role} {key}"] = frac
            out["worst"] = min(out["worst"], frac)
            # points blanked by the cycle-length guard are a different problem
            # from points the window was too short for, and have a different
            # remedy, so they are counted and reported separately
            n_over = int(res.flags.get(key, {}).get("n_over_cl", 0))
            if n_over:
                out["rejected"][f"{role} {key}"] = n_over / arr.size

    span = 0.0
    for res in roi_results.values():
        span = max(span, res.t_end_ms - res.t_start_ms)
    cl = max((r.cycle_length_ms for r in roi_results.values()
              if np.isfinite(r.cycle_length_ms)), default=float("nan"))

    thin = {k: v for k, v in out["per_level"].items() if v < 0.9}
    if thin:
        worst_name = min(thin, key=thin.get)
        out["messages"].append(
            f"{worst_name} could only be measured for "
            f"{thin[worst_name]*100:.0f} % of the points.")
        out["messages"].append(
            "A duration is left blank when the trace does not complete that "
            "much repolarisation inside the selected range.")
        hint = ("Extend the sampling range so it starts just before the foot "
                "of the upstroke and runs to just before the next one")
        detail = f"the range is currently {span:.0f} ms wide"
        if np.isfinite(cl):
            detail += f"; one cycle here is {cl:.0f} ms"
        out["messages"].append(f"{hint} — {detail}.")

    if out["rejected"]:
        worst = max(out["rejected"], key=out["rejected"].get)
        out["messages"].append(
            f"{worst}: {out['rejected'][worst]*100:.0f} % of the points gave a "
            f"duration longer than {analysis.DUR_CL_FRAC:.0%} of the cycle and "
            "were rejected.")
        out["messages"].append(
            "A transient that fills the whole cycle leaves no diastolic "
            "interval; the level was crossed on the following beat, not this "
            "one. This is usual for calcium at fast pacing, where the "
            "transient has not fully relaxed — report CaTD50 rather than "
            "CaTD80/90 at these rates, and ensemble-average more beats.")
    return out


def roi_summary_rows(roi_results: dict) -> list[dict]:
    """Flatten ROI results into one row per channel for display/export."""
    rows = []
    for role, res in roi_results.items():
        row = {
            "channel": role,
            "duration_rule": ("OMAP2014 (no plausibility checks)"
                              if getattr(res, "duration_rule", "V4") ==
                              "OMAP2014" else "V4"),
            "roi_pixels": res.n_pixels,
            "n_beats": res.n_beats,
            "t_start_ms": round(res.t_start_ms, 1),
            "t_end_ms": round(res.t_end_ms, 1),
            "cycle_length_ms": _f(res.cycle_length_ms),
        }
        for key, stat in res.summary.items():
            if key.endswith("_sd_ms") or key == "n_pixels":
                continue
            row[key] = round(stat["mean"], 2)
            row[key.replace("_mean", "") + "_sd_across_beats"] = \
                round(stat["std"], 2)
        wp = getattr(res, "waveform", None)
        if wp is not None:
            # same numbers as the Calcium / APD tab for this ROI and range
            lab = "CaTD" if is_calcium_role(role) else "APD"
            durs = wp.cad if is_calcium_role(role) else wp.apd
            for lvl in sorted(durs):
                row[f"waveform_{lab}{lvl}_ms"] = _f(durs.get(lvl))
            row["waveform_ttp_ms"] = _f(wp.ttp_ms)
            row["waveform_rise_ms"] = _f(wp.rise_time_ms)
            if is_calcium_role(role):
                row["waveform_tau_ms"] = _f(wp.tau_fall_ms)
            row["waveform_baseline"] = ("manual" if wp.baseline_manual
                                        else "auto (diastolic level)")
            if wp.manual:
                row["waveform_manual_marks"] = ", ".join(sorted(wp.manual))
        off = getattr(res, "baseline_offset", 0.0)
        row["pixel_baseline"] = ("auto (diastolic level)" if not off else
                                 f"auto {off * 100:+.1f}% of amplitude "
                                 "(manual baseline)")
        rows.append(row)
    return rows


MAX_POINT_ROWS = 1_000_000       # Excel's own limit is ~1,048,576 rows


def _wo_cell(ws, value, bold_font=None, fill=None, number_format=None):
    from openpyxl.cell import WriteOnlyCell
    c = WriteOnlyCell(ws, value=value)
    if bold_font is not None:
        c.font = bold_font
    if fill is not None:
        c.fill = fill
    if number_format:
        c.number_format = number_format
    return c


def export_roi_excel(roi_results: dict, path: str, progress=None,
                     first_sheet=None) -> str:
    """Write ROI results to a .xlsx workbook.

    Sheets
    ------
    Summary            one row per channel
    <role>_all_points  **every individual measurement** -- one row per pixel
                       per beat, before any averaging
    <role>_pixels      one row per pixel: its mean over the beats in range
    <role>_per_beat    the ROI mean for each individual beat

    Each data sheet ends with live ``=AVERAGE()`` / ``=STDEV()`` / ``=COUNT()``
    rows, so the mean follows any filtering or editing.

    Nothing is truncated: past Excel's row limit a points sheet continues on
    "<name> (2)", "<name> (3)", ...

    ``first_sheet`` = ``(title, header, rows)`` puts one more table in front
    (the Calcium / APD tab's parameter table); rows whose last cell is not
    empty are highlighted, as on the tab.

    The workbook is written in openpyxl's *write-only* streaming mode.  The
    normal mode keeps every cell as a Python object, which for a whole-tissue
    ROI (hundreds of thousands of rows) meant ~1 GB of objects and minutes of
    GC thrashing -- the export appeared to hang.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill
        from openpyxl.utils import get_column_letter
    except ImportError as exc:                        # pragma: no cover
        raise ImportError(
            "Excel export needs the 'openpyxl' package. Install it with:\n"
            "    pip install openpyxl") from exc

    wb = Workbook(write_only=True)
    bold = Font(bold=True)
    head_fill = PatternFill("solid", fgColor="DDE7F0")
    avg_fill = PatternFill("solid", fgColor="FFF2CC")

    def header_row(ws, names):
        ws.append([_wo_cell(ws, n, bold, head_fill) for n in names])

    def stat_rows(ws, cols, first, last, skip):
        """Live MEAN / SD / N rows referencing the block just written."""
        for label, fmt in (("MEAN", "=AVERAGE({c}{a}:{c}{b})"),
                           ("SD", "=STDEV({c}{a}:{c}{b})"),
                           ("N", "=COUNT({c}{a}:{c}{b})")):
            row = [_wo_cell(ws, label, bold, avg_fill)]
            for j, name in enumerate(cols[1:], start=2):
                if name in skip:
                    row.append(_wo_cell(ws, None))
                    continue
                col = get_column_letter(j)
                row.append(_wo_cell(ws, fmt.format(c=col, a=first, b=last),
                                    bold, avg_fill, "0.00"))
            ws.append(row)

    def widths(ws, cols):
        for j, name in enumerate(cols, start=1):
            ws.column_dimensions[get_column_letter(j)].width = \
                max(11, len(str(name)) + 3)

    if first_sheet is not None:
        title, head, trows = first_sheet
        fs = wb.create_sheet(title)
        fs.freeze_panes = "A2"
        for j, w in enumerate((28, 12, 10, 44, 22), start=1):
            fs.column_dimensions[get_column_letter(j)].width = w
        header_row(fs, head)
        for r in trows:
            if r and r[-1]:
                fs.append([_wo_cell(fs, v, None, avg_fill) for v in r])
            else:
                fs.append(list(r))

    def points_sheets(base, cols, title, rows, total):
        """Write ``rows`` over as many sheets as Excel's row limit needs."""
        part, written, done = 0, 0, 0
        sh, first = None, 4
        step = max(1, min(2000, total // 50 or 1))
        for row in rows:
            if sh is None or written >= MAX_POINT_ROWS:
                if sh is not None:
                    sh.append([])
                    stat_rows(sh, cols, first, 3 + written,
                              skip={"beat_no", "beat_ms", "y", "x"})
                part += 1
                sh = wb.create_sheet(base if part == 1 else
                                     f"{base} ({part})"[:31])
                widths(sh, cols)
                sh.freeze_panes = "A4"
                cont = "" if part == 1 else f" (continued, part {part})"
                sh.append([_wo_cell(sh, title + cont, bold)])
                sh.append([])
                header_row(sh, cols)
                written = 0
            sh.append(row)
            written += 1
            done += 1
            if progress is not None and done % step == 0:
                progress(0.1 + 0.6 * done / max(1, total),
                         f"writing points {done:,}/{total:,}")
        if sh is not None:
            sh.append([])
            stat_rows(sh, cols, first, 3 + written,
                      skip={"beat_no", "beat_ms", "y", "x"})

    # ---------------- Summary ----------------
    ws = wb.create_sheet("Summary")
    rows = roi_summary_rows(roi_results)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    widths(ws, keys)
    ws.freeze_panes = "A2"
    header_row(ws, keys)
    for r in rows:
        ws.append([r.get(k, "") for k in keys])

    ws.append([])
    ws.append([_wo_cell(ws, "Columns starting with waveform_: the ROI-mean "
                        "transient averaged over the beats in range, measured "
                        "exactly as on the Calcium / APD tab (same ROI and "
                        "range give the same numbers, hand adjustments "
                        "included). The other APD/CaTD columns are the mean "
                        "of every pixel x beat measured on its own. Both use "
                        "each beat's diastolic level before the upstroke as "
                        "baseline; CaTD starts at t0, APD at activation.")])
    ws.append([_wo_cell(ws, "Columns ending in _O2014: " + o2014.describe()
                        + ". The window is the drawn range for a single "
                        "bracketed beat, otherwise foot-to-next-foot of the "
                        "ROI mean for each beat.")])

    # how complete the measurements are, and why they might not be
    cov = coverage_report(roi_results)
    if cov["per_level"]:
        ws.append([])
        ws.append([_wo_cell(ws, "Measured fraction of points", bold)])
        ws.append([_wo_cell(ws, k, bold) for k in cov["per_level"]])
        ws.append([round(v, 4) for v in cov["per_level"].values()])
        for msg in cov["messages"]:
            ws.append([_wo_cell(ws, msg)])

    # Channels analysed over different windows cannot share a row: their
    # beats are different measurements, so they get a sheet each instead.
    windows = {(round(r.t_start_ms, 3), round(r.t_end_ms, 3))
               for r in roi_results.values()}
    same_window = len(windows) <= 1

    # ------- All_points: every point of every channel on ONE sheet -------
    cols, row_iter, n_rows = (combined_points_table(roi_results)
                              if same_window else ([], iter(()), 0))
    if n_rows:
        any_res = next(iter(roi_results.values()))
        points_sheets(
            "All_points", cols,
            f"Every individual measurement, all channels on one sheet -- "
            f"one row per pixel per beat ({n_rows} rows; "
            f"{any_res.n_beats} beats, "
            f"{any_res.t_start_ms:.0f}-{any_res.t_end_ms:.0f} ms). Units ms.",
            row_iter, n_rows)

    for ri, (role, res) in enumerate(roi_results.items()):
        if progress is not None:
            progress(0.7 + 0.25 * ri / max(1, len(roi_results)),
                     f"writing {role} sheets")
        lab = "CaTD" if role == "Ca" else "APD"
        order = ([f"{lab}{l}" for l in res.levels] +
                 [f"{lab}{l}{o2014.SUFFIX}" for l in res.levels] +
                 ["tau_ms", "amplitude", "activation_ms", "time_to_peak_ms",
                  "dvdt_max_pct_per_ms"])
        order = [k for k in order if k in res.raw]

        # ---- per-channel points, when the windows differ ----
        if not same_window and order and res.raw:
            n_beats, n_px = res.raw[order[0]].shape
            ys, xs = res.pixels["y"], res.pixels["x"]
            times = res.beat_times_ms
            total = n_beats * n_px
            pcols = ["beat_no", "beat_ms", "y", "x"] + order

            def gen_rows(res=res, order=order, n_beats=n_beats, n_px=n_px,
                         ys=ys, xs=xs, times=times):
                for b in range(n_beats):
                    vals = np.column_stack([res.raw[k][b]
                                            for k in order]).astype(np.float64)
                    block = np.round(vals, 3).astype(object)
                    block[~np.isfinite(vals)] = None
                    head = np.empty((n_px, 4), dtype=object)
                    head[:, 0] = b + 1
                    head[:, 1] = (round(float(times[b]), 1)
                                  if b < len(times) else "")
                    head[:, 2] = ys.astype(int)
                    head[:, 3] = xs.astype(int)
                    yield from np.hstack([head, block]).tolist()

            points_sheets(
                f"{role}_all_points", pcols,
                f"{role}: every individual measurement -- one row per pixel "
                f"per beat ({n_px} px x {n_beats} beats = {total} rows), "
                f"window {res.t_start_ms:.0f}-{res.t_end_ms:.0f} ms. "
                f"Units ms.", gen_rows(), total)

        # ------------- per-pixel means -------------
        if res.pixels:
            pcols = ["y", "x"] + order + [f"{lab}{l}_sd" for l in res.levels]
            pcols = [c for c in pcols if c in res.pixels]
            sh = wb.create_sheet(f"{role}_pixels")
            widths(sh, pcols)
            sh.freeze_panes = "A4"
            sh.append([_wo_cell(
                sh, f"{role}: one row per ROI pixel ({res.n_pixels} px, "
                    f"{res.n_beats} beats, {res.t_start_ms:.0f}-"
                    f"{res.t_end_ms:.0f} ms). Each value is that pixel's mean "
                    f"over those beats; units ms.", bold)])
            sh.append([])
            header_row(sh, pcols)
            n = len(res.pixels["y"])
            arr = np.column_stack([np.asarray(res.pixels[c], np.float64)
                                   for c in pcols])
            block = np.round(arr, 3).astype(object)
            block[~np.isfinite(arr)] = None
            for j, c in enumerate(pcols):
                if c in ("y", "x"):
                    block[:, j] = np.asarray(res.pixels[c], int)
            for row in block.tolist():
                sh.append(row)
            sh.append([])
            stat_rows(sh, pcols, 4, 3 + n, skip={"y", "x"})

        # ------------- per-beat means -------------
        if res.per_beat:
            bkeys = list(res.per_beat[0].keys())
            sb = wb.create_sheet(f"{role}_per_beat")
            widths(sb, bkeys)
            sb.freeze_panes = "A2"
            header_row(sb, bkeys)
            for r in res.per_beat:
                sb.append([r.get(k, "") for k in bkeys])
            sb.append([])
            stat_rows(sb, bkeys, 2, 1 + len(res.per_beat), skip={"beat_ms"})

    if progress is not None:
        progress(0.96, "saving workbook")
    wb.save(path)
    return path


def kinetics_pixel_results(session: Session, role: str, roi_mask=None,
                           t_start_ms=None, t_end_ms=None,
                           levels=(30, 50, 80, 90), params=None,
                           progress=None):
    """Every pixel x beat of the Calcium / APD tab's ROI and range.

    The tab shows the ROI waveform; this measures each pixel of each beat on
    its own (same definitions and baseline as the maps / ROI Excel, a
    hand-set baseline carried over as a fraction of the amplitude), so the
    tab's export can hold the complete per-pixel data.  ``params`` (the tab's
    result) is attached as the ROI waveform.
    """
    proc = session.channels[role].processed
    mask = (proc.mask.copy() if roi_mask is None
            else (np.asarray(roi_mask, bool) & proc.mask))
    res = analysis.roi_statistics(
        proc, mask, session.beats, t_start_ms=t_start_ms, t_end_ms=t_end_ms,
        levels=levels, role=role, progress=progress,
        baseline_offset=baseline_offset(session, role))
    res.waveform = params
    res.baseline_offset = baseline_offset(session, role)
    return res


def export_kinetics_full(session: Session, role: str, params, path: str,
                         roi_mask=None, t_start_ms=None, t_end_ms=None,
                         levels=(30, 50, 80, 90), progress=None) -> str:
    """The Calcium / APD tab's export: the parameter table shown on the tab
    (first sheet) plus the complete per-pixel data behind it -- every pixel
    of every beat, each pixel's mean over the beats, and the per-beat means.
    A ``.csv`` path gets the parameter table followed by every pixel x beat.
    """
    def sub(frac, msg):
        if progress is not None:
            progress(0.6 * frac, msg)

    res = kinetics_pixel_results(session, role, roi_mask, t_start_ms,
                                 t_end_ms, levels, params, progress=sub)
    if is_calcium_role(role):
        rows = calcium.params_table(params, levels)
        head = ["Parameter", "Value", "Unit", "Physiological inference",
                "Source"]
        title = "Calcium kinetics"
    else:
        rows = apd.params_table(params, levels)
        head = ["Parameter", "Value", "Unit", "Note", "Source"]
        title = "AP kinetics"
    # the tab's numbers come first, with the pixel means beside them
    lab = "CaTD" if is_calcium_role(role) else "APD"
    rows = list(rows) + [("", "", "", "", "")] + [
        (f"{lab}{lv} pixel mean (every pixel x beat)",
         _f(res.summary.get(f"{lab}{lv}_mean_ms", {}).get("mean")), "ms",
         "mean of the per-beat ROI means; full data on the next sheets", "")
        for lv in levels]
    if not path.lower().endswith(".xlsx"):
        cols, it, _ = combined_points_table({role: res}, levels)
        with open(path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(head)
            wr.writerows(rows)
            wr.writerow([])
            wr.writerow(cols)
            for r in it:
                wr.writerow(["" if v is None else v for v in r])
        return path

    def sub2(frac, msg):
        if progress is not None:
            progress(0.6 + 0.4 * frac, msg)
    return export_roi_excel({role: res}, path, progress=sub2,
                            first_sheet=(title, head, rows))


def export_roi_csv(roi_results: dict, path: str) -> str:
    """Write ROI results: a per-channel summary then the per-beat detail."""
    rows = roi_summary_rows(roi_results)
    if not rows:
        raise ValueError("No ROI results to export.")
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["# ROI summary (mean across beats)"])
        writer.writerow(keys)
        for r in rows:
            writer.writerow([r.get(k, "") for k in keys])

        for role, res in roi_results.items():
            if not res.per_beat:
                continue
            writer.writerow([])
            writer.writerow([f"# per-beat detail -- {role} "
                             f"({res.n_pixels} px)"])
            bkeys = list(res.per_beat[0].keys())
            writer.writerow(bkeys)
            for r in res.per_beat:
                writer.writerow([r.get(k, "") for k in bkeys])
    return path
