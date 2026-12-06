"""
synthetic_error_table.py -- OMap V3 calcium measurements vs ground truth.

Runs every OMap calcium path on synthetic recordings with known kinetics and
writes an error table (OMap minus truth) for each scenario:

    validation/synthetic_errors_long.csv   one row per scenario x path x param
    validation/synthetic_error_table.md    readable summary

Run from the OMap-Mac-V3 folder:

    python3 tests/synthetic_error_table.py            # 10 seeds per scenario
    python3 tests/synthetic_error_table.py --seeds 3  # quicker

Error = OMap - truth.  Durations in ms; Vmax and tau also as % of truth.
The truth is each path's *own* definition applied to the noise-free
continuous waveform (see synthetic_ca.py), so a non-zero error is an
implementation / signal-processing error, not a difference of definition.
Differences of definition are listed separately (section "t0 definitions").
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import synthetic_ca as S                                     # noqa: E402

REL = {"Vmax", "tau_mono", "tau_bi_fall", "tau_bi_rise"}     # report as %

SCENARIOS = [
    # --- A: sampling only (no noise, no filter) ---
    S.Scenario("A1 ideal 1000 fps", fps=1000, snr=np.inf, filt=False),
    S.Scenario("A2 500 fps", fps=500, snr=np.inf, filt=False),
    S.Scenario("A3 2000 fps", fps=2000, snr=np.inf, filt=False),
    # --- B: OMap default filter alone ---
    S.Scenario("B1 filter 3x3x3 x3", snr=np.inf, filt=True),
    # --- C: noise (per-pixel SNR before filtering), default filter ---
    S.Scenario("C1 SNR 20", snr=20),
    S.Scenario("C2 SNR 10", snr=10),
    S.Scenario("C3 SNR 5", snr=5),
    S.Scenario("C4 SNR 5, no filter", snr=5, filt=False),
    # --- D: pacing rate (SNR 10, filter) ---
    S.Scenario("D1 CL 300", cl=300, snr=10),
    S.Scenario("D2 CL 200", cl=200, snr=10),
    S.Scenario("D3 CL 150", cl=150, snr=10),
    # --- E: Jaimes Eq.2 biexponential waveform (checks the bi fit) ---
    S.Scenario("E1 biexp waveform", snr=np.inf, filt=False,
               shape=S.Shape(model="biexp", tau_rise=8.0, tau_fall=55.0)),
    # --- F: conduction across the ROI (ROI mean smears the upstroke) ---
    S.Scenario("F1 10 ms spread in ROI", snr=10, spread_ms=10.0),
]


def _truths(sc):
    tr = S.truth(sc.shape, sc.cl)
    ca = tr.ca_tab()
    if sc.shape.model == "biexp":
        ca["tau_bi_rise"] = sc.shape.tau_rise
    return tr, {"ca_tab": ca, "maps_px": tr.maps(), "trace": tr.trace()}


def run(seeds=10, out_dir=None, verbose=True):
    out_dir = out_dir or os.path.join(os.path.dirname(HERE), "validation")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    t_defs = None
    for sc in SCENARIOS:
        t_start = time.time()
        tr, T = _truths(sc)
        if t_defs is None:
            t_defs = tr.t0_definitions()
        errs = {"ca_tab": {}, "trace": {}, "maps_px": {}}
        fails = {"ca_tab": {}, "trace": {}, "maps_px": {}}
        warns = set()
        for sd in range(seeds):
            r = S.run_omap(sc, seed=sd)
            for w in r["ca_tab"].get("_warnings", []):
                warns.add(w.split(" -- ")[0])
            for path in ("ca_tab", "trace"):
                for k, tv in T[path].items():
                    v = r[path].get(k, np.nan)
                    lst = errs[path].setdefault(k, [])
                    fails[path].setdefault(k, 0)
                    if v is None or not np.isfinite(v):
                        fails[path][k] += 1
                        continue
                    lst.append(v - tv)
            for k, tv in T["maps_px"].items():
                arr = np.asarray(r["maps_px"].get(k, [np.nan]), float)
                ok = np.isfinite(arr)
                errs["maps_px"].setdefault(k, []).extend((arr[ok] - tv).tolist())
                fails["maps_px"][k] = fails["maps_px"].get(k, 0) + int((~ok).sum())
        for path in ("ca_tab", "maps_px", "trace"):
            for k, tv in T[path].items():
                e = np.asarray(errs[path].get(k, []), float)
                n_ok = e.size
                n_fail = fails[path].get(k, 0)
                bias = float(e.mean()) if n_ok else np.nan
                sd_ = float(e.std(ddof=1)) if n_ok > 1 else np.nan
                mae = float(np.abs(e).mean()) if n_ok else np.nan
                p95 = float(np.percentile(np.abs(e), 95)) if n_ok else np.nan
                rows.append({
                    "scenario": sc.name, "path": path, "param": k,
                    "truth": tv, "bias": bias, "sd": sd_, "mae": mae,
                    "abs95": p95,
                    "bias_pct": 100 * bias / tv if tv else np.nan,
                    "sd_pct": 100 * sd_ / tv if tv else np.nan,
                    "n_ok": n_ok, "n_fail": n_fail,
                    "warnings": "; ".join(sorted(warns)) if path == "ca_tab"
                    else "",
                })
        if verbose:
            print(f"{sc.name:28s} {time.time() - t_start:5.1f} s", flush=True)

    csv_path = os.path.join(out_dir, "synthetic_errors_long.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})
    md_path = os.path.join(out_dir, "synthetic_error_table.md")
    with open(md_path, "w") as fh:
        fh.write(render_md(rows, t_defs, seeds))
    return rows, t_defs, csv_path, md_path


def _fmt(r):
    if r["n_ok"] == 0:
        return "fail"
    if r["param"] in REL:
        s = f"{r['bias_pct']:+.1f}%"
        if np.isfinite(r["sd_pct"]):
            s += f" ±{r['sd_pct']:.1f}"
    else:
        s = f"{r['bias']:+.2f}"
        if np.isfinite(r["sd"]):
            s += f" ±{r['sd']:.2f}"
    if r["n_fail"]:
        tot = r["n_ok"] + r["n_fail"]
        s += f" ({r['n_fail']}/{tot} NaN)"
    return s


def render_md(rows, t_defs, seeds):
    scen = [s.name for s in SCENARIOS]
    out = ["# OMap V3 calcium analysis: error vs synthetic ground truth", "",
           f"{seeds} recordings per scenario (random noise and sub-frame "
           "phase), 9x9-pixel ROI, 20 beats.  Error = OMap - truth, "
           "shown as bias ± SD; ms unless marked %.", ""]

    def table(path, params, title, note=""):
        out.append(f"## {title}")
        if note:
            out.append(note)
        out.append("")
        out.append("| scenario | " + " | ".join(params) + " |")
        out.append("|---" * (len(params) + 1) + "|")
        for s in scen:
            cells = []
            for p in params:
                r = next((x for x in rows if x["scenario"] == s and
                          x["path"] == path and x["param"] == p), None)
                cells.append(_fmt(r) if r else "")
            out.append(f"| {s} | " + " | ".join(cells) + " |")
        truth = []
        for p in params:
            r = next((x for x in rows if x["scenario"] == scen[0] and
                      x["path"] == path and x["param"] == p), None)
            truth.append(f"{r['truth']:.4g}" if r else "")
        out.append("| *truth (A1)* | " + " | ".join(truth) + " |")
        out.append("")

    table("ca_tab", ["TTP", "Rise10-90", "Vmax", "CaD30", "CaD50", "CaD80",
                     "CaD90", "T50", "tau_mono", "tau_bi_fall"],
          "1. Calcium signal tab (calcium.py, ROI-mean ensemble)",
          "SD is between recordings.")
    table("maps_px", ["TTP_map", "CaTD50", "CaTD80", "CaTD90"],
          "2. Maps / ROI Excel (compute_maps, every pixel x beat)",
          "SD is between single-pixel single-beat measurements.")
    table("trace", ["CaTD50", "CaTD80", "CaTD90"],
          "3. ROI waveform in ROI results (= Calcium tab, from t0)")
    out.append("## 4. t0 definitions on the noise-free waveform "
               "(ms after the true onset)")
    out.append("")
    out.append("| definition | time after onset (ms) |")
    out.append("|---|---|")
    for k, v in (t_defs or {}).items():
        out.append(f"| {k} | {v:.2f} |")
    out.append("")
    w = sorted({r["warnings"] for r in rows if r["warnings"]})
    if w:
        out.append("## OMap warnings raised")
        out.append("")
        for s in scen:
            r = next((x for x in rows if x["scenario"] == s and
                      x["path"] == "ca_tab" and x["warnings"]), None)
            if r:
                out.append(f"- **{s}**: {r['warnings']}")
        out.append("")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    _, _, c, m = run(a.seeds, a.out)
    print("wrote", c)
    print("wrote", m)
