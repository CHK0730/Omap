"""
cli.py -- headless batch analysis and report generation.

Run analysis on one recording (or every recording in a folder) without the
GUI, writing map images, a summary CSV and a PNG report per recording.

Examples
--------
    python -m omap.cli path/to/MC050809-000A.rsh --out results
    python -m omap.cli path/to/folder --batch --out results --vm B
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import analysis, pipeline
from .preprocess import PreprocessOptions
from .rsd_io import list_recordings, find_channel_pair


def analyse_one(rsh_path: str, out_dir: str, opts: PreprocessOptions,
                vm_letter: str | None, pixel_size_mm: float,
                reference: str = "Ca", make_report: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    session = pipeline.load_dual(rsh_path, opts, auto_assign=(vm_letter is None),
                                 force_vm_letter=vm_letter)
    ref = reference if reference in session.roles() else session.roles()[0]
    pipeline.detect_session_beats(session, reference_role=ref)
    pipeline.compute_session_maps(session)
    session.pixel_size_mm = pixel_size_mm

    name = os.path.splitext(os.path.basename(rsh_path))[0].rstrip("AB")
    csv_path = os.path.join(out_dir, f"{name}_summary.csv")
    pipeline.export_csv(session, csv_path)
    if make_report:
        report_path = os.path.join(out_dir, f"{name}_report.png")
        _make_report(session, report_path, name)
    return {"session": session, "csv": csv_path,
            "cycle_length_ms": session.cycle_length_ms,
            "n_beats": int(len(session.beats))}


def _make_report(session: pipeline.Session, path: str, title: str):
    roles = session.roles()
    nrow = len(roles)
    fig, axes = plt.subplots(nrow, 5, figsize=(20, 4.2 * nrow))
    if nrow == 1:
        axes = axes[None, :]
    for r, role in enumerate(roles):
        ch = session.channels[role]
        mr = ch.maps
        label = "CaTD" if role == "Ca" else "APD"

        def show(ax, img, ttl, cmap):
            v = img[np.isfinite(img)] if img is not None else np.array([])
            if img is None or v.size == 0:
                ax.text(0.5, 0.5, "n/a", ha="center"); ax.set_title(ttl); return
            im = ax.imshow(img, cmap=cmap,
                           vmin=np.percentile(v, 3), vmax=np.percentile(v, 97))
            ax.set_title(ttl, fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.045)

        show(axes[r, 0], mr.activation, f"{role} Activation (ms)", "jet")
        show(axes[r, 1], mr.apd.get(80), f"{role} {label}80 (ms)", "turbo")
        show(axes[r, 2], mr.apd.get(50), f"{role} {label}50 (ms)", "turbo")
        show(axes[r, 3], mr.tau, f"{role} tau (ms)", "viridis")
        # ensemble beat
        ax = axes[r, 4]
        if len(session.beats) >= 3:
            pre, post = 40.0, max(80.0, session.cycle_length_ms * 0.95)
            win, avg = analysis.ensemble_beat(ch.trace, session.beats[1:-1],
                                              pre, post, ch.processed.fps)
            if avg is not None:
                ax.plot(win, avg, color="#2ca02c")
                ax.axvline(0, color="r", lw=0.5)
                if ch.params:
                    p = ch.params
                    ax.set_title(f"{role} {label}50={p.apd50_ms:.0f} "
                                 f"{label}80={p.apd80_ms:.0f} "
                                 f"τ={p.tau_ms:.0f} ms", fontsize=9)
        ax.set_xlabel("ms from peak")
    fig.suptitle(f"{title}   CL={session.cycle_length_ms:.0f} ms   "
                 f"beats={len(session.beats)}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="OMap-Mac headless analyzer")
    ap.add_argument("path", help=".rsh file or a folder (with --batch)")
    ap.add_argument("--out", default="omap_results", help="output directory")
    ap.add_argument("--batch", action="store_true",
                    help="process every A-camera .rsh in a folder")
    ap.add_argument("--vm", choices=["A", "B"], default=None,
                    help="which camera letter is voltage (default: auto)")
    ap.add_argument("--reference", choices=["Vm", "Ca"], default="Ca",
                    help="channel used for beat detection")
    ap.add_argument("--pixel-size", type=float,
                    default=pipeline.Session.pixel_size_mm,
                    help="pixel size in mm (for conduction velocity); "
                         "0.35 for the MiCAM Ultima 05 optics described in "
                         "the methods -- it is not recorded in the .rsh")
    ap.add_argument("--sigma", type=float, default=0.0,
                    help="extra Gaussian spatial smoothing (0 = off)")
    ap.add_argument("--baseline", type=float, default=200.0)
    ap.add_argument("--lowpass", type=float, default=0.0,
                    help="extra temporal low-pass in Hz (0 = off)")
    ap.add_argument("--snr", type=float, default=6.0)
    ap.add_argument("--st-kernel", type=int, default=3,
                    help="spatiotemporal kernel size (OMAP2014 default 3)")
    ap.add_argument("--st-passes", type=int, default=3,
                    help="times to apply it; the default of 3 matches "
                         "OMAP2014 with Spatiotemporal pressed 3x")
    ap.add_argument("--raw", action="store_true",
                    help="no smoothing at all (still corrects polarity and "
                         "baseline drift)")
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args(argv)

    if args.raw:
        args.sigma, args.lowpass, args.st_passes = 0.0, 0.0, 0

    opts = PreprocessOptions(spatial_sigma=args.sigma,
                             baseline_window_ms=args.baseline,
                             temporal_lowpass_hz=args.lowpass,
                             snr_threshold=args.snr,
                             st_kernel=args.st_kernel,
                             st_passes=args.st_passes)

    targets = []
    if args.batch and os.path.isdir(args.path):
        for rsh in list_recordings(args.path):
            base = os.path.splitext(os.path.basename(rsh))[0]
            # only take one camera of each pair to avoid double work
            if base.endswith("A") or find_channel_pair(rsh) is None:
                targets.append(rsh)
    else:
        targets = [args.path]

    print(f"Analyzing {len(targets)} recording(s) -> {args.out}")
    for i, rsh in enumerate(targets, 1):
        try:
            res = analyse_one(rsh, args.out, opts, args.vm,
                              args.pixel_size, args.reference,
                              make_report=not args.no_report)
            print(f"[{i}/{len(targets)}] {os.path.basename(rsh)}: "
                  f"CL={res['cycle_length_ms']:.0f} ms, "
                  f"beats={res['n_beats']} -> {os.path.basename(res['csv'])}")
        except Exception as exc:                       # pragma: no cover
            print(f"[{i}/{len(targets)}] {os.path.basename(rsh)}: FAILED ({exc})")


if __name__ == "__main__":
    main()
