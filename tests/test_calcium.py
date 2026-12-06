"""
Unit tests for the calcium-transient kinetics (omap/calcium.py).

Definitions follow Jaimes et al. (2016).  A synthetic transient with known
constants is used so each parameter can be checked against ground truth.

Run:  python tests/test_calcium.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omap import calcium                                     # noqa: E402


def _transient(baseline=0.2, amp=1.4, tau_fall=90.0, tau_rise=8.0,
               foot=30, T=500, noise=0.0, seed=0):
    """Biexponential calcium transient with known kinetics."""
    t = np.arange(T, dtype=float)
    y = np.full(T, baseline)
    tt = t[foot:] - t[foot]
    y[foot:] = baseline + amp * (np.exp(-tt / tau_fall)
                                 - np.exp(-tt / tau_rise))
    if noise:
        y += noise * np.random.default_rng(seed).standard_normal(T)
    return y


def test_baseline_and_amplitude():
    p = calcium.analyse_ca_transient(_transient(baseline=0.2), 1000.0)
    assert abs(p.baseline - 0.2) < 0.02
    assert p.amplitude > 0


def test_biexponential_recovers_known_constants():
    p = calcium.analyse_ca_transient(
        _transient(tau_fall=90, tau_rise=8, noise=0.002), 1000.0)
    assert abs(p.tau_fall_bi_ms - 90) < 12, p.tau_fall_bi_ms
    assert abs(p.tau_rise_bi_ms - 8) < 4, p.tau_rise_bi_ms
    assert p.tau_bi_r2 > 0.95


def test_cad_levels_are_ordered():
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    assert p.cad[30] < p.cad[50] < p.cad[80] < p.cad[90]


def test_ttp_and_rise_time_positive():
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    assert p.ttp_ms > 0
    assert 0 < p.rise_time_ms < p.ttp_ms + 5   # rise (10-90) < TTP-ish


def test_t50_is_between_cad30_landmarks():
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    # T50 is measured from the peak; CaD50 from t0; T50 < CaD50
    assert p.t50_ms > 0
    assert p.t50_ms < p.cad[50]


def test_ratio_defined_and_less_than_one():
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    # early extrusion (CaD30) is shorter than late (CaD80), so ratio < 1
    assert 0 < p.cad30_cad80_ratio < 1


def test_max_departure_velocity_is_positive():
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    assert p.max_departure_velocity > 0


def test_mono_and_bi_tau_may_differ():
    """The paper's point: a rounded post-peak makes the single-exponential
    fall constant differ from the biexponential one."""
    p = calcium.analyse_ca_transient(
        _transient(tau_fall=90, tau_rise=20, noise=0.002), 1000.0)
    assert np.isfinite(p.tau_fall_ms)
    assert np.isfinite(p.tau_fall_bi_ms)


def test_flat_trace_returns_empty():
    p = calcium.analyse_ca_transient(np.full(300, 0.5), 1000.0)
    assert not np.isfinite(p.ttp_ms)


def test_params_table_has_all_rows():
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    names = [r[0] for r in calcium.params_table(p)]
    for expected in ("Time-to-peak (TTP)", "Rise time (10-90%)",
                     "Max departure velocity", "CaD30", "CaD80",
                     "T50 (peak-50%)", "tau_Fall (mono)", "tau_Fall (bi)",
                     "CaD30/CaD80"):
        assert expected in names, f"missing table row: {expected}"


def test_calcium_transient_beat_selection():
    """calcium_transient reports which beats it averaged, and a time range
    restricts them (a single bracketed beat is analysed alone)."""
    import types

    class P:
        frame_interval_ms = 1.0
        fps = 1000.0

        def __init__(s):
            # 8 identical transients, 150 ms apart
            base = _transient(baseline=0.2, amp=1.0, tau_fall=90,
                              tau_rise=8, foot=10, T=150)
            trace = np.tile(base, 8)
            s.dff = trace[:, None, None].astype("float32")
            s.mask = np.ones((1, 1), bool)

    from omap import pipeline, analysis

    class Sess:
        cycle_length_ms = 150.0

        def __init__(s):
            s.channels = {"Ca": types.SimpleNamespace(processed=P())}
            # beats at each transient peak (~foot+ a few ms)
            s.beats = np.array([k * 150 + 25 for k in range(8)], int)

    S = Sess()
    # all beats (default): excludes first and last -> 6
    _, _, _, info = pipeline.calcium_transient(S, roi_mask=None)
    assert info["n_beats"] == 6 and not info["single"], info
    # a range covering 3 beats
    _, _, _, info = pipeline.calcium_transient(
        S, roi_mask=None, t_start_ms=300, t_end_ms=650)
    assert info["n_beats"] >= 2 and not info["single"], info
    # a tight bracket around one beat
    _, _, _, info = pipeline.calcium_transient(
        S, roi_mask=None, t_start_ms=460, t_end_ms=490)
    assert info["single"] and info["n_beats"] == 1, info


def test_range_with_no_detected_peak_still_analyses_one_beat():
    """A hand-drawn range whose refined beat peak sits just outside it must
    still analyse the bracketed transient, not fall back to the whole
    recording (which gave 'mean of 0 beats' and a garbage fit)."""
    import types
    from omap import pipeline

    class P:
        frame_interval_ms = 1.0
        fps = 1000.0

        def __init__(s):
            base = _transient(baseline=0.2, amp=1.0, tau_fall=90,
                              tau_rise=8, foot=10, T=150)
            trace = np.tile(base, 8)
            s.dff = trace[:, None, None].astype("float32")
            s.mask = np.ones((1, 1), bool)

    class Sess:
        cycle_length_ms = 150.0

        def __init__(s):
            s.channels = {"Ca": types.SimpleNamespace(processed=P())}
            s.beats = np.array([k * 150 + 25 for k in range(8)], int)

    S = Sess()
    # first transient peaks near t=25 ms; bracket 0-20 ms (peak just outside)
    t, trace, params, info = pipeline.calcium_transient(
        S, roi_mask=None, t_start_ms=0, t_end_ms=45)
    assert info["n_beats"] == 1 and info["single"], info
    # and the analysed trace is ~one cycle, not the whole 1200 ms recording
    assert len(trace) < 300, f"fell back to the whole recording: {len(trace)}"
    assert np.isfinite(params.ttp_ms)


def _with_next_upstroke(lead=40, gap=135, rise_to=1.08):
    """One transient whose window also catches the next beat's upstroke.

    The recorded failure: at a short cycle length the analysis window reached
    past the end of the decay, and the following upstroke -- truncated by the
    window, so it never reaches its own summit -- ended *above* this beat's
    peak.  ``np.argmax`` then returned the last frame, and t0, TTP, CaD and
    the fits were all measured on the wrong beat.  ``rise_to`` is the height
    of that trailing edge as a fraction of this beat's peak.
    """
    y = _transient(baseline=0.2, amp=1.0, tau_fall=45, tau_rise=8,
                   foot=lead, T=lead + gap)
    peak = y.max()
    tail = np.linspace(y[-1], 0.2 + rise_to * (peak - 0.2), 22)
    return np.concatenate([y, tail]), lead


def test_next_beat_upstroke_does_not_steal_the_peak():
    y, lead = _with_next_upstroke()
    assert y[-1] > y[:len(y) - 22].max(), "test fixture is not adversarial"
    p = calcium.analyse_ca_transient(y, 1000.0)
    # the peak belongs to the first transient, a few ms after its foot
    assert abs(p.peak_ms - (lead + 8)) < 20, p.peak_ms
    assert p.peak_ms < len(y) - 25, f"peak landed on the next beat: {p.peak_ms}"
    assert 0 < p.t0_ms < p.peak_ms, p.t0_ms
    assert p.cad[30] < p.cad[50] < p.cad[80]


def test_peak_hint_resolves_an_ambiguous_window():
    """With the alignment point known, the beat the window was cut for wins
    even when a neighbour inside the window is taller."""
    y, lead = _with_next_upstroke(rise_to=1.3)
    p = calcium.analyse_ca_transient(y, 1000.0, peak_hint_ms=lead + 8)
    assert abs(p.peak_ms - (lead + 8)) < 20, p.peak_ms


def test_fits_stop_before_the_next_upstroke():
    """The exponential fits must not be dragged up by the following beat."""
    y, _ = _with_next_upstroke()
    p = calcium.analyse_ca_transient(y, 1000.0)
    assert p.decay_end_ms < len(y) - 20, p.decay_end_ms
    assert p.tau_fall_r2 > 0.9, p.tau_fall_r2
    assert abs(p.tau_fall_ms - 45) < 15, p.tau_fall_ms


def test_a_noise_bump_does_not_truncate_the_decay():
    """Only a sustained rise marks the next beat; a one-frame blip does not."""
    from omap import analysis
    y = _transient(baseline=0.2, amp=1.0, tau_fall=60, tau_rise=8, foot=20,
                   T=300)
    peak_idx = int(np.argmax(y))
    y[peak_idx + 60] += 0.25            # isolated bump on the decay
    end = analysis.decay_end_index(y, peak_idx, y.max() - 0.2)
    assert end > peak_idx + 120, end


def test_window_stays_inside_one_cycle():
    """The ensemble window must be shorter than the cycle: a longer one pulls
    the next beat's foot in, which is what broke the peak search."""
    import types
    from omap import pipeline

    class P:
        frame_interval_ms = 1.0
        fps = 1000.0

        def __init__(s):
            base = _transient(baseline=0.2, amp=1.0, tau_fall=40, tau_rise=8,
                              foot=40, T=135)
            trace = np.tile(base, 10)
            s.dff = trace[:, None, None].astype("float32")
            s.mask = np.ones((1, 1), bool)

    class Sess:
        cycle_length_ms = 135.0

        def __init__(s):
            s.channels = {"Ca": types.SimpleNamespace(processed=P())}
            s.beats = np.array([k * 135 + 48 for k in range(10)], int)

    S = Sess()
    t, trace, p, info = pipeline.calcium_transient(S, roi_mask=None)
    assert len(trace) <= 135, f"window longer than the cycle: {len(trace)}"
    assert info["align_ms"] is not None
    # the foot has to be inside the window, otherwise t0 collapses onto 0
    assert p.t0_ms > 0, "window starts after the foot of the upstroke"
    assert abs(p.peak_ms - info["align_ms"]) < 15, (p.peak_ms, info["align_ms"])


# --------------------------------------------------------------------------- #
# Hand-placed landmarks
# --------------------------------------------------------------------------- #
def test_moving_t0_moves_everything_measured_from_it():
    y = _transient()
    auto = calcium.analyse_ca_transient(y, 1000.0)
    moved = auto.t0_ms + 10.0
    p = calcium.analyse_ca_transient(y, 1000.0, manual={"t0": moved})
    assert abs(p.t0_ms - moved) < 1e-6, p.t0_ms
    # TTP and every CaD are measured from t0, so all shorten by the same 10 ms
    assert abs(p.ttp_ms - (auto.ttp_ms - 10)) < 0.5
    for lvl in (30, 50, 80, 90):
        assert abs(p.cad[lvl] - (auto.cad[lvl] - 10)) < 0.5, lvl


def test_moving_the_peak_redefines_amplitude_and_t50():
    y = _transient()
    auto = calcium.analyse_ca_transient(y, 1000.0)
    moved = auto.peak_ms + 25.0            # onto the decay, so lower
    p = calcium.analyse_ca_transient(y, 1000.0, manual={"peak": moved})
    assert abs(p.peak_ms - moved) < 1.0
    assert p.peak_value < auto.peak_value and p.amplitude < auto.amplitude
    assert p.t50_ms < auto.t50_ms          # T50 runs from the (later) peak


def test_a_hand_placed_cad_is_used_verbatim():
    y = _transient()
    p = calcium.analyse_ca_transient(y, 1000.0, manual={"CaD80": 260.0})
    assert abs((p.t0_ms + p.cad[80]) - 260.0) < 1e-6, p.cad[80]
    # and the landmark sits on the waveform, not on the 20%-level line
    tm, val = p.marks["CaD80"]
    assert abs(tm - 260.0) < 1e-6
    assert abs(val - y[260]) < 0.02


def test_manual_marks_are_clamped_into_the_window():
    y = _transient(T=300)
    p = calcium.analyse_ca_transient(y, 1000.0,
                                     manual={"CaD90": 9e9, "t0": -50.0})
    assert p.marks["CaD90"][0] <= 299.0
    assert p.t0_ms >= 0.0


def test_a_foot_dragged_past_the_peak_stops_at_the_peak():
    y = _transient()
    p = calcium.analyse_ca_transient(y, 1000.0, manual={"t0": 400.0})
    assert p.t0_ms <= p.peak_ms, (p.t0_ms, p.peak_ms)
    assert np.isfinite(p.ttp_ms) and p.ttp_ms >= 0


def test_untouched_landmarks_keep_their_automatic_values():
    y = _transient()
    auto = calcium.analyse_ca_transient(y, 1000.0)
    p = calcium.analyse_ca_transient(y, 1000.0, manual={"CaD30": 150.0})
    assert abs(p.cad[80] - auto.cad[80]) < 1e-9
    assert abs(p.rise_time_ms - auto.rise_time_ms) < 1e-9


def test_no_two_landmarks_share_a_point():
    """Coincident markers cannot be told apart by clicking, so dragging one
    would silently leave its twin behind (T50 sits exactly on CaD50)."""
    p = calcium.analyse_ca_transient(_transient(), 1000.0)
    seen = {}
    for nm, (tm, val) in p.marks.items():
        if not (np.isfinite(tm) and np.isfinite(val)):
            continue
        for other, (otm, oval) in seen.items():
            assert abs(tm - otm) > 0.5 or abs(val - oval) > 1e-6, \
                f"{nm} and {other} are drawn on the same point"
        seen[nm] = (tm, val)


def test_t50_follows_the_cad50_landmark():
    """T50 and CaD50 are one crossing reported from two references, so moving
    the landmark has to move both."""
    y = _transient()
    auto = calcium.analyse_ca_transient(y, 1000.0)
    p = calcium.analyse_ca_transient(y, 1000.0,
                                     manual={"CaD50": auto.t0_ms
                                             + auto.cad[50] + 15.0})
    assert abs(p.t50_ms - (auto.t50_ms + 15.0)) < 0.5, (auto.t50_ms, p.t50_ms)


def test_table_flags_only_the_rows_that_depend_on_a_moved_landmark():
    y = _transient()
    p = calcium.analyse_ca_transient(y, 1000.0, manual={"CaD30": 150.0})
    rows = {r[0]: r[-1] for r in calcium.params_table(p)}
    assert "manual" in rows["CaD30"], rows["CaD30"]
    assert "manual" in rows["CaD30/CaD80"]      # ratio uses CaD30
    assert rows["CaD80"] == ""
    assert rows["Rise time (10-90%)"] == ""
    # nothing is flagged when no landmark was moved
    clean = calcium.params_table(calcium.analyse_ca_transient(y, 1000.0))
    assert all(r[-1] == "" for r in clean)


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
