"""
Unit tests for the cursor-picking and trace-normalisation helpers.

Run with:   python -m pytest tests
      or:   python tests/test_traceutils.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omap.traceutils import (nearest_cursor, normalise_trace,   # noqa: E402
                             ellipse_mask, polygon_mask,
                             image_alignment, should_mirror,
                             nearest_landmark, snap_to_trace,
                             landmark_bounds)


# --------------------------------------------------------------------------- #
# Cursor picking (drag support)
# --------------------------------------------------------------------------- #
def test_grab_either_cursor():
    cur = [(50, 60), (20, 90)]
    assert nearest_cursor(cur, 50, 60) == 0        # white, exact
    assert nearest_cursor(cur, 20, 90) == 1        # yellow, exact
    assert nearest_cursor(cur, 23, 94) == 1        # yellow, nearby
    assert nearest_cursor(cur, 56, 65) == 0        # white, nearby


def test_empty_space_returns_none():
    cur = [(50, 60), (20, 90)]
    assert nearest_cursor(cur, 80, 20) is None
    assert nearest_cursor(cur, 50, 71) is None     # just outside radius 10
    assert nearest_cursor(cur, 50, 69) == 0        # just inside


def test_overlapping_cursors_pick_closest():
    cur = [(40, 40), (44, 44)]
    assert nearest_cursor(cur, 40, 41) == 0
    assert nearest_cursor(cur, 45, 45) == 1


def test_unset_cursor_is_skipped():
    assert nearest_cursor([None, (30, 30)], 30, 30) == 1


# --------------------------------------------------------------------------- #
# Trace normalisation
# --------------------------------------------------------------------------- #
def _synthetic():
    """Square transients on a flat baseline plus a huge late artefact."""
    t = np.zeros(2000)
    beats = np.arange(100, 1900, 145)
    for b in beats:
        t[b:b + 40] += 1.0
    t[1950:1960] = 50.0
    return t, beats


def test_beat_scaling_is_artefact_immune():
    t, beats = _synthetic()
    scaled = normalise_trace(t, beats=beats)
    # a real beat still reaches ~1 despite the 50x artefact
    assert abs(scaled[beats[3]] - 1.0) < 0.15


def test_naive_scaling_would_crush_the_signal():
    t, beats = _synthetic()
    naive = (t - t.min()) / (t.max() - t.min())
    assert naive[beats[3]] < 0.1          # this is what we are avoiding


def test_baseline_sits_near_zero():
    t, beats = _synthetic()
    scaled = normalise_trace(t, beats=beats)
    assert abs(np.median(scaled[50:90])) < 0.15


def test_flat_trace_does_not_blow_up():
    flat = np.full(500, 3.14)
    out = normalise_trace(flat)
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 0.0)


# --------------------------------------------------------------------------- #
# ROI masks
# --------------------------------------------------------------------------- #


def test_circle_mask_area_and_centre():
    m = ellipse_mask((100, 128), cy=50, cx=60, ry=10, rx=10)
    assert m[50, 60]                      # centre inside
    assert not m[50, 75]                  # 15 px away, outside
    # area within 5 % of pi r^2
    assert abs(m.sum() - np.pi * 100) / (np.pi * 100) < 0.05


def test_ellipse_mask_is_anisotropic():
    m = ellipse_mask((100, 128), cy=50, cx=60, ry=5, rx=20)
    assert m[50, 78]                      # far along x, inside
    assert not m[58, 60]                  # short along y, outside


def test_polygon_mask_square():
    verts = [(10, 10), (30, 10), (30, 30), (10, 30)]      # (x, y)
    m = polygon_mask((50, 50), verts)
    assert m[20, 20]                      # inside
    assert not m[5, 5]                    # outside
    assert 300 < m.sum() < 500            # ~20x20


def test_polygon_mask_rejects_degenerate():
    m = polygon_mask((50, 50), [(1, 1), (2, 2)])
    assert m.sum() == 0


def test_masks_match_requested_shape():
    assert ellipse_mask((100, 128), 50, 60, 8, 8).shape == (100, 128)
    assert polygon_mask((100, 128), [(1, 1), (9, 1), (9, 9)]).shape == (100, 128)


# --------------------------------------------------------------------------- #
# Camera alignment
# --------------------------------------------------------------------------- #
def _asymmetric_image():
    rng = np.random.default_rng(0)
    img = rng.random((40, 60))
    img[:, :20] += 3.0            # bright on the left only
    return img


def test_identical_views_need_no_mirror():
    img = _asymmetric_image()
    straight, mirrored = image_alignment(img, img)
    assert straight > mirrored
    assert should_mirror(img, img) is False


def test_flipped_view_needs_mirror():
    img = _asymmetric_image()
    straight, mirrored = image_alignment(img, img[:, ::-1])
    assert mirrored > straight
    assert should_mirror(img, img[:, ::-1]) is True


def test_alignment_handles_shape_mismatch():
    a = np.zeros((10, 10))
    b = np.zeros((10, 12))
    assert all(np.isnan(v) for v in image_alignment(a, b))
    assert should_mirror(a, b) is False


# --------------------------------------------------------------------------- #
# APD is measured over the whole transient, not clipped to the drawn box
# (matches OMAP2014: the selection picks the beat, repolarisation is followed
# past a narrow selection instead of producing missing points).
# --------------------------------------------------------------------------- #
def _synthetic_beats(cl=150, n=8, apd80=110, fps=1000.0):
    """Action-potential-like transients: fast rise, exponential-ish decay."""
    import numpy as np
    T = cl * (n + 1)
    t = np.arange(T, dtype=float)
    sig = np.zeros(T)
    tau = apd80 / 1.6                      # decay so ~80% recovery near apd80
    for k in range(1, n + 1):
        onset = k * cl
        seg = np.arange(0, cl)
        ap = np.where(seg < 3, seg / 3.0, np.exp(-(seg - 3) / tau))
        sig[onset:onset + cl] += ap[:min(cl, T - onset)]
    return sig, cl


def test_apd_from_extended_search_is_box_width_independent():
    """A tight selection and a wide one must give the same APD80 and both be
    defined -- this is the behaviour that removed the missing points."""
    import numpy as np
    from omap import analysis

    sig, cl = _synthetic_beats(cl=150, apd80=110)
    fps = 1000.0
    # one 'pixel'
    class Proc:
        pass
    proc = Proc()
    proc.dff = sig[:, None, None].astype("float32")
    proc.mask = np.ones((1, 1), bool)
    proc.fps = fps
    proc.frame_interval_ms = 1000.0 / fps
    proc.rest_level = np.zeros((1, 1), "float32")

    beat = 3 * cl                          # a beat well inside the trace
    def apd80(post_ms, post_search_ms):
        mr = analysis.compute_maps(proc, beat, pre_ms=40, post_ms=post_ms,
                                   levels=(80,), compute_tau=False,
                                   post_search_ms=post_search_ms,
                                   baseline=np.zeros(1))
        return float(mr.apd[80][0, 0])

    narrow = apd80(post_ms=30, post_search_ms=cl * 0.98)   # tight box
    wide = apd80(post_ms=cl * 0.98, post_search_ms=cl * 0.98)
    assert np.isfinite(narrow), "tight selection produced a blank APD"
    assert np.isfinite(wide)
    assert abs(narrow - wide) < 3.0, \
        f"APD depends on box width: {narrow:.1f} vs {wide:.1f}"


def test_clipped_search_would_blank_a_tight_box():
    """Confirms the mechanism: without the extended search a tight box has no
    repolarisation crossing and returns NaN."""
    import numpy as np
    from omap import analysis
    sig, cl = _synthetic_beats(cl=150, apd80=110)

    class Proc:
        pass
    proc = Proc()
    proc.dff = sig[:, None, None].astype("float32")
    proc.mask = np.ones((1, 1), bool)
    proc.fps = 1000.0
    proc.frame_interval_ms = 1.0
    proc.rest_level = np.zeros((1, 1), "float32")

    mr = analysis.compute_maps(proc, 3 * cl, pre_ms=40, post_ms=30,
                               levels=(80,), compute_tau=False,
                               baseline=np.zeros(1))   # no extended search
    assert not np.isfinite(mr.apd[80][0, 0]), \
        "a 30 ms box should not reach 80% repolarisation without extension"


# --------------------------------------------------------------------------- #
# A duration must never run into the next beat
#
# The failure this guards against: at a 100 ms cycle length the calcium
# transient has not relaxed to 20 % of its amplitude before the next release,
# so there is no CaTD80 crossing on its own beat.  The extended search then
# found the crossing on the *following* transient's decay and reported ~99 ms
# -- a value that looks like a measurement, sits just under the cycle length,
# and inverts restitution (CaTD is supposed to shorten as the rate rises).
# --------------------------------------------------------------------------- #
def _unrelaxed_beats(cl=100, n=12, tau=55.0):
    """A fast-paced train whose transients barely relax inside the cycle.

    Each beat is added onto the residue of the last, so the diastolic floor
    rises and 80 % recovery is reached only just before the next upstroke --
    or not at all.  ``tau=55`` at ``cl=100`` is the interesting case: the
    unguarded search finds a crossing at ~92 ms, i.e. 92 % of the cycle.
    """
    import numpy as np
    T = cl * (n + 1)
    sig = np.zeros(T, dtype=float)
    for k in range(1, n + 1):
        onset = k * cl
        seg = np.arange(0, T - onset, dtype=float)
        rise = np.clip(seg / 4.0, 0.0, 1.0)
        sig[onset:] += rise * np.exp(-np.maximum(seg - 4.0, 0.0) / tau)
    return sig, cl


def _pixel_proc(sig, fps=1000.0):
    import numpy as np

    class Proc:
        pass
    proc = Proc()
    proc.dff = sig[:, None, None].astype("float32")
    proc.mask = np.ones((1, 1), bool)
    proc.fps = fps
    proc.frame_interval_ms = 1000.0 / fps
    proc.rest_level = np.full((1, 1), np.percentile(sig, 5), "float32")
    return proc


def _one_pixel_duration(sig, cl, lvl, guard):
    """CaTD at ``lvl`` for the single pixel, with and without the guard."""
    import numpy as np
    from omap import analysis

    P = sig[6 * cl - 40:6 * cl + int(cl * 0.98)][:, None].astype(float)
    base = np.percentile(sig, 5) * np.ones(1)
    peak = np.array([int(np.argmax(P[:80, 0]))])
    pv = P[peak, [0]]
    amp = pv - base
    thresh = pv - (lvl / 100.0) * amp
    up = np.array([max(peak[0] - 4, 0)])
    if not guard:
        return analysis._apd_vectorised(P, up, peak, thresh, 1.0)[0]
    return analysis._apd_vectorised(
        P, up, peak, thresh, 1.0,
        end_idx=analysis.decay_end_index_vec(P, peak, amp), cl_ms=cl)[0]


def test_unguarded_search_reports_almost_a_whole_cycle():
    """The bug, reproduced: without the guard the crossing on the next beat is
    reported as a duration filling 92 % of the cycle."""
    import numpy as np
    sig, cl = _unrelaxed_beats(cl=100, tau=55.0)
    bad = _one_pixel_duration(sig, cl, 80, guard=False)
    assert np.isfinite(bad) and bad > 0.9 * cl, \
        f"synthetic no longer reproduces the failure (got {bad})"


def test_guard_rejects_the_cycle_filling_duration():
    import numpy as np
    sig, cl = _unrelaxed_beats(cl=100, tau=55.0)
    good = _one_pixel_duration(sig, cl, 80, guard=True)
    assert not np.isfinite(good), \
        f"a duration of {good:.1f} ms at CL {cl} ms must not be reported"


def test_no_duration_ever_approaches_the_cycle_length():
    """The invariant, stated directly: nothing may be reported above 90 % of CL."""
    import numpy as np
    from omap import analysis

    for tau in (45.0, 50.0, 55.0, 65.0, 90.0):
        sig, cl = _unrelaxed_beats(cl=100, tau=tau)
        for lvl in (50, 80, 90):
            v = _one_pixel_duration(sig, cl, lvl, guard=True)
            assert (not np.isfinite(v)) or v <= analysis.DUR_CL_FRAC * cl, \
                f"tau={tau} level={lvl}: reported {v:.1f} ms at CL {cl} ms"


def test_guard_leaves_a_well_relaxed_transient_alone():
    """A transient that does recover in time must still be measured, and its
    value must not move: the guard rejects, it never adjusts."""
    import numpy as np
    sig, cl = _unrelaxed_beats(cl=100, tau=45.0)
    raw = _one_pixel_duration(sig, cl, 80, guard=False)
    kept = _one_pixel_duration(sig, cl, 80, guard=True)
    assert np.isfinite(kept) and abs(kept - raw) < 1e-9, \
        f"guard changed a valid measurement: {raw} -> {kept}"


def test_relaxing_transient_is_still_measured_through_compute_maps():
    """End to end: the guard must not blank a normal beat."""
    import numpy as np
    from omap import analysis

    sig, cl = _synthetic_beats(cl=150, apd80=110)
    proc = _pixel_proc(sig)
    mr = analysis.compute_maps(proc, 3 * cl, pre_ms=40, post_ms=cl * 0.98,
                               levels=(80,), compute_tau=False,
                               post_search_ms=cl * 0.98,
                               baseline=np.zeros(1), cycle_length_ms=cl)
    v = mr.apd[80][0, 0]
    assert np.isfinite(v) and 80 < v < 135, f"good beat blanked or wrong: {v}"
    assert mr.flags[80]["n_over_cl"] == 0


def test_compute_maps_rejects_and_attributes_the_bad_point():
    """End to end through the map path.  With each beat's own diastolic level
    as baseline the unrelaxed synthetic is measured normally (the old ~93 ms
    CaTD80 at a 100 ms cycle came from a whole-recording baseline); a baseline
    lowered by hand still reaches near the cycle length, and the guard drops
    that point and counts it."""
    import numpy as np
    from omap import analysis

    sig, cl = _unrelaxed_beats(cl=100, tau=57.0)
    proc = _pixel_proc(sig)
    kw = dict(pre_ms=40, post_ms=cl * 0.98, levels=(80,), compute_tau=False,
              post_search_ms=cl * 0.98)

    local = analysis.compute_maps(proc, 6 * cl, cycle_length_ms=cl, **kw)
    v = local.apd[80][0, 0]
    assert np.isfinite(v) and v < analysis.DUR_CL_FRAC * cl, v

    low = dict(kw, baseline_offset=-0.24)
    unguarded = analysis.compute_maps(proc, 6 * cl, **low)
    assert unguarded.apd[80][0, 0] > analysis.DUR_CL_FRAC * cl, \
        "synthetic no longer reproduces the near-cycle-length reading"

    guarded = analysis.compute_maps(proc, 6 * cl, cycle_length_ms=cl, **low)
    assert not np.isfinite(guarded.apd[80][0, 0])
    st = guarded.flags[80]
    assert st["n_total"] == 1 and st["n_over_cl"] == 1, \
        f"a blanked point must be attributed to a reason: {st}"


# --------------------------------------------------------------------------- #
# An activation time requires an upstroke to have been seen
#
# ``argmax`` on dF/dt always returns something.  On a pixel whose trace is the
# decaying tail of the previous beat, it returns whichever frame noise made
# steepest -- and because the map is normalised by subtracting its minimum,
# one bogus early pixel drags the origin of the whole map with it.
# --------------------------------------------------------------------------- #
def _two_pixel_proc(good_col, dead_col, fps=1000.0):
    import numpy as np

    class Proc:
        pass
    proc = Proc()
    stack = np.stack([good_col, dead_col], axis=1)[:, :, None]
    proc.dff = stack.astype("float32")           # (T, 2, 1): two pixels
    proc.mask = np.ones((2, 1), bool)
    proc.fps = fps
    proc.frame_interval_ms = 1000.0 / fps
    proc.rest_level = np.zeros((2, 1), "float32")
    return proc


def _decaying_tail(n, start=0.9, tau=70.0):
    """No upstroke at all: the tail of a beat that fired before the window."""
    import numpy as np
    return start * np.exp(-np.arange(n, dtype=float) / tau)


def test_a_pixel_with_no_upstroke_gets_no_activation_time():
    import numpy as np
    from omap import analysis

    sig, cl = _synthetic_beats(cl=150, apd80=110)
    dead = _decaying_tail(sig.size)
    proc = _two_pixel_proc(sig, dead)
    mr = analysis.compute_maps(proc, 3 * cl, pre_ms=40, post_ms=cl * 0.95,
                               levels=(80,), compute_tau=False)
    assert np.isfinite(mr.activation[0, 0]), "the real upstroke was rejected"
    assert not np.isfinite(mr.activation[1, 0]), \
        "a monotonically decaying pixel cannot have an activation time"
    f = mr.flags["activation"]
    assert f["n_kept"] == 1 and f["n_total"] == 2


def _noise_only(n, seed=11, sd=0.02):
    """A flat pixel: no beat, so the steepest frame is whatever noise won.

    Its dF/dt max *is* positive, so only the noise-relative test can catch it
    -- this is the pixel the tunable threshold exists for.
    """
    import numpy as np
    return np.random.default_rng(seed).normal(0.5, sd, n)


def test_a_rejected_pixel_does_not_move_the_maps_zero():
    """The point of rejecting: a bogus early pixel used to define time zero,
    shifting every other pixel and inflating the reported spread."""
    import numpy as np
    from omap import analysis

    sig, cl = _synthetic_beats(cl=150, apd80=110)
    proc = _two_pixel_proc(sig, _noise_only(sig.size))
    kw = dict(pre_ms=40, post_ms=cl * 0.95, levels=(80,), compute_tau=False)

    lax = analysis.compute_maps(proc, 3 * cl, min_upstroke_snr=-1e9, **kw)
    strict = analysis.compute_maps(proc, 3 * cl, min_upstroke_snr=3.0, **kw)
    both = lax.activation[np.isfinite(lax.activation)]
    kept = strict.activation[np.isfinite(strict.activation)]
    assert both.size == 2, "the lax setting should have kept the noisy pixel"
    assert kept.size == 1, "the noisy pixel should have been rejected"
    assert kept[0] == 0.0, "the earliest surviving pixel must define zero"
    assert both.max() - both.min() > kept.max() - kept.min(), \
        "the bogus pixel should have inflated the spread"


def test_the_noise_test_is_a_knob_but_the_others_are_not():
    """``min_upstroke_snr`` governs only the noise-relative test.  A pixel with
    no rise at all is rejected whatever it is set to: there is no threshold at
    which a monotonically decaying trace has an activation time."""
    import numpy as np
    from omap import analysis

    sig, cl = _synthetic_beats(cl=150, apd80=110)
    kw = dict(pre_ms=40, post_ms=cl * 0.95, levels=(80,), compute_tau=False)

    noisy = analysis.compute_maps(_two_pixel_proc(sig, _noise_only(sig.size)),
                                  3 * cl, min_upstroke_snr=-1e9, **kw)
    assert noisy.flags["activation"]["n_kept"] == 2, \
        "lowering the threshold must bring the noisy pixel back"

    dead = analysis.compute_maps(
        _two_pixel_proc(sig, _decaying_tail(sig.size)), 3 * cl,
        min_upstroke_snr=-1e9, **kw)
    f = dead.flags["activation"]
    assert f["n_kept"] == 1, \
        "no threshold may give a decaying trace an activation time"
    assert f["n_at_window_edge"] + f["n_no_rise"] == 1, \
        "the rejection must be attributed to one of the untunable rules"


def test_a_clean_recording_is_left_alone():
    """Every pixel of a well-formed beat must survive the gate untouched."""
    import numpy as np
    from omap import analysis

    rng = np.random.default_rng(3)
    sig, cl = _synthetic_beats(cl=150, apd80=110)
    a = sig + rng.normal(0, 0.004, sig.size)
    b = sig + rng.normal(0, 0.004, sig.size)
    proc = _two_pixel_proc(a, b)
    kw = dict(pre_ms=40, post_ms=cl * 0.95, levels=(80,), compute_tau=False)
    lax = analysis.compute_maps(proc, 3 * cl, min_upstroke_snr=-1e9, **kw)
    strict = analysis.compute_maps(proc, 3 * cl, **kw)
    assert strict.flags["activation"]["n_kept"] == 2
    assert np.allclose(lax.activation, strict.activation, equal_nan=True), \
        "the gate changed a clean map"


# --------------------------------------------------------------------------- #
# Two-point conduction velocity
#
# Checked against a synthetic planar wave whose speed is known exactly, so the
# arithmetic is verified rather than merely plausible.
# --------------------------------------------------------------------------- #
def _planar_wave(ms_per_px=0.5, n=60):
    """Activation times of a flat wavefront travelling along +x."""
    import numpy as np
    yy, xx = np.mgrid[0:n, 0:n]
    return ms_per_px * xx


def test_cv_along_the_wave_matches_the_analytic_speed():
    import numpy as np
    from omap import analysis
    # 0.5 ms per pixel => 2 px/ms; at 0.35 mm/px that is 0.7 mm/ms = 70 cm/s
    r = analysis.two_point_cv(_planar_wave(), (30, 10), (30, 50),
                              pixel_size_mm=0.35)
    assert r.ok
    assert abs(r.speed_cm_s - 70.0) < 1e-6, r.speed_cm_s
    assert abs(r.dt_ms - 20.0) < 1e-9
    assert abs(r.distance_mm - 14.0) < 1e-9
    assert abs(r.misalignment_deg) < 1e-6, "a line along +x is aligned"
    assert not r.warnings


def test_cv_is_independent_of_the_order_the_points_are_picked():
    from omap import analysis
    w = _planar_wave()
    a = analysis.two_point_cv(w, (30, 10), (30, 50), pixel_size_mm=0.35)
    b = analysis.two_point_cv(w, (30, 50), (30, 10), pixel_size_mm=0.35)
    assert abs(a.speed_cm_s - b.speed_cm_s) < 1e-9
    assert abs(a.misalignment_deg - b.misalignment_deg) < 1e-6


def test_cv_across_the_wavefront_is_refused_not_reported_as_infinite():
    """Perpendicular to propagation every point activates together: the speed
    is not large, it is undefined, and must not be reported as a number."""
    import numpy as np
    from omap import analysis
    r = analysis.two_point_cv(_planar_wave(), (10, 30), (50, 30),
                              pixel_size_mm=0.35)
    assert not r.ok and not np.isfinite(r.speed_cm_s)
    assert any("same frame" in w for w in r.warnings)


def test_an_oblique_line_over_reads_and_says_so():
    """The failure this tool invites: 45 degrees off reads sqrt(2) too fast."""
    from omap import analysis
    r = analysis.two_point_cv(_planar_wave(), (10, 10), (50, 50),
                              pixel_size_mm=0.35)
    assert r.ok
    assert abs(r.speed_cm_s - 70.0 * 2 ** 0.5) < 1e-6
    assert abs(r.misalignment_deg - 45.0) < 1e-6
    assert abs(r.speed_along_wavefront_cm_s - 70.0) < 1e-6, \
        "the along-propagation correction must recover the true speed"
    assert any("off the local direction" in w for w in r.warnings), \
        "an oblique measurement must be flagged, not quietly returned"


def test_cv_scales_linearly_with_the_pixel_size():
    """Every velocity rides on a number the recording does not contain."""
    from omap import analysis
    w = _planar_wave()
    a = analysis.two_point_cv(w, (30, 10), (30, 50), pixel_size_mm=0.35)
    b = analysis.two_point_cv(w, (30, 10), (30, 50), pixel_size_mm=0.70)
    assert abs(b.speed_cm_s - 2 * a.speed_cm_s) < 1e-9


def test_cv_refuses_a_point_with_no_activation_time():
    import numpy as np
    from omap import analysis
    w = _planar_wave().copy()
    w[30, 50] = np.nan                       # a rejected pixel
    r = analysis.two_point_cv(w, (30, 10), (30, 50), pixel_size_mm=0.35)
    assert not r.ok
    assert any("no activation time" in m for m in r.warnings)


def test_cv_reports_the_frame_quantisation_bracket():
    """Activation times are whole frames, so a short Δt is barely measured at
    all -- quoting three figures from it implies precision that is not there."""
    import numpy as np
    from omap import analysis
    # 0.15 ms/px over 20 px = 3 ms: three frames
    r = analysis.two_point_cv(_planar_wave(ms_per_px=0.15), (30, 20), (30, 40),
                              pixel_size_mm=0.35)
    assert r.ok and abs(r.dt_ms - 3.0) < 1e-9
    assert r.speed_lo_cm_s < r.speed_cm_s < r.speed_hi_cm_s
    assert r.speed_hi_cm_s / r.speed_lo_cm_s > 1.9, \
        "±1 frame on a 3-frame difference is a factor-of-two uncertainty"
    assert any("±1 frame" in w for w in r.warnings)

    # a long, well-resolved separation must not be flagged
    long = analysis.two_point_cv(_planar_wave(), (30, 10), (30, 50),
                                 pixel_size_mm=0.35)
    assert not any("±1 frame" in w for w in long.warnings)
    assert long.speed_hi_cm_s / long.speed_lo_cm_s < 1.15


def test_a_line_against_the_propagation_direction_is_not_corrected():
    """Past 90 degrees the wave appears to run against the order of the two
    points; projecting onto that is meaningless, so no corrected figure is
    offered -- the disagreement is the finding."""
    import numpy as np
    from omap import analysis
    w = _planar_wave()
    # a patch whose local gradient points the other way: two wavefronts meeting
    w[:, 40:] = 20.0 - 0.5 * (np.mgrid[0:60, 0:60][1][:, 40:] - 40)
    r = analysis.two_point_cv(w, (30, 44), (30, 56), pixel_size_mm=0.35)
    if np.isfinite(r.misalignment_deg) and r.misalignment_deg > 90:
        assert not np.isfinite(r.speed_along_wavefront_cm_s), \
            "no along-propagation figure may be offered past 90 degrees"
        assert any("disagrees" in m for m in r.warnings)


def test_cv_sample_radius_uses_the_neighbourhood_median():
    import numpy as np
    from omap import analysis
    w = _planar_wave()
    w[30, 50] = 999.0                        # one wild pixel at the far end
    single = analysis.two_point_cv(w, (30, 10), (30, 50), pixel_size_mm=0.35)
    smooth = analysis.two_point_cv(w, (30, 10), (30, 50), pixel_size_mm=0.35,
                                   sample_radius=2)
    assert single.dt_ms > 900, "the single pixel should have been believed"
    assert abs(smooth.dt_ms - 20.0) < 1.0, \
        "the median over the neighbourhood should ignore the wild pixel"


def test_decay_end_vec_matches_the_scalar_version():
    import numpy as np
    from omap import analysis

    rng = np.random.default_rng(0)
    sig, cl = _synthetic_beats(cl=150, apd80=110)
    cols = []
    for _ in range(6):
        cols.append(sig[300:600] + rng.normal(0, 0.01, 300))
    P = np.column_stack(cols)
    peak = np.array([int(np.argmax(c[:60])) for c in P.T])
    amp = P[peak, np.arange(P.shape[1])] - np.percentile(P, 5, axis=0)
    vec = analysis.decay_end_index_vec(P, peak, amp)
    for j in range(P.shape[1]):
        scalar = analysis.decay_end_index(P[:, j], int(peak[j]), float(amp[j]))
        assert abs(int(vec[j]) - scalar) <= 1, \
            f"col {j}: vectorised {vec[j]} vs scalar {scalar}"


def test_analyse_trace_rejects_a_cycle_filling_duration():
    import numpy as np
    from omap import analysis

    for tau in (55.0, 65.0, 90.0):
        sig, cl = _unrelaxed_beats(cl=100, tau=tau)
        win = sig[6 * cl - 40:7 * cl - 40]
        p = analysis.analyse_trace(win, 1000.0, levels=(80,),
                                   cycle_length_ms=cl)
        assert (not np.isfinite(p.apd80_ms)) or \
            p.apd80_ms <= analysis.DUR_CL_FRAC * cl, \
            f"tau={tau}: analyse_trace reported {p.apd80_ms:.1f} ms at CL {cl}"


def test_calcium_kinetics_explains_a_rejected_level():
    """A blank must come with a reason: silently missing numbers send people
    looking for a bug in the recording rather than in the pacing rate."""
    import numpy as np
    from omap import calcium

    sig, cl = _unrelaxed_beats(cl=100, tau=65.0)
    win = sig[6 * cl - 40:7 * cl - 40]
    p = calcium.analyse_ca_transient(win, 1000.0, levels=(50, 80),
                                     cycle_length_ms=cl)
    assert not np.isfinite(p.cad.get(80, np.nan)) or \
        p.cad[80] <= analysis_dur_frac() * cl
    assert p.warnings, "a rejected CaD must be explained, not silently blank"


def analysis_dur_frac():
    from omap import analysis
    return analysis.DUR_CL_FRAC


def test_a_hand_placed_landmark_overrules_the_guard():
    """Dragging a landmark is a deliberate act and must win."""
    import numpy as np
    from omap import calcium

    sig, cl = _unrelaxed_beats(cl=100, tau=55.0)
    win = sig[6 * cl - 40:7 * cl - 40]
    p = calcium.analyse_ca_transient(win, 1000.0, levels=(80,),
                                     cycle_length_ms=cl,
                                     manual={"CaD80": 95.0})
    assert np.isfinite(p.cad[80]), \
        "a CaD80 the user placed by hand must not be thrown away"


# --------------------------------------------------------------------------- #
# Dragging kinetics landmarks
# --------------------------------------------------------------------------- #
_MARKS = {"t0": (10.0, 0.05), "peak": (40.0, 1.0),
          "10%": (14.0, 0.10), "90%": (34.0, 0.90),
          "CaD50": (90.0, 0.50), "CaD80": (120.0, 0.20)}


def test_grab_the_landmark_under_the_pointer():
    # spans: 200 ms and 1.0 units, radius 5% of each
    assert nearest_landmark(_MARKS, 40.0, 1.0, 200.0, 1.0) == "peak"
    assert nearest_landmark(_MARKS, 92.0, 0.52, 200.0, 1.0) == "CaD50"


def test_empty_space_grabs_nothing():
    assert nearest_landmark(_MARKS, 70.0, 0.9, 200.0, 1.0) is None
    assert nearest_landmark({}, 40.0, 1.0, 200.0, 1.0) is None


def test_height_separates_landmarks_that_share_a_time():
    marks = {"a": (50.0, 0.9), "b": (50.0, 0.2)}
    assert nearest_landmark(marks, 50.0, 0.87, 200.0, 1.0) == "a"
    assert nearest_landmark(marks, 50.0, 0.23, 200.0, 1.0) == "b"


def test_unmeasured_landmarks_are_not_grabbable():
    marks = dict(_MARKS, CaD90=(float("nan"), float("nan")))
    assert nearest_landmark(marks, 40.0, 1.0, 200.0, 1.0) == "peak"


def test_dragging_follows_the_waveform():
    t = np.arange(100, dtype=float)
    y = np.sin(t / 10.0)
    tm, val = snap_to_trace(t, y, 33.4)
    assert abs(tm - 33.4) < 1e-9
    assert abs(val - np.interp(33.4, t, y)) < 1e-9


def test_dragging_stops_at_the_ends_of_the_trace():
    t = np.arange(50, dtype=float)
    y = t * 2
    assert snap_to_trace(t, y, -20.0)[0] == 0.0
    assert snap_to_trace(t, y, 999.0)[0] == 49.0


def test_landmark_order_is_preserved_while_dragging():
    """A foot cannot be dragged past the peak, nor a CaD before it."""
    lo, hi = landmark_bounds("t0", _MARKS, 0.0, 200.0)
    assert (lo, hi) == (0.0, 40.0)
    lo, hi = landmark_bounds("CaD50", _MARKS, 0.0, 200.0)
    assert lo == 40.0 and hi == 200.0
    lo, hi = landmark_bounds("90%", _MARKS, 0.0, 200.0)
    assert (lo, hi) == (10.0, 40.0)          # inside the upstroke
    # and the bound follows the anchor: move the peak, the foot may go further
    moved = dict(_MARKS, peak=(80.0, 1.0))
    assert landmark_bounds("t0", moved, 0.0, 200.0)[1] == 80.0


def test_bounds_survive_a_missing_anchor():
    lo, hi = landmark_bounds("CaD90", {"peak": (float("nan"), 1.0)}, 0.0, 200.0)
    assert lo == 200.0 or (lo, hi) == (200.0, 200.0)
    lo, hi = landmark_bounds("t0", {}, 0.0, 200.0)
    assert (lo, hi) == (0.0, 200.0)


def test_a_landmark_snaps_inside_its_bounds():
    t = np.arange(200, dtype=float)
    y = np.zeros(200)
    tm, _ = snap_to_trace(t, y, 5.0, bounds=(40.0, 199.0))   # dragged too far left
    assert tm == 40.0


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError:
                failures += 1
                print(f"FAIL {name}")
    print("ALL PASSED" if not failures else f"{failures} FAILED")
    sys.exit(1 if failures else 0)
