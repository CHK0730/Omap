"""
t0 (foot of the upstroke) on a drifting diastole with a later undershoot --
the shape of an action potential where the window-wide 5th-percentile
baseline put t0 ~30 ms before the upstroke (APD tab, 2026-10).

Run:  python3 -m pytest tests/test_foot_t0.py -v
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omap import apd, calcium                                # noqa: E402

ONSET = 74.0


def _drifting_ap(rise_tau=1.5, n_pow=3, onset=ONSET):
    t = np.arange(0, 175, 1.0)
    # diastole drifting 0.11 -> 0.125 between 25 and 65 ms, then 0.117
    y = np.interp(t, [0, 25, 40, 65, 73, 175], [0.12, 0.112, 0.11, 0.125,
                                                0.117, 0.117])
    s = np.clip(t - onset, 0, None)
    up = (1 - np.exp(-s / rise_tau)) ** n_pow * np.exp(-s / 22.0)
    y = y + 0.92 * up / up.max() * (s > 0)
    # late undershoot to ~0.03 around 160 ms
    y -= 0.09 * np.exp(-((t - 160) / 12.0) ** 2)
    return t, y


def _old_t0(y, peak_idx):
    base = np.percentile(y, 5)
    amp = y[peak_idx] - base
    below = np.where(y[:peak_idx + 1] <= base + 0.05 * amp)[0]
    return float(below[-1]) if len(below) else 0.0


def test_apd_tab_t0_sits_at_the_upstroke():
    t, y = _drifting_ap()
    p = apd.analyse_ap(y, 1000.0)
    assert ONSET - 1 <= p.t0_ms <= ONSET + 3, p.t0_ms
    # the old definition is what the user saw: far too early
    assert _old_t0(y, int(round(p.peak_ms))) < ONSET - 15


def test_calcium_tab_t0_sits_at_the_upstroke():
    t, y = _drifting_ap(rise_tau=6.0)          # slow, calcium-like upstroke
    p = calcium.analyse_ca_transient(y, 1000.0)
    assert ONSET - 1 <= p.t0_ms <= ONSET + 6, p.t0_ms


def test_flat_baseline_unchanged():
    """With a flat diastole the local and the window baselines agree."""
    t = np.arange(400, dtype=float)
    y = np.full(t.size, 0.2)
    s = np.clip(t - 30, 0, None)
    y += 1.4 * (np.exp(-s / 90.0) - np.exp(-s / 8.0)) * (s > 0)
    p = calcium.analyse_ca_transient(y, 1000.0)
    assert 30.0 <= p.t0_ms <= 31.5, p.t0_ms


def test_upstroke_landmarks_stay_in_order_on_a_drift():
    t, y = _drifting_ap()
    for p in (apd.analyse_ap(y, 1000.0),
              calcium.analyse_ca_transient(y, 1000.0)):
        assert p.t0_ms < p.marks["10%"][0] < p.marks["90%"][0] < p.peak_ms
