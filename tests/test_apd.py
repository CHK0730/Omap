"""
Unit tests for the action-potential kinetics (omap/apd.py).

The upstroke is described by its duration (10-90% rise time); no absolute
slope (dV/dt max) is reported because optical Vm is uncalibrated.

Run:  python tests/test_apd.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from omap import apd                                         # noqa: E402


def _ap(baseline=0.0, amp=1.0, upstroke_ms=2, tau=40.0, plateau_ms=20,
        foot=40, T=300):
    """Action potential: linear upstroke of known duration, then decay."""
    t = np.arange(T, dtype=float)
    y = np.full(T, baseline)
    for i in range(foot, foot + upstroke_ms):
        y[i] = baseline + amp * (i - foot + 1) / upstroke_ms
    y[foot + upstroke_ms:] = baseline + amp
    plateau = foot + upstroke_ms + plateau_ms
    tt = np.arange(T - plateau)
    y[plateau:] = baseline + amp * np.exp(-tt / tau)
    return y


def test_rise_time_reflects_upstroke_duration():
    """A slower upstroke gives a longer 10-90% rise time."""
    fast = apd.analyse_ap(_ap(upstroke_ms=2), 1000.0)
    slow = apd.analyse_ap(_ap(upstroke_ms=8), 1000.0)
    assert np.isfinite(fast.rise_time_ms) and np.isfinite(slow.rise_time_ms)
    assert slow.rise_time_ms > fast.rise_time_ms


def test_rise_time_is_amplitude_independent():
    """The 10-90% rise depends on the upstroke shape, not its height."""
    small = apd.analyse_ap(_ap(amp=0.3, upstroke_ms=4), 1000.0)
    big = apd.analyse_ap(_ap(amp=1.5, upstroke_ms=4), 1000.0)
    assert abs(small.rise_time_ms - big.rise_time_ms) < 1.0


def test_no_dvdt_field_is_reported():
    """dV/dt max was removed on purpose (uncalibrated optical signal)."""
    p = apd.analyse_ap(_ap(), 1000.0)
    for gone in ("dvdt_max", "dvdt_max_norm", "dvdt_max_mv_ms",
                 "assumed_amplitude_mv", "dvdt_curve"):
        assert gone not in p.__dataclass_fields__, f"{gone} should be removed"
    names = [r[0] for r in apd.params_table(p)]
    assert not any("dV/dt" in n for n in names), "dV/dt row still in table"


def test_activation_is_on_the_upstroke():
    p = apd.analyse_ap(_ap(foot=40, upstroke_ms=2), 1000.0)
    assert 39 <= p.activation_ms <= 44


def test_apd_levels_are_ordered():
    p = apd.analyse_ap(_ap(), 1000.0)
    assert p.apd[30] < p.apd[50] < p.apd[80] < p.apd[90]


def test_ttp_positive():
    p = apd.analyse_ap(_ap(), 1000.0)
    assert p.ttp_ms > 0


def test_flat_trace_returns_empty():
    p = apd.analyse_ap(np.full(200, 0.5), 1000.0)
    assert not np.isfinite(p.rise_time_ms)


def test_params_table_has_upstroke_and_apd_rows():
    p = apd.analyse_ap(_ap(), 1000.0)
    names = [r[0] for r in apd.params_table(p)]
    assert any(n.startswith("Upstroke duration") for n in names)
    for lvl in ("APD30", "APD80", "APD90"):
        assert lvl in names


def test_moving_activation_shifts_every_apd():
    y = _ap()
    auto = apd.analyse_ap(y, 1000.0)
    moved = auto.activation_ms + 5.0
    p = apd.analyse_ap(y, 1000.0, manual={"activation": moved})
    assert abs(p.activation_ms - moved) < 1e-6
    for lvl in (30, 50, 80, 90):
        assert abs(p.apd[lvl] - (auto.apd[lvl] - 5.0)) < 0.5, lvl


def test_a_hand_placed_apd_crossing_is_used_verbatim():
    y = _ap()
    auto = apd.analyse_ap(y, 1000.0)
    target = auto.activation_ms + auto.apd[80] + 12.0
    p = apd.analyse_ap(y, 1000.0, manual={"APD80": target})
    assert abs((p.activation_ms + p.apd[80]) - target) < 1e-6
    assert abs(p.apd[50] - auto.apd[50]) < 1e-9      # the others are untouched


def test_every_landmark_has_a_mark_even_when_unmeasured():
    """A crossing that was never reached still needs a place on the plot,
    otherwise there is nothing to grab and correct."""
    p = apd.analyse_ap(_ap(), 1000.0)
    for nm in ("t0", "activation", "peak", "10%", "90%",
               "APD30", "APD50", "APD80", "APD90"):
        assert nm in p.marks, nm


def test_table_flags_hand_placed_rows():
    y = _ap()
    p = apd.analyse_ap(y, 1000.0, manual={"APD80": 200.0})
    rows = {r[0]: r[-1] for r in apd.params_table(p)}
    assert "manual" in rows["APD80"]
    assert rows["APD50"] == ""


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
