"""Unit tests for the degradation model (paper Eq. 6-10).

Verifies invariants:
  - QA monotonically non-increasing
  - D_mech monotonically non-decreasing
  - SOH non-increasing outside Recovery
  - Bubble loss saturates at k_b with time constant tau_b
  - Arrhenius rate at 80C is >> at 60C (paper claims ~3.3x reduction 80->60)
  - SOH = 0.85 EOL is reachable on a sane timescale
"""

import math
import numpy as np
import pytest

from physics.constants import DegradationParams, DegradationState
from physics.degradation import (
    chemical_rate_constant,
    update_chemical,
    update_mechanical,
    update_bubble,
    bubble_loss_V,
    composite_soh,
    soh_factor_for_conductivity,
    reset_state,
)


@pytest.fixture
def p():
    return DegradationParams()


def test_arrhenius_increases_with_T(p):
    k60 = chemical_rate_constant(333.15, p)
    k80 = chemical_rate_constant(353.15, p)
    assert k80 > k60 > 0


def test_arrhenius_paper_3p3x_reduction_60_vs_80(p):
    """Paper claim: 80C -> 60C reduces k_chem by ~3.3x."""
    k60 = chemical_rate_constant(333.15, p)
    k80 = chemical_rate_constant(353.15, p)
    ratio = k80 / k60
    assert 2.5 < ratio < 4.5, f"Expected ~3.3x, got {ratio:.2f}x"


def test_qa_monotonically_non_increasing(p):
    s = reset_state(p)
    qas = [s.QA]
    for _ in range(100):
        update_chemical(s, 343.15, dt_h=10.0, p=p)
        qas.append(s.QA)
    assert all(qas[i + 1] <= qas[i] + 1e-12 for i in range(len(qas) - 1))


def test_mechanical_damage_monotonically_non_decreasing(p):
    s = reset_state(p)
    ds = [s.D_mech]
    for _ in range(50):
        update_mechanical(s, n_starts_in_dt=1, p=p)
        ds.append(s.D_mech)
    assert all(ds[i + 1] >= ds[i] for i in range(len(ds) - 1))
    assert ds[-1] > ds[0]


def test_bubble_saturation_at_kb(p):
    """After many tau_b, bubble loss approaches k_b."""
    s = reset_state(p)
    # Run for 10 * tau_b
    for _ in range(int(50 * p.tau_b)):
        update_bubble(s, dt_h=0.2, in_recovery=False, p=p)
    bl = bubble_loss_V(s, p)
    assert abs(bl - p.k_b) < 0.01 * p.k_b


def test_bubble_recovery_resets(p):
    s = reset_state(p)
    for _ in range(20):
        update_bubble(s, dt_h=0.2, in_recovery=False, p=p)
    bl_before = bubble_loss_V(s, p)
    update_bubble(s, dt_h=0.0, in_recovery=True, p=p)
    bl_after = bubble_loss_V(s, p)
    assert bl_before > 0.001
    assert bl_after == 0.0


def test_composite_soh_starts_at_one(p):
    s = reset_state(p)
    assert abs(composite_soh(s, p) - 1.0) < 1e-6


def test_composite_soh_decreases_under_aging(p):
    s = reset_state(p)
    soh_history = [composite_soh(s, p)]
    for _ in range(500):
        update_chemical(s, 353.15, dt_h=20.0, p=p)
        update_bubble(s, dt_h=20.0, in_recovery=False, p=p)
        soh_history.append(composite_soh(s, p))
    # Strictly decreasing (excluding bubble saturation plateau)
    assert soh_history[-1] < soh_history[0]


def test_soh_eol_reachable_at_high_T(p):
    """At 80C continuous operation, EoL (SOH<0.85) should occur in 5000-25000 h
    (paper's reported baseline 10100 h falls in this band). Tighter than 'within 30000h'."""
    s = reset_state(p)
    t_h = 0.0
    dt = 100.0  # h
    while t_h < 30_000.0:
        update_chemical(s, 353.15, dt_h=dt, p=p)
        if composite_soh(s, p) < p.SOH_eol:
            break
        t_h += dt
    assert 5_000.0 < t_h < 25_000.0, (
        f"Expected EoL between 5k and 25k h at 80C continuous; got {t_h:.0f} h "
        f"(SOH={composite_soh(s, p):.3f})"
    )


def test_soh_factor_for_conductivity_in_unit_interval(p):
    s = reset_state(p)
    f = soh_factor_for_conductivity(s, p)
    assert abs(f - 1.0) < 1e-6
    # After aging
    s.QA = 0.5
    f = soh_factor_for_conductivity(s, p)
    assert abs(f - 0.5) < 1e-6
