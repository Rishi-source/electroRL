"""Degradation model (paper Eq. 6-10).

Three coupled mechanisms:
  - Chemical (QA depletion via Hofmann elimination, Arrhenius temperature kinetics)
  - Mechanical (Miner's-rule fatigue from start-stop swelling cycles)
  - Reversible bubble accumulation (recoverable via voltage cycling)

Composite SOH is the linear weighted combination (Eq. 10). Episode terminates
when SOH < SOH_eol (paper §MDP, default 0.85).
"""

from __future__ import annotations

import math
import numpy as np

from .constants import R_GAS, DegradationParams, DegradationState


def chemical_rate_constant(T: float, p: DegradationParams) -> float:
    """Eq. 7 — Arrhenius. Returns L/(mol*h)."""
    return p.A_chem * math.exp(-p.Ea_chem / (R_GAS * max(T, 200.0)))


def update_chemical(state: DegradationState, T: float, dt_h: float, p: DegradationParams) -> None:
    """Eq. 6 — pseudo-first-order kinetics, integrated analytically over dt_h.
       d[QA]/dt = -k * [QA] * [OH-]"""
    k = chemical_rate_constant(T, p)
    state.QA = state.QA * math.exp(-k * p.OH_conc * dt_h)
    if state.QA < 1e-9:
        state.QA = 1e-9


def update_mechanical(state: DegradationState, n_starts_in_dt: int, p: DegradationParams) -> None:
    """Eq. 8 — Miner's rule. Each start-stop event adds (sigma_swell/sigma_fail)^2."""
    if n_starts_in_dt <= 0:
        return
    eps_sw = p.eps_sw_coef * p.delta_lambda_per_cycle
    sigma_swell = p.E_m * eps_sw
    incr = n_starts_in_dt * (sigma_swell / max(p.sigma_fail, 1.0)) ** 2
    state.D_mech = min(1.0, state.D_mech + incr)
    state.n_starts += n_starts_in_dt


def bubble_loss_V(state: DegradationState, p: DegradationParams) -> float:
    """Eq. 9 — exponential saturation."""
    return p.k_b * (1.0 - math.exp(-state.bubble_age_h / max(p.tau_b, 1e-6)))


def update_bubble(
    state: DegradationState,
    dt_h: float,
    in_recovery: bool,
    p: DegradationParams,
) -> None:
    """Recovery instantly resets bubble_age; otherwise accumulates."""
    if in_recovery:
        state.bubble_age_h = 0.0
    else:
        state.bubble_age_h += dt_h


def composite_soh(state: DegradationState, p: DegradationParams) -> float:
    """Eq. 10 — composite SOH in [0,1] including reversible bubble loss.
    Used for the agent's observation and reward shaping."""
    chem = 1.0 - state.QA / max(p.QA_init, 1e-9)
    mech = state.D_mech
    rev = bubble_loss_V(state, p) / max(p.k_b, 1e-9)
    soh = 1.0 - p.alpha_c_chem * chem - p.alpha_m_mech * mech - p.alpha_r_bubble * rev
    return float(np.clip(soh, 0.0, 1.0))


def irreversible_soh(state: DegradationState, p: DegradationParams) -> float:
    """SOH excluding the reversible bubble term. Used for the EoL termination
    gate so that bubble saturation alone (which is recoverable) cannot trigger
    end-of-life. Renormalized so 1.0 = pristine and bubble does not enter."""
    chem = 1.0 - state.QA / max(p.QA_init, 1e-9)
    mech = state.D_mech
    # Renormalize the chem+mech weights so they sum to 1 in this view
    w_sum = max(p.alpha_c_chem + p.alpha_m_mech, 1e-9)
    soh = 1.0 - (p.alpha_c_chem / w_sum) * chem - (p.alpha_m_mech / w_sum) * mech
    return float(np.clip(soh, 0.0, 1.0))


def soh_factor_for_conductivity(state: DegradationState, p: DegradationParams) -> float:
    """Membrane conductivity scales with the chemical channel only.
       Returns multiplicative factor in (0, 1]."""
    return float(state.QA / max(p.QA_init, 1e-9))


def reset_state(p: DegradationParams) -> DegradationState:
    """Initial pristine degradation state at the start of an episode."""
    return DegradationState(
        QA=p.QA_init,
        D_mech=0.0,
        bubble_age_h=0.0,
        n_starts=0,
    )
