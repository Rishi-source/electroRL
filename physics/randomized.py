"""Domain-randomized physics parameter sampler.

Returns a (ElectrochemParams, DegradationParams, A_chem_mult) tuple appropriate
for one episode given a task-id and an RNG. Multi-task overrides take precedence
over the DR draws.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

from .constants import (
    ElectrochemParams, DegradationParams,
    DR_PRIORS, MULTI_TASK_PARAMS, TASK_NAMES,
)


def _sample_normal(name: str, rng: np.random.Generator, override: dict, scale: float) -> float:
    """Sample value: override > N(mean, scale*std) drawn from DR_PRIORS."""
    if name in override:
        return float(override[name])
    mean, std = DR_PRIORS[name]
    return float(rng.normal(mean, scale * std))


def sample_episode_params(
    task_id: int,
    rng: np.random.Generator,
    dr_scale: float = 1.0,
) -> Tuple[ElectrochemParams, DegradationParams, float]:
    """Returns physics params for the episode plus the A_chem multiplier.

    dr_scale in [0,1] supports curriculum: 0 = nominal, 1 = full-width prior.
    """
    task_name = TASK_NAMES[int(task_id) % len(TASK_NAMES)]
    override = MULTI_TASK_PARAMS[task_name]

    Ea_chem = _sample_normal("Ea_chem", rng, override, dr_scale)
    log10_A = _sample_normal("log10_A_chem", rng, override, dr_scale)
    A_chem_base = 10.0 ** log10_A
    A_chem_mult = float(override.get("A_chem_mult", 1.0))

    Ea_kin_a = max(_sample_normal("Ea_kin_a", rng, override, dr_scale), 5_000.0)
    Ea_kin_c = max(_sample_normal("Ea_kin_c", rng, override, dr_scale), 5_000.0)
    log10_j0_a = _sample_normal("log10_j0_a_ref", rng, override, dr_scale)
    log10_j0_c = _sample_normal("log10_j0_c_ref", rng, override, dr_scale)
    R_contact = max(_sample_normal("R_contact", rng, override, dr_scale), 0.001)
    k_b = max(_sample_normal("k_b", rng, override, dr_scale), 1e-3)
    tau_b = max(_sample_normal("tau_b", rng, override, dr_scale), 0.5)
    E_m = max(_sample_normal("E_m", rng, override, dr_scale), 50e6)
    sigma_fail = max(_sample_normal("sigma_fail", rng, override, dr_scale), 5e6)

    p_e = ElectrochemParams(
        j0_a_ref=10.0 ** log10_j0_a,
        j0_c_ref=10.0 ** log10_j0_c,
        Ea_kin_a=Ea_kin_a,
        Ea_kin_c=Ea_kin_c,
    )
    # Override R_contact via cell geometry must happen at env level, not here
    # (we return only physics params; geometry is a separate object).
    p_e.R_contact_override = R_contact  # type: ignore[attr-defined]

    p_d = DegradationParams(
        A_chem=A_chem_base * A_chem_mult,
        Ea_chem=Ea_chem,
        k_b=k_b,
        tau_b=tau_b,
        E_m=E_m,
        sigma_fail=sigma_fail,
    )
    return p_e, p_d, A_chem_mult
