"""Physics-informed feasibility projection (paper §safety).

Three guards, applied in this order on every step:

  1. Temperature: T clipped to [313, 353] K.
  2. j_clipped = min(j_raw, 0.95 * j_L(T, c_KOH))   to stay below mass-transport limit.
  3. H2 crossover: while crossover_fraction(j, T, c_KOH) > 0.02 (2% LEL), reduce j by 10%.

Each guard reports a non-negative cost in info["cost"] proportional to the magnitude
of the violation pre-projection. The Lagrangian agent consumes those costs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from physics.constants import ElectrochemParams, ACTION_LOW, ACTION_HIGH
from physics.electrochem import limiting_current_density


@dataclass
class CostVector:
    """Per-step safety-cost telemetry from the projection layer.
    Each component = magnitude of the constraint violation BEFORE clipping."""
    cost_jL: float = 0.0           # excess j over 0.95 * j_L (pre-clip)
    cost_T:  float = 0.0           # excess T outside [313, 353] (pre-clip)
    cost_crossover: float = 0.0    # excess H2 crossover over 2% LEL (pre-clip)

    def as_tuple(self) -> Tuple[float, float, float]:
        """Order: (cost_crossover, cost_jL, cost_T) — matches Lagrangian indexing."""
        return (self.cost_crossover, self.cost_jL, self.cost_T)


## H2-crossover parametric model — single source of truth.
## Used both by env/projection (numpy-side, online enforcement) and
## agent/tqc_redq._analytical_cost (torch-side, gradient flow to policy).
H2_CROSSOVER_E_PERM_KJ_PER_MOL = 25.0
H2_CROSSOVER_K_PERM = 0.018
H2_CROSSOVER_LEL_FRACTION = 0.02
H2_CROSSOVER_T_REF_K = 313.0
J_LIMIT_FRACTION = 0.95             # cap j at 95% of j_L


def h2_crossover_fraction(j_A_per_cm2: float, T: float, c_KOH_M: float) -> float:
    """Conservative parametric H2-crossover model. Returns fraction of LEL."""
    R_kJ = 8.314e-3
    return (H2_CROSSOVER_K_PERM * max(j_A_per_cm2, 0.0)
            * math.exp(H2_CROSSOVER_E_PERM_KJ_PER_MOL / R_kJ
                       * (1.0 / H2_CROSSOVER_T_REF_K - 1.0 / max(T, 200.0)))
            * (1.0 + 0.1 / max(c_KOH_M, 0.5)))


def project(
    j_raw: float,
    T_raw: float,
    c_KOH_M: float,
    p: ElectrochemParams,
) -> tuple[float, float, CostVector]:
    """Apply the three projection guards. Returns (j_clipped, T_clipped, costs)."""
    cv = CostVector()

    # 1) Temperature
    T_lo, T_hi = ACTION_LOW[1], ACTION_HIGH[1]
    if T_raw < T_lo:
        cv.cost_T = (T_lo - T_raw)
        T = T_lo
    elif T_raw > T_hi:
        cv.cost_T = (T_raw - T_hi)
        T = T_hi
    else:
        T = T_raw

    # 2) Mass-transport limit
    j_L = limiting_current_density(T, c_KOH_M * 1000.0, p)  # M -> mol/m^3
    cap = J_LIMIT_FRACTION * j_L
    if j_raw > cap:
        cv.cost_jL = (j_raw - cap) / max(cap, 1e-3)
        j = cap
    else:
        j = max(j_raw, 0.0)

    # 3) Iterative H2 crossover guard
    for _ in range(8):
        cof = h2_crossover_fraction(j, T, c_KOH_M)
        if cof <= H2_CROSSOVER_LEL_FRACTION:
            break
        cv.cost_crossover += (cof - H2_CROSSOVER_LEL_FRACTION)
        j *= 0.9

    return j, T, cv
