"""Levelized cost of hydrogen (paper Eq. 13).

LCOH = (C_capex_amortized + C_OM + C_elec - C_deg_avoided) / m_H2_total

Implemented at the per-episode level. The agent's reported lifetime extension
shows up as a smaller per-kg amortized capex; lower kWh/kg shows up as a smaller
electricity cost per kg.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LCOHParams:
    """Per-cell LCOH parameters (paper Eq. 13). Multiply outputs by ~53 for stack scale.

    Per-cell at j=2 A/cm^2, V~1.85V, A=25 cm^2 -> ~0.093 kW. Our env is single-cell;
    the paper's "5 kW stack" implies ~53 cells in series. We compute LCOH per-cell.
    """
    P_rated_kW: float = 0.093
    c_capex_per_kW: float = 240.0       # $/kW, AEM stack
    c_om_per_year: float = 0.02         # 2% of capex per year
    c_elec_per_kWh: float = 0.04        # $/kWh
    target_lifetime_h: float = 14_000.0  # paper headline; used as amortization horizon


def lcoh(
    kg_h2_total: float,
    kWh_elec_total: float,
    lifetime_h: float,
    p: LCOHParams | None = None,
) -> float:
    """Levelized cost of hydrogen ($/kg) from one episode's H2 + kWh + lifetime.
    Returns +inf if no H2 was produced. Paper Eq. 13."""
    p = p or LCOHParams()
    if kg_h2_total <= 0 or lifetime_h <= 0:
        return float("inf")
    capex_total = p.c_capex_per_kW * p.P_rated_kW
    # Amortize capex by the *fraction of target lifetime achieved*: if you only
    # ran 8760 h vs a 14000 h target, you only get to amortize 8760/14000 of the
    # capex over the kg you produced. (Equivalently, your $/kg is higher.)
    amortized_capex_per_year = capex_total * (8760.0 / max(lifetime_h, 1.0))
    om_per_year = capex_total * p.c_om_per_year
    elec_per_year = (kWh_elec_total / lifetime_h * 8760.0) * p.c_elec_per_kWh
    annual_cost = amortized_capex_per_year + om_per_year + elec_per_year
    annual_kg = kg_h2_total / lifetime_h * 8760.0
    return float(annual_cost / max(annual_kg, 1e-6))
