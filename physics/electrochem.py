"""Electrochemical model (paper Eq. 1-5).

V_cell(j, T, c_KOH, sigma_mem) = E_rev(T) + eta_act(j, T) + eta_ohm(j, T, sigma_mem)
                                + eta_mt(j, T, c_KOH)

All inputs SI unless stated. j in A/cm^2 (paper convention); converted to A/m^2
internally where mass-transport demands it.
"""

from __future__ import annotations

import math
import numpy as np

from .constants import (
    R_GAS, F_FARADAY, M_H2,
    CellGeometry, ElectrochemParams,
)


def reversible_potential(T: float, p: ElectrochemParams) -> float:
    """Eq. 2 — Nernst. Returns V."""
    E0 = p.E_rev_std + p.dErev_dT * (T - 298.15)
    nernst = (R_GAS * T) / (2.0 * F_FARADAY) * math.log(
        max(p.p_H2 * p.p_O2 ** 0.5 / max(p.a_H2O, 1e-9), 1e-9)
    )
    return E0 + nernst


def exchange_current_T(j0_ref: float, Ea_kin: float, T: float, T_ref: float) -> float:
    """Arrhenius scaling of exchange current density with temperature."""
    return j0_ref * math.exp(-Ea_kin / R_GAS * (1.0 / max(T, 200.0) - 1.0 / T_ref))


def activation_overpotential(j: float, T: float, p: ElectrochemParams) -> float:
    """Eq. 3 — Butler-Volmer hyperbolic-sine form, with T-dependent j0. j in A/cm^2."""
    j = max(float(j), 0.0)
    if j < 1e-12:
        return 0.0
    j0_a = exchange_current_T(p.j0_a_ref, p.Ea_kin_a, T, p.T_ref_kin)
    j0_c = exchange_current_T(p.j0_c_ref, p.Ea_kin_c, T, p.T_ref_kin)
    eta_a = (R_GAS * T / (p.alpha_a * F_FARADAY)) * math.asinh(j / (2.0 * j0_a))
    eta_c = (R_GAS * T / (p.alpha_c * F_FARADAY)) * math.asinh(j / (2.0 * j0_c))
    return eta_a + eta_c


def membrane_conductivity(T: float, p: ElectrochemParams, soh_factor: float = 1.0) -> float:
    """Eq. 4 conductivity term sigma_m (S/cm). soh_factor in [0,1] scales by chemical degradation."""
    sigma = (p.sigma_a * p.rho_water - p.sigma_b) * math.exp(
        p.sigma_T_ea * (1.0 / p.sigma_T_ref - 1.0 / max(T, 200.0))
    )
    sigma = max(sigma, 1e-4)
    return sigma * max(soh_factor, 1e-3)


def ohmic_overpotential(
    j: float, T: float, p: ElectrochemParams, geom: CellGeometry, soh_factor: float = 1.0
) -> float:
    """Eq. 4 — eta_ohm = j * (L_m/sigma_m + R_contact_ASR).
       j in A/cm^2, R_contact in Ohm*cm^2."""
    sigma = membrane_conductivity(T, p, soh_factor)
    L_cm = geom.L_m * 100.0    # m -> cm
    R_membrane_ASR = L_cm / sigma            # Ohm * cm^2
    return float(j) * (R_membrane_ASR + geom.R_contact)


def limiting_current_density(T: float, c_KOH: float, p: ElectrochemParams) -> float:
    """Eq. 5 — j_L (A/cm^2). c_KOH in mol/m^3. We only modulate D weakly with T."""
    D = p.D_OH * (T / 333.15)  # very mild T-dependence; paper holds at 60C
    j_L_A_per_m2 = p.n_e * F_FARADAY * D * c_KOH / max(p.delta_diff, 1e-9)
    return j_L_A_per_m2 * 1e-4  # A/m^2 -> A/cm^2


def mass_transport_overpotential(
    j: float, T: float, c_KOH: float, p: ElectrochemParams
) -> float:
    """Eq. 5 — eta_mt = -RT/(2F) * ln(1 - j/j_L). Returns large finite cap if j -> j_L."""
    j_L = limiting_current_density(T, c_KOH, p)
    ratio = float(j) / max(j_L, 1e-9)
    if ratio >= 0.999:
        ratio = 0.999
    if ratio <= 0.0:
        return 0.0
    return -(R_GAS * T) / (2.0 * F_FARADAY) * math.log(1.0 - ratio)


def cell_voltage(
    j: float,
    T: float,
    c_KOH: float,
    p: ElectrochemParams,
    geom: CellGeometry,
    soh_factor: float = 1.0,
    bubble_loss_V: float = 0.0,
) -> dict:
    """Eq. 1 — sums all terms. Returns dict with breakdown for logging."""
    E_rev = reversible_potential(T, p)
    eta_a = activation_overpotential(j, T, p)
    eta_o = ohmic_overpotential(j, T, p, geom, soh_factor)
    eta_m = mass_transport_overpotential(j, T, c_KOH, p)
    V = E_rev + eta_a + eta_o + eta_m + bubble_loss_V
    return {
        "V_cell": V,
        "E_rev": E_rev,
        "eta_act": eta_a,
        "eta_ohm": eta_o,
        "eta_mt": eta_m,
        "bubble": bubble_loss_V,
    }


def faraday_h2_flow_kg_per_s(j_A_per_cm2: float, geom: CellGeometry, eta_F: float = 1.0) -> float:
    """Faraday's law: m_dot_H2 = eta_F * (j * A_cell) / (2F) * M_H2."""
    A_cm2 = geom.A_cell * 1e4
    I = max(j_A_per_cm2, 0.0) * A_cm2  # A
    n_dot = eta_F * I / (2.0 * F_FARADAY)
    return n_dot * M_H2


def faraday_h2_flow_mL_per_min(j_A_per_cm2: float, geom: CellGeometry, T: float = 298.15) -> float:
    """Volumetric H2 flow at standard atm pressure, useful for the obs vector."""
    m_kg_per_s = faraday_h2_flow_kg_per_s(j_A_per_cm2, geom)
    n_mol_per_s = m_kg_per_s / M_H2
    V_per_mol = R_GAS * T / 101_325.0  # m^3/mol at given T, 1 atm
    V_m3_per_s = n_mol_per_s * V_per_mol
    return V_m3_per_s * 1e6 * 60.0  # m^3/s -> mL/min


def electrical_power_kW(j_A_per_cm2: float, V_cell: float, geom: CellGeometry) -> float:
    """P = V * I; for one cell, in kW."""
    A_cm2 = geom.A_cell * 1e4
    I = max(j_A_per_cm2, 0.0) * A_cm2
    return V_cell * I / 1000.0


# Vectorized helper used by polarization-curve generators.
def polarization_curve(
    j_array_A_per_cm2: np.ndarray,
    T: float,
    c_KOH: float,
    p: ElectrochemParams,
    geom: CellGeometry,
    soh_factor: float = 1.0,
) -> np.ndarray:
    """Vectorized V_cell over an array of current densities. Used by the D1 grid
    generator and by `analysis/plots.py` figure builders."""
    out = np.zeros_like(j_array_A_per_cm2, dtype=np.float64)
    for i, j in enumerate(j_array_A_per_cm2):
        out[i] = cell_voltage(float(j), T, c_KOH, p, geom, soh_factor)["V_cell"]
    return out
