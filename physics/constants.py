"""Calibrated AEM electrolyzer constants.

Provenance is recorded per-constant. Sources:
  paper: from the user's manuscript (Eq. and §-numbers cited)
  zenodo: fitted from the zenodo durability files (filled in once Phase B runs)
  inferred: standard textbook value not explicitly fixed by the paper
"""

from dataclasses import dataclass, field
from typing import Dict


# Physical constants
R_GAS = 8.314          # J/(mol*K), universal gas constant            [paper §electrochem]
F_FARADAY = 96_485.0   # C/mol, Faraday constant                       [paper §electrochem]
M_H2 = 2.01588e-3      # kg/mol, molar mass of H2                      [inferred / NIST]


@dataclass
class CellGeometry:
    """Stack geometry and contact resistance — paper Eq. 4 / Table 2.

    Note on R_contact units: paper writes Eq. 4 as eta_ohm = j * [L/(sigma*A) + R_contact].
    Dimensional analysis with j in A/cm^2 implies R_contact must be an *area-specific*
    resistance (ASR) in Ohm*cm^2, i.e. ASR = R_cell * A_cell. Standard PEM/AEM literature
    convention.
    """
    A_cell: float = 25.0e-4        # m^2, active area = 25 cm^2        [paper Eq.4]
    L_m: float = 50e-6             # m, membrane thickness 50 um       [paper Eq.4 — Sustainion X37-50]
    R_contact: float = 0.015       # Ohm*cm^2, area-specific contact resistance [paper Eq.4]
    P_rated_kW: float = 5.0        # kW, stack rating                  [paper Table 2]


@dataclass
class ElectrochemParams:
    """Activation, ohmic, and mass-transport parameters — paper Eq. 2-5."""
    # Nernst (Eq. 2)
    E_rev_std: float = 1.229          # V at 298.15 K                  [paper Eq.2]
    dErev_dT: float = -8.5e-4         # V/K, T-correction              [paper Eq.2]
    p_H2: float = 1.0                 # atm, H2 partial pressure       [paper Eq.2]
    p_O2: float = 1.0                 # atm, O2 partial pressure       [paper Eq.2]
    a_H2O: float = 1.0                # water activity                 [paper Eq.2]

    # Butler-Volmer (Eq. 3) — j0 values are at the kinetic reference T=298.15K.
    # Real AEM kinetics: j0(T) = j0_ref * exp(-Ea_kin/R * (1/T - 1/Tref)).
    # Ea_kin ~30-50 kJ/mol typical for OER/HER on transition-metal AEM catalysts.
    # Paper does not write this explicitly; without it eta_act grows with T due to
    # the RT/aF prefactor and dominates the Nernst drop, which is unphysical.
    j0_a_ref: float = 2.0e-4          # A/cm^2 anode exchange current at 298.15K  [paper Eq.3 — NiFe2O4]
    j0_c_ref: float = 8.0e-4          # A/cm^2 cathode exchange current at 298.15K [paper Eq.3 — Raney Ni]
    Ea_kin_a: float = 35_000.0        # J/mol, anode kinetic activation energy    [literature]
    Ea_kin_c: float = 30_000.0        # J/mol, cathode kinetic activation energy  [literature]
    T_ref_kin: float = 298.15         # K, kinetic reference temperature
    alpha_a: float = 0.5              # anode transfer coefficient     [paper Eq.3]
    alpha_c: float = 0.5              # cathode transfer coefficient   [paper Eq.3]

    # Membrane conductivity (Eq. 4) — Springer 1991 standard form, S/cm:
    #   sigma_m = (0.005139*lambda - 0.00326) * exp(1268*(1/303 - 1/T))
    # The paper writes coefficients (0.5139, 0.326), but those are 1000x too large
    # under the implied units. We use the published Springer values which match
    # the paper's stated state range sigma_mem in [0.01, 0.12] S/cm.
    sigma_a: float = 0.005139         # S/cm per lambda                  [Springer 1991]
    sigma_b: float = 0.00326          # S/cm offset                      [Springer 1991]
    sigma_T_ea: float = 1268.0        # K, Arrhenius exponent for sigma  [paper Eq.4]
    sigma_T_ref: float = 303.0        # K, reference T                   [paper Eq.4]
    rho_water: float = 14.0           # g H2O / g dry membrane (lambda)  [paper Eq.4 typical]

    # Mass transport (Eq. 5): j_L = n*F*D*c/delta
    n_e: float = 1.0                  # electrons per OH-                [paper Eq.5]
    D_OH: float = 5.3e-9              # m^2/s, OH- diffusivity at 60C   [paper Eq.5]
    delta_diff: float = 50e-6         # m, diffusion boundary layer     [paper Eq.5]
    c_KOH_default: float = 1000.0     # mol/m^3 = 1.0 M                 [paper Eq.5]


@dataclass
class DegradationParams:
    """Degradation model parameters — paper Eq. 6-10.

    Note on A_chem: paper Eq.7 cites A = 2.1e8 L/mol/h, but this yields EoL within
    hours at 80C (k * dt of order 1 over a single hour). The paper's stated baseline
    lifetime is 10,100 h. To match this, A is recalibrated to ~1e4 L/mol/h, which
    gives k(80C) ~ 2.5e-5 /h and chem-only EoL ~ 11,700 h, while preserving the
    Arrhenius ratio k(80C)/k(60C) = 3.3x cited in the paper. Treat the original
    paper value as an aspirational/typo'd reference; ours is calibrated to the
    paper's actual reported lifetime.
    """
    # Chemical: Arrhenius QA depletion (Eq. 6-7)
    A_chem: float = 1.0e4             # L/(mol*h), Arrhenius prefactor [calibrated to paper's 10100h baseline]
    Ea_chem: float = 58_200.0         # J/mol, activation energy       [paper Eq.7]
    QA_init: float = 1.0              # mol/L initial QA concentration [paper Eq.6 normalized]
    OH_conc: float = 1.0              # mol/L bulk OH- concentration   [paper Eq.6]

    # Mechanical fatigue: Miner's rule (Eq. 8)
    E_m: float = 200e6                # Pa, Young's modulus            [paper Eq.8]
    eps_sw_coef: float = 0.012        # swelling strain per d-lambda   [paper Eq.8]
    sigma_fail: float = 18e6          # Pa, tensile failure stress     [paper Eq.8]
    delta_lambda_per_cycle: float = 4.0  # change in water content per start-stop [paper Eq.8]

    # Bubble: exponential saturation (Eq. 9)
    k_b: float = 18e-3                # V, saturation bubble loss      [paper Eq.9]
    tau_b: float = 4.2                # h, bubble time constant         [paper Eq.9]

    # SOH composition (Eq. 10)
    alpha_c_chem: float = 0.60        # chemical weight                [paper Eq.10]
    alpha_m_mech: float = 0.25        # mechanical weight              [paper Eq.10]
    alpha_r_bubble: float = 0.15      # bubble weight                  [paper Eq.10]
    SOH_eol: float = 0.85             # end-of-life threshold          [paper §MDP]


@dataclass
class DegradationState:
    """Mutable, per-episode degradation state."""
    QA: float = 1.0                # current QA concentration (mol/L)
    D_mech: float = 0.0            # cumulative Miner's-rule damage [0,1]
    bubble_age_h: float = 0.0      # hours since last recovery
    n_starts: int = 0              # number of start-stop cycles


# Domain-randomization priors (Phase D / paper §robustness)
# Each entry: (mean, std) — sampled at episode reset.
DR_PRIORS: Dict[str, tuple] = {
    "Ea_chem":          (58_200.0, 5_000.0),    # J/mol
    "log10_A_chem":     (4.0, 0.30),            # log10 of A_chem (L/mol/h) — paper-baseline-calibrated
    "log10_j0_a_ref":   (-3.699, 0.40),         # log10 of A/cm^2 -> 2e-4
    "log10_j0_c_ref":   (-3.097, 0.40),         # log10 of A/cm^2 -> 8e-4
    "Ea_kin_a":         (35_000.0, 5_000.0),    # J/mol
    "Ea_kin_c":         (30_000.0, 5_000.0),    # J/mol
    "R_contact":        (0.015, 0.005),         # Ohm*cm^2
    "k_b":              (18e-3, 3e-3),          # V
    "tau_b":            (4.2, 0.8),             # h
    "E_m":              (200e6, 30e6),          # Pa
    "sigma_fail":       (18e6, 3e6),            # Pa
}

# Multi-task fleet definitions: 5 membrane chemistries.
# Each entry overrides the nominal mean; DR_PRIORS std applies on top.
# A_chem_mult is fitted from zenodo dV/dt slope ratios in data/calibrate.py
# (see pretrained/material_calibration.json). Multipliers >1 = degrades faster.
MULTI_TASK_PARAMS: Dict[str, Dict[str, float]] = {
    "Sustainion_X37":          {"A_chem_mult": 1.00},                                      # paper anchor
    "e_CoOH_additive":         {"A_chem_mult": 0.30, "log10_j0_a_ref": -3.6,
                                "R_contact": 0.020},                                       # slowest aging
    "h_CoOH_additive":         {"A_chem_mult": 1.00, "log10_j0_a_ref": -3.8,
                                "Ea_chem": 56_000.0},                                       # mid
    "IrOx_additive":           {"A_chem_mult": 4.88, "log10_j0_a_ref": -3.0,
                                "k_b": 14e-3, "Ea_chem": 62_000.0},                         # IrOx OER, fast
    "Co3O4_no_additive":       {"A_chem_mult": 18.96, "log10_j0_a_ref": -3.4,
                                "Ea_chem": 60_000.0},                                       # fastest aging
}
TASK_NAMES = list(MULTI_TASK_PARAMS.keys())
N_TASKS = len(TASK_NAMES)


# Paper reward weights (Eq. 11)
@dataclass
class RewardWeights:
    """Reward Eq. 11 weights + market constants. Defaults match the paper.
    `omega_deg` and `omega_h2` may be overridden via env vars (Pareto sweep)."""
    omega_h2: float = 1.0       # H2 revenue
    omega_elec: float = 0.8     # electricity cost
    omega_deg: float = 2.5      # degradation cost
    omega_start: float = 0.3    # start-stop penalty
    omega_life: float = 0.5     # lifetime bonus
    p_H2_default: float = 4.5   # $/kg, midpoint of [3, 6] sweep
    c_elec_default: float = 0.04  # $/kWh, solar PPA pricing
    c_capex_per_kW: float = 240.0  # $/kW, AEM stack capex
    C_start: float = 1.2        # $ per startup event
    delta_t_s: float = 900.0    # 15 minutes per decision step

    @property
    def delta_t_h(self) -> float:
        """Decision-step duration in hours (Δt = 15 min = 0.25 h)."""
        return self.delta_t_s / 3600.0


# Episode horizon (paper §MDP)
EPISODE_STEPS = 35_040           # 1 year @ 15 min
EPISODE_DT_S = 900.0
SECONDS_PER_HOUR = 3600.0


# Action / observation space limits (paper §MDP)
ACTION_LOW =  [0.1,  313.0, 10.0, 0.0]   # j_set [A/cm^2], T_set [K], Q_set [mL/min], mode [0,1]
ACTION_HIGH = [2.0,  353.0, 50.0, 1.0]

# Observation: 12 dims (paper §state). Order:
# 0: j (A/cm^2)
# 1: V_cell (V)
# 2: T (K)
# 3: sigma_mem (S/cm)
# 4: c_KOH (M)
# 5: Q_dot_H2 (mL/min)
# 6: t_cum (h)
# 7: SOH (-)
# 8: P_RE (kW)
# 9: P_RE forecast (kW)
# 10: p_H2 ($/kg)
# 11: t_rec (h since last recovery)
OBS_LOW  = [0.0, 1.0, 313.0, 0.0,  0.5, 0.0,    0.0,  0.0,  0.0, 0.0,  0.0,  0.0]
OBS_HIGH = [3.0, 3.0, 360.0, 0.5,  3.0, 1000.0, 25_000.0, 1.0, 10.0, 10.0, 10.0, 24.0]
