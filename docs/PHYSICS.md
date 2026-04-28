# Physics

The first-principles AEM electrolyzer simulator. Every constant has a provenance
comment in the source.

## Cell voltage decomposition (Eq. 1)

```
V_cell = E_rev + η_act + η_ohm + η_mt + V_bub
```

| Term | Symbol | Source |
|---|---|---|
| Reversible Nernst potential | `E_rev` | Eq. 2, [physics/electrochem.py](../physics/electrochem.py) `reversible_potential` |
| Activation overpotential | `η_act` | Eq. 3, `activation_overpotential` |
| Ohmic overpotential | `η_ohm` | Eq. 4, `ohmic_overpotential` |
| Mass-transport overpotential | `η_mt` | Eq. 5, `mass_transport_overpotential` |
| Bubble loss (recoverable) | `V_bub` | Eq. 9, [physics/degradation.py](../physics/degradation.py) `bubble_loss_V` |

## Eq. 2 — Nernst equation

```
E_rev(T) = E°_std + dE°/dT · (T − 298.15) + (RT/2F) · ln(p_H₂ · √p_O₂ / a_H₂O)
```

| Constant | Default | Provenance |
|---|---|---|
| `E_rev_std` | 1.229 V | paper |
| `dErev_dT` | −8.5 × 10⁻⁴ V/K | paper |
| `p_H₂`, `p_O₂` | 1 atm each | paper |
| `a_H₂O` | 1 | paper |

Source: [physics/constants.py](../physics/constants.py) `ElectrochemParams`, lines 36-40.

## Eq. 3 — Butler–Volmer (hyperbolic-sine form)

```
η_act = (RT / α_a F) · sinh⁻¹(j / 2 j₀,a(T)) + (RT / α_c F) · sinh⁻¹(j / 2 j₀,c(T))

j₀,a(T) = j₀,a_ref · exp(−Ea_kin_a / R · (1/T − 1/T_ref_kin))    (anode)
j₀,c(T) = j₀,c_ref · exp(−Ea_kin_c / R · (1/T − 1/T_ref_kin))    (cathode)
```

The **temperature-dependent exchange-current** correction is **our addition**.
The paper writes Eq. 3 with constant `j₀`, which is unphysical: with constant `j₀`
the `RT/αF` prefactor drives `η_act` UP with temperature, contradicting the
empirical V(T) drop. Adding the standard kinetic Arrhenius for `j₀(T)` makes
`V_cell(j=1, T=80°C) < V_cell(j=1, T=40°C)` as observed.

| Constant | Default | Provenance |
|---|---|---|
| `j₀,a_ref` | 2 × 10⁻⁴ A/cm² | paper Eq. 3 (NiFe₂O₄ anode) |
| `j₀,c_ref` | 8 × 10⁻⁴ A/cm² | paper Eq. 3 (Raney Ni cathode) |
| `α_a`, `α_c` | 0.5 each | paper |
| `Ea_kin_a` | 35 kJ/mol | inferred (literature for AEM OER) |
| `Ea_kin_c` | 30 kJ/mol | inferred (literature for AEM HER) |
| `T_ref_kin` | 298.15 K | inferred |

Source: [physics/constants.py](../physics/constants.py) lines 42-54, [physics/electrochem.py](../physics/electrochem.py) `exchange_current_T` + `activation_overpotential`.

## Eq. 4 — Ohmic overpotential (Springer-1991 form)

```
η_ohm = j · (L_m / σ_m + R_contact_ASR)

σ_m(λ, T) = (σ_a · λ − σ_b) · exp(σ_T_ea · (1/T_ref − 1/T)) · soh_factor
```

**Note on coefficients**: the paper writes (0.5139, 0.326). Those are off by 1000×
under the implied units (would give σ ≈ 10 S/cm at 60 °C, not the paper's stated
0.01-0.12 S/cm range). We use the published Springer 1991 values **(0.005139, 0.00326)**
which give σ ≈ 0.10 S/cm at 60 °C, λ=14 — within the paper's stated range.

| Constant | Default | Provenance |
|---|---|---|
| `σ_a` | 0.005139 S/cm per λ | Springer 1991 (paper had 1000× typo) |
| `σ_b` | 0.00326 S/cm offset | Springer 1991 |
| `σ_T_ea` | 1268 K | paper Eq. 4 |
| `T_ref` | 303 K | paper Eq. 4 |
| `λ` (water uptake) | 14 | paper typical |
| `L_m` (membrane thickness) | 50 µm | paper (Sustainion X37-50) |
| `R_contact` (ASR) | 0.015 Ω·cm² | paper Eq. 4 (interpreted as area-specific resistance, not raw Ω) |
| `A_cell` | 25 cm² | paper Table 2 |
| `soh_factor` | `QA / QA_init` | from `physics/degradation.soh_factor_for_conductivity` |

Source: [physics/constants.py](../physics/constants.py) lines 25-34, [physics/electrochem.py](../physics/electrochem.py) `membrane_conductivity` + `ohmic_overpotential`.

## Eq. 5 — Mass-transport overpotential

```
j_L(T, c_KOH) = n_e · F · D_OH⁻(T) · c_KOH / δ_diff

η_mt = −(RT / 2F) · ln(1 − j / j_L)
```

If `j ≥ 0.999 · j_L`, η_mt is capped to prevent inf.

| Constant | Default | Provenance |
|---|---|---|
| `n_e` | 1 | paper Eq. 5 |
| `D_OH⁻` | 5.3 × 10⁻⁹ m²/s at 60 °C | paper Eq. 5 |
| `c_KOH` | 1000 mol/m³ (1 M) | paper Eq. 5 |
| `δ_diff` | 50 µm | paper Eq. 5 |

Source: [physics/electrochem.py](../physics/electrochem.py) `limiting_current_density` + `mass_transport_overpotential`.

The projection layer ([env/projection.py](../env/projection.py)) caps action `j` at
`0.95 · j_L` to keep the agent away from the asymptote.

## Eq. 6 — Chemical degradation (QA depletion)

```
d[QA]/dt = −k_chem(T) · [QA] · [OH⁻]    (pseudo-first-order)
```

Integrated analytically over `dt`:

```
[QA](t + dt) = [QA](t) · exp(−k_chem · [OH⁻] · dt)
```

Source: [physics/degradation.py](../physics/degradation.py) `update_chemical`.

## Eq. 7 — Arrhenius rate

```
k_chem(T) = A_chem · exp(−Ea_chem / RT)
```

| Constant | Default | Provenance |
|---|---|---|
| `A_chem` | 1 × 10⁴ L·mol⁻¹·h⁻¹ | **recalibrated** from paper's 2.1 × 10⁸ — see note below |
| `Ea_chem` | 58.2 kJ/mol | paper Eq. 7 |
| `[OH⁻]` | 1 M | paper Eq. 6 (constant under continuous KOH feed) |
| `[QA]_init` | 1 mol/L (normalized) | paper Eq. 6 |

**Why recalibrated**: paper's `A = 2.1 × 10⁸` yields `k(80 °C) · [OH⁻] ≈ 0.5 /h`,
which drives QA below the EoL threshold within hours — contradicting the paper's
stated 10,100 h baseline lifetime. We use `A = 1 × 10⁴` which gives
`k(80 °C) ≈ 2.5 × 10⁻⁵ /h` and chem-only EoL ≈ 11,700 h, matching the paper's
baseline. The Arrhenius **ratio** `k(80)/k(60) = 3.29×` is preserved — also matches
the paper's claim of "~3.3× reduction by lowering T from 80 to 60 °C".

Sensitivity: see [analysis/calibration_sensitivity.py](../analysis/calibration_sensitivity.py).
Doubling/halving `A_chem` shifts absolute lifetime by ±18 % but method-vs-method
ratios by only ±12 %.

Source: [physics/constants.py](../physics/constants.py) `DegradationParams` lines 60-79 + [physics/degradation.py](../physics/degradation.py) `chemical_rate_constant`.

## Eq. 8 — Mechanical fatigue (Miner's rule)

```
ΔD = (E_m · ε_sw · Δλ / σ_fail)²       per start-stop cycle
D_mech ← min(1, D_mech + ΔD · n_starts_in_dt)
```

| Constant | Default | Provenance |
|---|---|---|
| `E_m` (Young's modulus) | 200 MPa | paper Eq. 8 |
| `ε_sw_coef` | 0.012 per Δλ | paper Eq. 8 |
| `Δλ_per_cycle` | 4.0 | paper typical |
| `σ_fail` | 18 MPa | paper Eq. 8 |

A start-stop cycle is detected as a `mode_prev != "Run"` → `mode == "Run"` transition
in [env/aem_env.py](../env/aem_env.py).

Source: [physics/degradation.py](../physics/degradation.py) `update_mechanical`.

## Eq. 9 — Bubble loss (recoverable)

```
V_bub(t) = k_b · (1 − exp(−bubble_age_h / τ_b))
```

`bubble_age_h` resets to 0 when `mode == "Recovery"`.

| Constant | Default | Provenance |
|---|---|---|
| `k_b` (saturation magnitude) | 18 mV | paper Eq. 9 |
| `τ_b` (time constant) | 4.2 h | paper Eq. 9 |

Source: [physics/degradation.py](../physics/degradation.py) `bubble_loss_V` + `update_bubble`.

## Eq. 10 — Composite SOH

```
SOH(t) = 1 − α_c · (1 − [QA]/[QA]_init) − α_m · D_mech − α_r · V_bub / k_b
```

```
α_c = 0.60   (chemical)
α_m = 0.25   (mechanical)
α_r = 0.15   (reversible bubble)
```

This is what the agent sees in observation slot 7 and what reward scales against.

### Irreversible-SOH variant (EoL gate)

For the termination check we use a renormalized version that **excludes** the
reversible bubble term:

```
SOH_irrev = 1 − (α_c / (α_c + α_m)) · chem − (α_m / (α_c + α_m)) · mech
```

This prevents the agent from being terminated purely by bubble saturation (which
it could clear with a Recovery cycle). EoL fires when `SOH_irrev < 0.85`.

Source: [physics/degradation.py](../physics/degradation.py) `composite_soh` + `irreversible_soh`.

## Eq. 11 — Reward

See [docs/MDP.md](MDP.md) "Reward (paper Eq. 11)" — five terms with default weights
ω = (1.0, 0.8, 2.5, 0.3, 0.5).

## Eq. 13 — LCOH (post-training metric)

```
LCOH = (C_capex_amortized + C_om + C_elec) / m_H₂_total       [$/kg]
```

Computed per-cell (25 cm², ~0.093 kW rated). Multiply extensive metrics by ~53 for
the paper's 5 kW Enapter EL 4.1 stack scale. See [analysis/lcoh.py](../analysis/lcoh.py).

| Constant | Default |
|---|---|
| `c_capex_per_kW` | 240 $/kW |
| `c_om_per_year` | 2 % of capex |
| `c_elec_per_kWh` | 0.04 $ |
| `target_lifetime_h` | 14,000 h |

## Provenance summary

```
paper          : E_rev_std, dErev_dT, j₀ refs, α, Ea_chem, k_b, τ_b, alpha_c/m/r, geometry
Springer 1991  : σ_a, σ_b (paper had a 1000× typo)
inferred       : Ea_kin_a, Ea_kin_c, T_ref_kin (necessary for V(T) physics)
recalibrated   : A_chem (paper value gave EoL in hours, not 10100 h)
fit-to-zenodo  : per-material A_chem multipliers (see pretrained/material_calibration.json)
```

Every constant in [physics/constants.py](../physics/constants.py) carries a `[source]`
comment per line.

## Numerical guarantees verified by unit tests

- `V_cell ∈ [1.4, 2.6]` V at typical operating points (37 tests, see `tests/test_electrochem.py`)
- `k_chem(80°C) / k_chem(60°C) ∈ [2.5, 4.5]` — matches paper's claim of ~3.3×
- SOH monotonically non-increasing outside Recovery
- Bubble loss saturates at exactly `k_b` after many `τ_b`
- Bubble loss resets to 0 in Recovery
- Cell voltage breakdown sums correctly: `V_cell ≡ E_rev + η_act + η_ohm + η_mt + V_bub`
- Polarization curve `V(j)` strictly increasing in `j`
- Higher T → lower V at fixed j (correct kinetic temperature dependence)
- Higher SOH-degradation → higher V at fixed (j, T) (membrane resistance feedback)
