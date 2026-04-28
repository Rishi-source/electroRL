# MDP Specification

The Markov decision process the agent sees. Mirrors the paper exactly with one
extension (multi-task / domain-randomized observation).

## State (12 dims)

Indices and bounds match [physics/constants.py](../physics/constants.py) `OBS_LOW` / `OBS_HIGH`.

| idx | symbol | unit | range | source |
|---:|---|---|---|---|
| 0 | `j` (current density) | A/cm² | [0.0, 3.0] | last step's clipped action |
| 1 | `V_cell` (cell voltage) | V | [1.0, 3.0] | computed from Eq. 1-5 |
| 2 | `T` (temperature) | K | [313, 360] | last step's clipped action |
| 3 | `σ_mem` (membrane ionic conductivity) | S/cm | [0, 0.5] | Eq. 4 with SOH feedback |
| 4 | `c_KOH` (electrolyte concentration) | M | [0.5, 3.0] | constant per episode |
| 5 | `Q̇_H₂` (H₂ production rate) | mL/min | [0, 1000] | Faraday's law |
| 6 | `t_cum` (stack age) | h | [0, 25 000] | wall-clock since reset |
| 7 | `SOH` (composite state of health) | – | [0, 1] | Eq. 10 |
| 8 | `P_RE` (available renewable power) | kW | [0, 10] | NSRDB / synthetic profile |
| 9 | `Ŵ_RE(t+1h)` (1-h-ahead forecast) | kW | [0, 10] | profile + 15 % Gaussian noise |
| 10 | `p_H₂` (hydrogen market price) | $/kg | [0, 10] | uniform [3, 6] sampled at reset |
| 11 | `t_rec` (time since last recovery) | h | [0, 24] | counter |

When the multi-task wrapper is active (default in the advanced stack), a 5-element
one-hot of the active membrane chemistry is appended → effective `obs_dim = 17`.

Source: [physics/constants.py](../physics/constants.py) lines 134-148, [env/aem_env.py](../env/aem_env.py) `_build_obs()`.

## Action (4 dims)

Indices match [physics/constants.py](../physics/constants.py) `ACTION_LOW` / `ACTION_HIGH`.

| idx | symbol | unit | range | semantics |
|---:|---|---|---|---|
| 0 | `j_set` (current density setpoint) | A/cm² | [0.1, 2.0] | passes through projection layer |
| 1 | `T_set` (temperature setpoint) | K | [313, 353] (40 °C – 80 °C) | passes through projection layer |
| 2 | `Q_set` (electrolyte flow setpoint) | mL/min | [10, 50] | not used by physics (logged only) |
| 3 | `mode` (operating mode) | – | [0, 1] | bucketed: ≤ 0.33 = Recovery, ≤ 0.66 = Standby, else = Run |

The action space is `Box(low=ACTION_LOW, high=ACTION_HIGH, shape=(4,), dtype=float32)`.

Source: [physics/constants.py](../physics/constants.py) lines 130-132, [env/aem_env.py](../env/aem_env.py) `step()`.

## Projection layer (safety)

Before the env applies an action it passes through [env/projection.py](../env/projection.py):

1. **Temperature clip**: `T ← clip(T_raw, 313, 353)`. Excess outside this range = `cost_T`.
2. **Mass-transport limit**: `j ← min(j_raw, 0.95 · j_L(T, c_KOH))`. Excess = `cost_jL`.
3. **H₂-crossover guard**: while `crossover_fraction(j, T, c_KOH) > 0.02` (2 % LEL), iteratively `j ← 0.9 · j` (max 8 iterations). Cumulative excess = `cost_crossover`.

The cost vector `(cost_crossover, cost_jL, cost_T)` is exposed in `info["cost"]` and
consumed by [agent/lagrangian.py](../agent/lagrangian.py).

When `mode != "Run"`, the executed `j` is forced to 0 (Standby / Recovery do not
draw current).

## Reward (paper Eq. 11)

```
r(t) = ω_h2  · ṁ_H₂(t) · p_H₂(t)                       [H₂ revenue]
     − ω_elec · P_elec(t) · c_elec                       [electricity cost]
     − ω_deg  · ΔV_irrev(t) / V_cell · P_rated · c_capex / 14000h · Δt   [degradation cost]
     − ω_start · C_start · 1{mode_prev ≠ Run ∧ mode = Run}   [start-stop penalty]
     + ω_life · 1{episode end with SOH_irrev ≥ 0.85}        [lifetime bonus]
```

Default weights (paper-faithful, [physics/constants.py](../physics/constants.py) `RewardWeights`):

| weight | symbol | default | tunable via |
|---|---|---:|---|
| ω₁ | `omega_h2` | 1.0 | `AEM_OMEGA_H2` env var |
| ω₂ | `omega_elec` | 0.8 | – |
| ω₃ | `omega_deg` | 2.5 | `AEM_OMEGA_DEG` env var (used by Pareto sweep) |
| ω₄ | `omega_start` | 0.3 | – |
| ω₅ | `omega_life` | 0.5 | – |
| – | `p_H2_default` | 4.5 $/kg | – (re-sampled per episode from U[3, 6]) |
| – | `c_elec_default` | 0.04 $/kWh | – |
| – | `C_start` | 1.2 $ | – |
| – | `c_capex_per_kW` | 240 $/kW | – |

`ΔV_irrev` is the voltage rise above the BoL polarization-curve baseline at the same
`(j, T)`, **excluding** the recoverable bubble term — so the agent isn't penalized
for transient bubble loss it can clear with a Recovery cycle.

Source: [env/aem_env.py](../env/aem_env.py) `step()` reward block.

## Termination + truncation

| Condition | Trigger | Notes |
|---|---|---|
| `terminated = True` | `SOH_irrev < 0.85` | Irreversible SOH only (chem + mech, not bubble); paper's EoL gate |
| `truncated = True` | `step_idx ≥ max_steps` | Default `max_steps = 35,040` (1 year @ 15 min) |

`SOH_irrev` is computed by [physics/degradation.py](../physics/degradation.py) `irreversible_soh()` —
renormalized so chem + mech weights sum to 1.0. This is intentionally stricter than the
composite SOH the agent sees in observation slot 7.

## Episode protocol

```python
obs, info = env.reset(seed=k)
# info contains: task_id, task_name, p_H2 (sampled), A_chem_mult
while True:
    action = policy(obs)         # 4-dim continuous
    obs, r, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break
# info["lifetime_h"] = total simulated hours
# info["soh"] / ["soh_irrev"] = final SOH values
# info["n_starts"] = mode transitions Standby→Run
# info["reward_components"] = {r_h2, r_elec, r_deg, r_start, r_life}
# info["cost"] = (cost_crossover, cost_jL, cost_T) numpy array
```

## Domain-randomized + multi-task variant

When `dr_scale > 0` (default in advanced stack), each `reset()` samples physics
parameters from the priors in [physics/constants.py](../physics/constants.py) `DR_PRIORS`:

| parameter | distribution | width |
|---|---|---|
| `Ea_chem` | Normal | (58.2 ± 5.0) kJ/mol |
| `log10(A_chem)` | Normal | (4.0 ± 0.3) |
| `log10(j₀,a_ref)` | Normal | (-3.7 ± 0.4) |
| `log10(j₀,c_ref)` | Normal | (-3.1 ± 0.4) |
| `Ea_kin_a` | Normal | (35 ± 5) kJ/mol |
| `Ea_kin_c` | Normal | (30 ± 5) kJ/mol |
| `R_contact` | Normal | (0.015 ± 0.005) Ω·cm² |
| `k_b` | Normal | (18 ± 3) mV |
| `τ_b` | Normal | (4.2 ± 0.8) h |
| `E_m` | Normal | (200 ± 30) MPa |
| `σ_fail` | Normal | (18 ± 3) MPa |

The 5 multi-task chemistries (Sustainion-X37, e_CoOH_additive, h_CoOH_additive,
IrOx_additive, Co3O4_no_additive) further override the means via per-material
`A_chem_mult` calibrated from the zenodo durability slopes (see [docs/DATA.md](DATA.md)).

Source: [physics/randomized.py](../physics/randomized.py) `sample_episode_params()`.

## Why this MDP and not something else

- **Continuous action** over (j, T, Q, mode) lets the agent explore non-trivial
  setpoint trajectories that a discrete grid would miss.
- **Forecast in observation** lets the policy plan ahead of renewable variability.
- **Per-episode `p_H2` randomization** prevents over-fitting to a fixed price; the
  agent learns a market-aware policy.
- **Composite SOH** in observation but **irreversible SOH** at the EoL gate prevents
  the agent from gaming the bubble term to delay termination.
- **Multi-task one-hot** encodes which membrane chemistry is active, so a single
  policy can serve a fleet — the paper does not address this.
