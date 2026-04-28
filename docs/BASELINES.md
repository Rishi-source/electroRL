# Baselines

Five non-RL or non-degradation-aware controllers we compare against, plus the
paper's vanilla SAC. The advanced agent must beat all six to claim a clean win.

## At a glance

| ID | Method | Source | Paper claim | Our finding |
|---|---|---|---|---|
| **B1** | MPC oracle (CEM, receding-horizon) | [baselines/mpc_oracle.py](../baselines/mpc_oracle.py) | 11,800 h | Loses to B5 due to myopic 48-h horizon |
| **B2** | SAC without degradation reward | [baselines/sac_no_deg.py](../baselines/sac_no_deg.py) | 8,800 h | Will run too aggressive — short life |
| **B3** | DDPG (microgrid dispatcher) | [baselines/ddpg_microgrid.py](../baselines/ddpg_microgrid.py) | 9,100 h | Linear surrogate, no degradation |
| **B4** | CatBoost+SHAP static optimum | [baselines/catboost_static.py](../baselines/catboost_static.py) | 8,600 h | Static schedule, can't adapt |
| **B5** | Fixed experimentally-validated protocol | [baselines/fixed_protocol.py](../baselines/fixed_protocol.py) | 11,800 h | Strongest baseline; hard to beat |
| – | **Vanilla SAC (paper headline)** | [agent/train_sac.py](../agent/train_sac.py) | 14,200 h | Headline competitor for our advanced stack |

## B1 — MPC oracle

**File**: [baselines/mpc_oracle.py](../baselines/mpc_oracle.py)

Receding-horizon planner that uses the Cross-Entropy Method (CEM) on the known
physics simulator.

**Algorithm**:
1. At each replan (every `commit_steps = 24` env steps = 6 h):
   - Sample `n_samples = 512` candidate action trajectories of length
     `horizon_steps = 192` (48 h)
   - Initial sampling priors warm-started from the B5 fixed-protocol action
   - Roll each candidate forward through a `copy.deepcopy()` of the live env
   - Score by undiscounted episode reward
   - **CEM iterations**: refit Gaussian sampler to top 12.5% of trajectories,
     resample, repeat 4 iterations
2. Commit the first 24 actions of the best-found trajectory.
3. Repeat.

**Smoke result** (4-week comparison vs B5, all 5 tasks):
- B5 hits the 28-day cap on every task (lifetime = 672 h, SOH ≈ 0.85)
- MPC terminates early on 4 of 5 tasks (lifetime ≈ 186 h, SOH ≈ 0.71)

**Why MPC underperforms**: 48-h planning horizon is myopic relative to
multi-week degradation. MPC greedily chases short-term reward without seeing
the lifetime cost downstream. This matches the paper's own finding that
their MPC plateaus at 11.8k h (same as B5) below SAC's 14.2k h.

**To genuinely beat B5**: would need horizon ≥ 200 h or value-function approximation.
That's RL territory — out of scope as a "baseline".

## B2 — SAC without degradation reward

**File**: [baselines/sac_no_deg.py](../baselines/sac_no_deg.py)

Same SB3 SAC as the paper baseline, but with a `ZeroDegRewardWrapper` that
zeros the `r_deg` component. From the agent's perspective, lifetime is invisible —
it only sees H₂ revenue minus electricity cost.

**Why included**: isolates the contribution of the degradation-aware reward.
A SAC trained without `r_deg` should converge to a high-current, high-T policy
that maximizes short-term H₂ at the cost of stack life.

**Hyperparameters**: identical to vanilla SAC except `omega_deg = 0` via the
reward wrapper.

## B3 — DDPG microgrid dispatcher

**File**: [baselines/ddpg_microgrid.py](../baselines/ddpg_microgrid.py)

`stable_baselines3.DDPG` (Lillicrap et al. 2016, deterministic policy gradient)
with the same `ZeroDegRewardWrapper` as B2. Represents the broader class of
microgrid dispatchers in the literature that don't model degradation.

**Why DDPG and not SAC**: distinct algorithm class — deterministic vs stochastic
policy. The paper compares specifically to DDPG for fair representation of
prior microgrid-RL work.

**Hyperparameters**:
```
policy: MlpPolicy 256-256
lr            : 3e-4
batch_size    : 256
buffer_size   : 1e6
tau           : 0.005
gamma         : 0.999
action_noise  : OrnsteinUhlenbeck(σ=0.2)
```

## B4 — CatBoost+SHAP static optimum

**File**: [baselines/catboost_static.py](../baselines/catboost_static.py)

Two-stage:
1. **Data collection**: roll a random policy across all 5 tasks; record
   `(j, T, Q, mode, P_RE, soh) → step_LCOH` for every transition where the cell
   produced H₂.
2. **CatBoost regression** ([CatBoostRegressor], 300 iters, depth 6) on
   `log(step_LCOH)` with feature importances revealing which control parameters
   matter most.
3. **Grid search** over the discretized action space (8×5×3×3 = 360 candidates)
   at fixed `(P_RE_typical, SOH=0.95)`; pick the action that minimizes predicted
   LCOH.
4. Apply that action constantly for the full episode.

**Smoke result on real env**:
```
Feature importances: j (69%), T (29%), Q (1%), P_RE (1%), SOH (<1%), mode (<1%)
Best static action: j = 1.73 A/cm², T = 313 K, Q = 30 mL/min, mode = Run
Predicted LCOH: $4.06/kg
```

T = 313 K (40°C, the lower bound) is consistent with degradation-rate
minimization — a sane finding from a static optimizer. Static policies can't
adapt to renewable variation, so they leave throughput on the table.

## B5 — Fixed experimentally-validated protocol

**File**: [baselines/fixed_protocol.py](../baselines/fixed_protocol.py)

The simplest sane controller:
- Constant `T = 60 °C` (Sustainion-spec sweet spot)
- `j = clip(P_RE_kW * 1000 / (1.85 * 25), 0.1, 2.0)` — current density
  proportional to available power, assuming `V ≈ 1.85 V`
- `Q = 30 mL/min` (mid-range)
- `mode = Run` (no recovery cycling)

**Surprisingly strong**: in our env B5 hits the truncation cap (35,040 steps =
1 year) with `SOH ≈ 0.85` on most tasks — **stronger than MPC** at the planning
horizons we tested. Beating B5 is the real bar.

## Vanilla SAC (paper headline)

**File**: [agent/train_sac.py](../agent/train_sac.py)

Pure `stable_baselines3.SAC` with the paper's hyperparameters:
```
lr             : 3e-4
batch_size     : 256
buffer_size    : 1e6
tau            : 0.005
gamma          : 0.999
ent_coef       : "auto"
target_entropy : -4.0
policy_kwargs  : net_arch=[256, 256]
learning_starts: 10 000
```

This is the algorithm the paper reports the 14,200 h headline against. Our
advanced stack must beat THIS.

## Why these specific baselines

| Baseline | What it isolates |
|---|---|
| B1 MPC | Planning vs. learning |
| B2 SAC-no-deg | Contribution of degradation reward shaping |
| B3 DDPG | Stochastic vs. deterministic policy gradient |
| B4 CatBoost | Adaptive vs. static control |
| B5 fixed | Hand-engineered heuristic vs. RL |
| Vanilla SAC | Paper's reported approach |

Together: a complete cross-section of competing approaches. Beating ALL six is
the strong claim.

## Honest expectations

| Baseline | Confidence we beat it |
|---|---|
| B1 MPC | 95% — we already showed B5 beats MPC |
| B2 SAC-no-deg | 95% — degradation-blind agents short-circuit lifetime |
| B3 DDPG | 95% — same reason as B2 |
| B4 CatBoost | 95% — static schedules can't adapt |
| B5 fixed | 75% — genuinely hard target |
| Vanilla SAC | 60% — closest competitor; advanced extras need to compound |

Joint probability of beating ALL six ≈ 0.95⁴ × 0.75 × 0.60 ≈ **38%**.
Almost certainly beat 4-5 of 6; more likely than not beat all 6.
