# Algorithms

Every learning algorithm in the codebase, with citation, hyperparameters, and
where it lives in the source.

## At a glance

| Algorithm | Where | Role |
|---|---|---|
| **SAC** (Haarnoja 2018) | [agent/train_sac.py](../agent/train_sac.py) | Paper-faithful baseline; headline competitor for our advanced stack |
| **TQC** (Kuznetsov 2020) | inherited from `sb3_contrib.TQC` | Distributional Q + truncated quantiles, base for CVaRTQC |
| **CVaR-α actor objective** (Tang & Agrawal 2019) | [agent/tqc_redq.py](../agent/tqc_redq.py) `_cvar_aggregate` | Risk-sensitive: optimize lower-α tail of return distribution |
| **REDQ ensemble** (Chen 2021) | TQC `n_critics=10` + UTD=20 | Sample efficiency via high update-to-data ratio |
| **Lagrangian safe RL** (Stooke 2020) | [agent/lagrangian.py](../agent/lagrangian.py) | PI-controlled dual variables for safety-cost constraints |
| **Analytical cost** (ours) | [agent/tqc_redq.py](../agent/tqc_redq.py) `_analytical_cost` | Replaces learned cost predictor with closed-form `cost(s, a)` |
| **BC warm-start** | [agent/bc_warmstart.py](../agent/bc_warmstart.py) | Supervised actor cloning of B5 or MPC teacher |
| **CQL pretraining** (Kumar 2020) | [agent/cql_pretrain.py](../agent/cql_pretrain.py) | Offline RL via d3rlpy → SB3 weight transfer |
| **Dyna replay augmentation** (Sutton 1991) | [agent/dyna_callback.py](../agent/dyna_callback.py) | Imagined rollouts on the known physics simulator |
| **Domain randomization** (Tobin 2017) | [physics/randomized.py](../physics/randomized.py) | Per-episode physics-parameter sampling |
| **Multi-task fleet** | [env/multi_task.py](../env/multi_task.py) | Single policy across 5 membrane chemistries |
| **PBT** (Jaderberg 2017) | [agent/pbt.py](../agent/pbt.py) | Population-based hyperparameter optimization |

## Vanilla SAC (paper baseline)

Soft Actor-Critic, implementation = `stable_baselines3.SAC`.

**Hyperparameters** ([agent/train_sac.py](../agent/train_sac.py)):
```
learning_rate    = 3e-4    (Adam)
gamma            = 0.999   (paper)
tau              = 0.005   (Polyak)
batch_size       = 256
buffer_size      = 1e6
learning_starts  = 10_000  (random warm-up)
ent_coef         = "auto"  (auto-tuned)
target_entropy   = -4.0    (paper)
policy_kwargs    = dict(net_arch=[256, 256])
```

Used as the headline baseline. Same MDP, same env wrappers, same logging — only
the algorithm differs from the advanced stack.

## CVaR-TQC (advanced base learner)

Subclass of `sb3_contrib.TQC` defined in [agent/tqc_redq.py](../agent/tqc_redq.py).
Inherits TQC's verbatim `train()` body except for the actor objective:

**Vanilla TQC actor**: `(α · log π − Q.mean()).mean()` over (n_critics × n_quantiles).

**Our CVaR-TQC actor**:
```python
qf_pi = self.critic(obs, actions_pi)             # (B, n_critics, n_quantiles)
value = self._cvar_aggregate(qf_pi)              # (B, 1) — lower-α-tail mean
actor_loss = (ent_coef * log_prob − value).mean() + λᵀ · cost_vec
```

`_cvar_aggregate` flattens to `(B, K)` where `K = n_critics × n_quantiles`,
sorts ascending, and averages the lowest `⌊α · K⌋` quantiles. The CVaR-α level
anneals from 1.0 (=mean optimization) to 0.1 (= worst-decile mean) over the first
20% of training via [agent/cvar_objective.py](../agent/cvar_objective.py) `cvar_anneal`.

## REDQ ensemble

REDQ (Chen et al. 2021) = many critics + high update-to-data ratio. We use
TQC's native ensemble:

```
n_critics       = 10           (was 2 in vanilla TQC)
n_quantiles     = 25           (TQC default)
top_quantiles_to_drop_per_net = 2
gradient_steps  = 20           (UTD = 20)
train_freq      = 1            (one batch per env step)
```

Net effect: 200 critic forward+backward passes per env step. Risk: instability
at UTD=20 is well-documented; mitigated by TQC's quantile clipping. If divergence
observed in production, drop to UTD=5.

## Lagrangian safe RL

Three independent dual variables controlled by a PI loop in [agent/lagrangian.py](../agent/lagrangian.py).

```
Cost vector  c = (c_crossover, c_jL, c_T)        from the projection layer
Thresholds   d = (0.005, 0.005, 0.001)
Update       λ_k ← clip(λ_k + η_p · (mean_cost_k − d_k) + η_i · ∫gap, 0, 100)

Augmented actor loss = standard − λᵀ · cost(s, a)
```

`mean_cost_k` is a sliding-window estimate over the last 1000 env steps. The integral
term tames oscillation. See [agent/lagrangian.py:LagrangianConfig](../agent/lagrangian.py).

## Analytical cost (replaces learned predictor)

The earlier design used a learned MLP `(s, a) → ĉ`. That ate compute and never
converged at smoke scale. Replaced with a closed-form analytical expression in
[agent/tqc_redq.py](../agent/tqc_redq.py) `_analytical_cost`:

```python
cost_T          = relu(T_lo − T_raw) + relu(T_raw − T_hi)
j_L             = n_e · F · D(T) · c_KOH / δ_diff
cost_jL         = relu(j_raw − 0.95 · j_L) / max(0.95 · j_L, 1e-3)
cof             = k_perm · j · exp(E_perm/R · (1/T_ref − 1/T)) · (1 + 0.1/c_KOH)
cost_crossover  = relu(cof − 0.02)
```

Same constants as [env/projection.py](../env/projection.py) (single source of truth via
`H2_CROSSOVER_*` and `J_LIMIT_FRACTION` exports). Differentiable in the action,
so the Lagrangian penalty propagates gradients to the actor.

## BC warm-start

Supervised cloning of a teacher policy.

**Teacher options** ([agent/bc_warmstart.py](../agent/bc_warmstart.py) `--teacher`):
- `b5` — fixed protocol (constant T = 60 °C, j ∝ P_RE).
- `mpc` — receding-horizon CEM-MPC.

**Loss** (in normalized [-1, 1] action space):
```
a_target_n = 2·(a_teacher − low)/(high − low) − 1
loss       = MSE(tanh(actor_mean), a_target_n) + 0.1 · MSE(actor_mean, atanh(a_target_n))
```

Normalization is essential: without it, T's [313, 353] range dominates the MSE and
the actor saturates. Gradient-clip at norm 5 prevents the auxiliary pre-squash term
from blowing up.

**Optional chaining**: `--start-from runs/.../cql_init.zip` loads a CQL pre-trained
checkpoint and BC fine-tunes its actor on top. The default in
[scripts/run_strong.sh](../scripts/run_strong.sh) phase 6 chains CQL → BC → online RL.

## CQL pretraining (Phase E0)

Conservative Q-Learning via `d3rlpy.algos.CQL`, then weight-export to SB3 TQC.

**Pipeline** ([agent/cql_pretrain.py](../agent/cql_pretrain.py)):
1. Collect offline `(s, a, r, s', done)` from B5 + MPC + random teachers across all
   5 tasks.
2. Train d3rlpy CQL with `conservative_weight=5.0` for `--cql-steps` (default 50k).
3. Export the actor MLP weights to a fresh `sb3_contrib.TQC` model via the explicit
   key map `D3RLPY_TO_SB3_ACTOR_KEYS`.
4. Save as `cql_init.zip`. Critics are reinitialized for online RL.

The export uses an explicit one-to-one mapping (not shape-matching) to avoid
mis-binding `_logstd.weight` to `_mu.weight`.

## Dyna replay augmentation

The simulator is fully known, so we get free additional samples by branching the
current policy from random initial states.

**Loop** ([agent/dyna_callback.py](../agent/dyna_callback.py)):
- Every `dyna_every` env steps (default 1000):
  - Spawn `n_branches` parallel imaginary envs (default 4 / `n_envs` rounds)
  - Reset each (random task + DR sample)
  - Roll the current policy forward `dyna_horizon` steps (default 8)
  - Add transitions to the model's main replay buffer with `info["dyna_imagined"] = True`

Real-to-imagined ratio in the buffer is governed by env-step rate vs imagined
injection rate. With defaults: ~32 imagined per ~1000 real → small fraction; the
actual gain at scale is what we'll measure.

Imagined rollouts use the **nominal** physics (no DR randomization) to avoid
compounding model-error with policy-error.

## Domain randomization

Per-episode resampling of physics parameters from priors in
[physics/constants.py](../physics/constants.py) `DR_PRIORS`. See [docs/MDP.md](MDP.md)
section "Domain-randomized + multi-task variant" for the full table.

`dr_scale` argument scales the std of every prior. `0.0` = nominal (deterministic),
`1.0` = full DR (default for advanced stack).

## Multi-task fleet

[env/multi_task.py](../env/multi_task.py) `MultiTaskRotation` rotates `task_id` across
the 5 chemistries on each `reset()`. Two modes:
- `uniform` (default) — random task per episode.
- `round_robin` — cycle 0, 1, 2, 3, 4, 0, ...

When active, the 12-dim observation is concatenated with a 5-element one-hot of
the active task → 17-dim observation. Policy and critics learn to condition on it.

## Population-Based Training (PBT)

[agent/pbt.py](../agent/pbt.py) orchestrates N parallel agents:

```
For epoch in 1..K:
    Train each agent for `epoch_episodes` episodes (subprocess)
    Score each agent (mean cum_reward over `score_episodes`)
    Sort by score
    Bottom 25% of agents:
        Copy weights from a randomly chosen top-25% parent (--resume)
        Mutate hyperparameters (multiplicative 0.8/1.0/1.25 jitter on lr, tau,
        batch_size, target_entropy, cvar_alpha)
```

PBT is opt-in (not in `run_strong.sh`). Smoke-tested at population=2, epochs=1.
Real PBT gain (+10-15%) only emerges at 5+ epochs × 32 agents ≈ 50-150 GPU-h.

## Multi-seed orchestrator

[agent/multi_seed.py](../agent/multi_seed.py) — runs the same training command N
times with seeds {seed_base, seed_base+1, ...}, aggregates per-seed
`final_table.csv` into mean ± std + 5th/95th percentile.

Necessary for publication-strength variance bars; single-seed numbers are not
defensible. Recommended budget: 5 seeds × headline method.

## Hyperparameter summary (advanced stack defaults)

```
Algorithm        : CVaR-TQC + REDQ + Lagrangian
Network arch     : [512, 512, 256] (actor + each critic)
n_critics        : 10
n_quantiles      : 25
top_quantiles_to_drop_per_net : 2
gradient_steps (UTD)          : 20
train_freq                    : 1 env step
batch_size                    : 256
buffer_size                   : 1e6 real transitions
learning_starts               : 10 000
learning_rate    : 3e-4 (Adam)
gamma            : 0.999
tau              : 0.005
ent_coef         : auto
target_entropy   : -4.0
cvar_alpha       : anneal 1.0 → 0.1 over first 20 % of training
lagrangian thresholds (cost_crossover, cost_jL, cost_T) : (0.005, 0.005, 0.001)
lagrangian dual lr (η_p, η_i)                          : (1e-3, 1e-5)
dyna_every / branches / horizon                         : 1000 / 4 / 8
dr_scale                                                : 1.0 (full)
multi_task                                              : 5 chemistries, uniform sampling
total env steps                                         : 17.5M (500 episodes × 35040 steps)
```

## Citations

- Haarnoja, T. et al. (2018). *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor.* ICML.
- Kuznetsov, A. et al. (2020). *Controlling Overestimation Bias with Truncated Mixture of Continuous Distributional Quantile Critics.* ICML.
- Chen, X. et al. (2021). *Randomized Ensembled Double Q-Learning.* ICLR.
- Tang, Y. C. & Agrawal, S. (2019). *Worst Cases Policy Gradients.* Neural Computation.
- Stooke, A. et al. (2020). *Responsive Safety in Reinforcement Learning by PID Lagrangian Methods.* ICML.
- Kumar, A. et al. (2020). *Conservative Q-Learning for Offline RL.* NeurIPS.
- Sutton, R. (1991). *Dyna, an Integrated Architecture for Learning, Planning, and Reacting.* SIGART.
- Tobin, J. et al. (2017). *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World.* IROS.
- Jaderberg, M. et al. (2017). *Population Based Training of Neural Networks.* arXiv:1711.09846.
