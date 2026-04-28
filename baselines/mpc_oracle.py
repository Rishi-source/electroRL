"""B1 / Oracle: Model-Predictive Control on the known physics simulator.

Receding-horizon stochastic shooting:
  At each replan, sample N candidate action trajectories of length H steps,
  roll each forward through the (deterministic) physics model from the current
  state, score by undiscounted episode return, pick the best, execute the
  first `commit_steps` actions, replan.

This is the strongest non-RL controller we can build. We use it for two purposes:
  1) Evaluate as B1 in the ablation table
  2) Generate teacher trajectories to behaviorally-clone the SAC actor (Phase I)

Implementation notes:
  - We do NOT call env.step() during planning; instead we construct a *virtual*
    AEMEnv that we fork from the live env's state. This avoids leaking planning
    into the real episode log.
  - Action samples come from a structured Gaussian around the current operating
    point with strong mode prior on Run.
  - Horizon defaults: H=192 (48 h at 15 min), commit_steps=24 (6 h), N=512 trajectories
    per replan. Tunable.
"""

from __future__ import annotations

import copy
import argparse
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from physics.constants import (
    ACTION_LOW, ACTION_HIGH, EPISODE_STEPS, RewardWeights,
)
from env.aem_env import AEMEnv


@dataclass
class MPCConfig:
    """B1 MPC oracle hyperparameters: horizon, commit length, sample budget,
    Cross-Entropy Method (CEM) iterations and elite fraction."""
    horizon_steps: int = 192            # 48 h
    commit_steps: int = 24              # 6 h between replans
    n_samples: int = 512                # candidate trajectories per replan
    seed: int = 0
    mode_run_prior: float = 0.85        # P(mode > 0.66) at sample time
    mode_recovery_prior: float = 0.05
    j_sigma: float = 0.4                # sample around prior j with this std
    T_sigma_K: float = 8.0              # std around 333 K
    Q_sigma: float = 8.0                # std around 30 mL/min
    smoothing: float = 0.7              # AR(1) smoothing across the horizon
    # CEM (Cross-Entropy Method) — iteratively refit prior to top-k trajectories
    use_cem: bool = True                # set False for pure random shooting
    cem_iters: int = 4
    cem_elite_frac: float = 0.125       # top 12.5% of samples


def _sample_trajectory(rng: np.random.Generator, cfg: MPCConfig,
                       j_prior: float, T_prior: float, Q_prior: float) -> np.ndarray:
    """Return (H, 4) array of actions sampled with structured priors + AR(1) smoothing."""
    H = cfg.horizon_steps
    out = np.empty((H, 4), dtype=np.float32)
    j = float(np.clip(rng.normal(j_prior, cfg.j_sigma), ACTION_LOW[0], ACTION_HIGH[0]))
    T = float(np.clip(rng.normal(T_prior, cfg.T_sigma_K), ACTION_LOW[1], ACTION_HIGH[1]))
    Q = float(np.clip(rng.normal(Q_prior, cfg.Q_sigma), ACTION_LOW[2], ACTION_HIGH[2]))
    for h in range(H):
        # AR(1)
        j = cfg.smoothing * j + (1 - cfg.smoothing) * float(rng.normal(j_prior, cfg.j_sigma))
        T = cfg.smoothing * T + (1 - cfg.smoothing) * float(rng.normal(T_prior, cfg.T_sigma_K))
        Q = cfg.smoothing * Q + (1 - cfg.smoothing) * float(rng.normal(Q_prior, cfg.Q_sigma))
        # mode: mostly Run, occasionally Standby/Recovery
        u = float(rng.random())
        if u < cfg.mode_recovery_prior:
            mode = 0.1
        elif u < cfg.mode_recovery_prior + (1 - cfg.mode_run_prior - cfg.mode_recovery_prior):
            mode = 0.5
        else:
            mode = 0.9
        out[h] = (
            np.clip(j, ACTION_LOW[0], ACTION_HIGH[0]),
            np.clip(T, ACTION_LOW[1], ACTION_HIGH[1]),
            np.clip(Q, ACTION_LOW[2], ACTION_HIGH[2]),
            mode,
        )
    return out


def _score_trajectory(env_snapshot: AEMEnv, traj: np.ndarray) -> float:
    """Roll out a trajectory on a *cloned* env and return undiscounted reward."""
    cum_r = 0.0
    for a in traj:
        _, r, term, trunc, _ = env_snapshot.step(a)
        cum_r += r
        if term or trunc:
            break
    return cum_r


class MPCOracle:
    """Stable-baselines3-compatible policy with an internal replan cache."""

    def __init__(self, profile_name: str = "hybrid", task_id: int = 0,
                 dr_scale: float = 0.0, cfg: Optional[MPCConfig] = None,
                 weights: Optional[RewardWeights] = None,
                 max_steps: int = EPISODE_STEPS):
        self.cfg = cfg or MPCConfig()
        self.weights = weights
        self._profile_name = profile_name
        self._task_id = task_id
        self._dr_scale = dr_scale
        self._max_steps = max_steps
        self._rng = np.random.default_rng(self.cfg.seed)
        # Cached committed plan
        self._plan: Optional[np.ndarray] = None
        self._plan_idx: int = 0
        # Live env reference is set at .replan_for_env(env)
        self._live_env: Optional[AEMEnv] = None

    def attach_env(self, env: AEMEnv) -> None:
        """Bind the live env so MPC can deepcopy it for planning rollouts."""
        self._live_env = env

    def _snapshot_env(self) -> AEMEnv:
        """Return a deepcopy of the live env for planning rollouts."""
        if self._live_env is None:
            raise RuntimeError("MPCOracle: call attach_env(live_env) first")
        return copy.deepcopy(self._live_env)

    def _replan(self, obs: np.ndarray) -> np.ndarray:
        """Returns the next committed plan (commit_steps actions).
        Uses CEM (Cross-Entropy Method) if cfg.use_cem, else pure random shooting."""
        cfg = self.cfg
        # Warm-start prior from B5: j ~ P_RE/(V*A), T=60C, Q=30. Gives the
        # search a sensible starting point and lets CEM improve over it.
        from baselines.fixed_protocol import fixed_protocol_action
        b5_a = fixed_protocol_action(obs)
        j_prior = float(np.clip(b5_a[0] if b5_a[0] > 0.05 else 0.6, 0.1, 1.8))
        T_prior = float(np.clip(b5_a[1], 313.15, 353.15))
        Q_prior = float(np.clip(b5_a[2], 10.0, 50.0))

        if not cfg.use_cem:
            # Pure random shooting
            best_score, best_traj = -np.inf, None
            for _ in range(cfg.n_samples):
                traj = _sample_trajectory(self._rng, cfg, j_prior, T_prior, Q_prior)
                snap = self._snapshot_env()
                score = _score_trajectory(snap, traj)
                if score > best_score:
                    best_score, best_traj = score, traj
            return best_traj[: cfg.commit_steps]

        # CEM: 4 iterations, refit prior (mean & std) to top elite_frac each round
        n_per_iter = max(1, cfg.n_samples // cfg.cem_iters)
        n_elite = max(1, int(cfg.cem_elite_frac * n_per_iter))
        cur_cfg = cfg
        best_traj_overall, best_score_overall = None, -np.inf
        for it in range(cfg.cem_iters):
            scored: list[tuple[float, np.ndarray]] = []
            for _ in range(n_per_iter):
                traj = _sample_trajectory(self._rng, cur_cfg, j_prior, T_prior, Q_prior)
                snap = self._snapshot_env()
                score = _score_trajectory(snap, traj)
                scored.append((score, traj))
                if score > best_score_overall:
                    best_score_overall, best_traj_overall = score, traj
            # refit priors to top-k elites
            scored.sort(key=lambda t: t[0], reverse=True)
            elites = np.stack([t[1] for t in scored[:n_elite]])  # (n_elite, H, 4)
            # use means+stds across elites for next iter's sampling priors
            elite_mean = elites.mean(axis=(0, 1))
            elite_std = elites.std(axis=(0, 1))
            j_prior = float(np.clip(elite_mean[0], 0.1, 1.8))
            T_prior = float(np.clip(elite_mean[1], 313.15, 353.15))
            Q_prior = float(np.clip(elite_mean[2], 10.0, 50.0))
            # tighten std each iteration to focus the search
            cur_cfg = MPCConfig(
                **{**cfg.__dict__,
                   "j_sigma": max(0.05, 0.7 * float(elite_std[0])),
                   "T_sigma_K": max(1.0, 0.7 * float(elite_std[1])),
                   "Q_sigma": max(2.0, 0.7 * float(elite_std[2]))})
        return best_traj_overall[: cfg.commit_steps]

    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        """SB3-compatible. obs may be (12,) or (B, 12); we only do single-env."""
        if obs.ndim > 1:
            obs = obs[0]
        if self._plan is None or self._plan_idx >= len(self._plan):
            self._plan = self._replan(obs)
            self._plan_idx = 0
        a = self._plan[self._plan_idx]
        self._plan_idx += 1
        return a, state


def main():
    """Quick standalone evaluation of the MPC oracle on a 48-h window."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--profile", type=str, default="hybrid")
    ap.add_argument("--max-steps", type=int, default=192)
    ap.add_argument("--n-samples", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--commit", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = MPCConfig(horizon_steps=args.horizon, commit_steps=args.commit,
                    n_samples=args.n_samples, seed=args.seed)
    env = AEMEnv(profile_name=args.profile, task_id=args.task_id,
                 dr_scale=0.0, seed=args.seed, max_steps=args.max_steps,
                 include_task_id_in_obs=False)
    obs, info = env.reset()
    pol = MPCOracle(profile_name=args.profile, task_id=args.task_id,
                    cfg=cfg, max_steps=args.max_steps)
    pol.attach_env(env)

    cum_r = 0.0
    while True:
        a, _ = pol.predict(obs)
        obs, r, term, trunc, info = env.step(a)
        cum_r += r
        if term or trunc:
            break
    print(f"MPC[{args.profile}/{info.get('task_name','?')}]  steps={env._step_idx}  "
          f"reward={cum_r:.3f}  lifetime={info['lifetime_h']:.1f}h  "
          f"soh={info['soh']:.4f}  starts={info['n_starts']}")


if __name__ == "__main__":
    main()
