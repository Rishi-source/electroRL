"""Advanced-stack online RL: TQC + REDQ + CVaR + Lagrangian + Dyna + DR + Multi-task.

Strategy: build on sb3_contrib.TQC (distributional Q + quantile truncation), patch in:
  - CVaR_alpha actor objective (replaces .mean() over quantiles)
  - REDQ-style ensemble + UTD ratio (TQC default n_critics=2; we bump to 10
    and set gradient_steps to UTD * train_freq)
  - Lagrangian penalty added to the actor objective via analytical cost(s,a)
  - Dyna replay augmentation via DynaReplayCallback (imagined transitions on
    the same physics simulator -> zero model error, free sample boost)
  - Domain randomization + task-id one-hot via the multi-task env wrapper
  - Optional BC / CQL warm-start via --bc-init <path>

CLI:
  python -m agent.train --episodes 500
  python -m agent.train --episodes 5 --max-episode-steps 4000   # smoke

Feature flags:
  --no-cvar / --no-lagrangian / --no-dyna / --no-dr / --no-multitask
  These let the ablation study disable each component.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from physics.constants import EPISODE_STEPS, N_TASKS
from env.multi_task import make_multi_task_env
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper
from agent.lagrangian import Lagrangian, LagrangianConfig
from agent.cvar_objective import cvar_anneal
from agent.tqc_redq import CVaRTQC
from agent.dyna_callback import DynaReplayCallback
from agent.system_monitor import SystemMonitorCallback
from agent.logging_utils import (
    dump_config, EpisodeCSVLogger, TrajectoryCSVLogger,
)
from stable_baselines3.common.monitor import Monitor


def make_env_fn(profile: str, seed: int, max_steps: int,
                multitask: bool, dr_scale: float, task_id: int = 0,
                trajectory_dir: str | None = None,
                trajectory_every: int = 1):
    """Factory for SubprocVecEnv: AEMEnv -> (multi_task) -> Safety -> Monitor -> (optional Trajectory)."""
    def _thunk():
        if multitask:
            env = make_multi_task_env(profile_name=profile, dr_scale=dr_scale,
                                      seed=seed, initial_task=task_id)
        else:
            env = AEMEnv(profile_name=profile, task_id=task_id, dr_scale=dr_scale,
                         seed=seed, max_steps=max_steps,
                         include_task_id_in_obs=False)
        env = SafetyCostWrapper(env)
        env = Monitor(env)
        if trajectory_dir:
            env = TrajectoryCSVLogger(env, trajectory_dir, every=trajectory_every)
        return env
    return _thunk


class AdvancedCallback(BaseCallback):
    """Owns the Lagrangian, CVaR scheduler, and per-step instrumentation."""

    def __init__(self, lagrangian: Optional[Lagrangian],
                 use_cvar: bool, alpha_final: float, total_timesteps: int,
                 ep_logger: EpisodeCSVLogger | None = None):
        super().__init__()
        self.lag = lagrangian
        self.use_cvar = use_cvar
        self.alpha_final = alpha_final
        self.total_timesteps = max(total_timesteps, 1)
        self._ep_count = 0
        self._cvar_alpha = 1.0
        self._ep_logger = ep_logger
        self._last_lag_metrics: dict = {}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            cost = info.get("cost")
            if self.lag is not None and cost is not None:
                self.lag.observe(cost)
            ep = info.get("episode")
            if ep is not None:
                self._ep_count += 1
                self.logger.record("episode/lifetime_h", info.get("lifetime_h", 0.0))
                self.logger.record("episode/final_soh", info.get("soh", 1.0))
                self.logger.record("episode/final_soh_irrev", info.get("soh_irrev", 1.0))
                self.logger.record("episode/n_starts", info.get("n_starts", 0))
                comps = info.get("reward_components", {})
                for k, v in comps.items():
                    self.logger.record(f"episode/{k}", v)  # k already has 'r_' prefix
                if self._ep_logger is not None:
                    row = {
                        "task_name": info.get("task_name", "?"),
                        "profile_name": info.get("profile_name", "?"),
                        "p_H2": info.get("p_H2", float("nan")),
                        "A_chem_mult": info.get("A_chem_mult", 1.0),
                        "lifetime_h": info.get("lifetime_h", 0.0),
                        "final_soh": info.get("soh", 1.0),
                        "final_soh_irrev": info.get("soh_irrev", 1.0),
                        "n_starts": info.get("n_starts", 0),
                        "r_h2": comps.get("r_h2", 0.0),
                        "r_elec": comps.get("r_elec", 0.0),
                        "r_deg": comps.get("r_deg", 0.0),
                        "r_start": comps.get("r_start", 0.0),
                        "r_life": comps.get("r_life", 0.0),
                        "cum_reward": float(ep.get("r", 0.0)),
                        "cvar_alpha": self._cvar_alpha,
                        "lambda_crossover": self._last_lag_metrics.get("lagr/lambda_crossover", 0.0),
                        "lambda_jL":        self._last_lag_metrics.get("lagr/lambda_jL", 0.0),
                        "lambda_T":         self._last_lag_metrics.get("lagr/lambda_T", 0.0),
                        "terminated": False,
                        "truncated": True,
                    }
                    self._ep_logger.log_episode(row)
        # CVaR alpha schedule
        progress = self.num_timesteps / self.total_timesteps
        self._cvar_alpha = cvar_anneal(progress, alpha_final=self.alpha_final)
        if self.use_cvar and isinstance(self.model, CVaRTQC):
            self.model.set_cvar_alpha(self._cvar_alpha)

        # Lagrangian dual update
        if self.lag is not None and self.num_timesteps % 1000 == 0:
            metrics = self.lag.update()
            self._last_lag_metrics = metrics
            for k, v in metrics.items():
                self.logger.record(k, v)
        return True


# NOTE: CVaR + Lagrangian are now implemented properly via the CVaRTQC subclass
# (see agent/tqc_redq.py). No monkey-patching here.


def main():
    """Advanced-stack entrypoint: CVaRTQC + REDQ + Lagrangian + Dyna + DR + multi-task."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--profile", type=str, default="hybrid",
                    choices=["solar", "wind", "hybrid"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episode-steps", type=int, default=EPISODE_STEPS)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--use-subproc", action="store_true")

    # Algorithm flags
    ap.add_argument("--n-critics", type=int, default=10, help="REDQ ensemble size")
    ap.add_argument("--utd", type=int, default=20, help="updates per env step")
    ap.add_argument("--cvar-alpha", type=float, default=0.1)
    ap.add_argument("--top-quantiles-drop", type=int, default=2,
                    help="quantiles dropped per critic (TQC truncation)")

    # Feature toggles for ablation
    ap.add_argument("--no-cvar", action="store_true")
    ap.add_argument("--no-lagrangian", action="store_true")
    ap.add_argument("--no-dyna", action="store_true",
                    help="Disable Dyna replay augmentation (default ON when not set)")
    ap.add_argument("--dyna-every", type=int, default=1000,
                    help="Run Dyna rollout every N env steps")
    ap.add_argument("--dyna-branches", type=int, default=4,
                    help="Number of imagined trajectories per Dyna call")
    ap.add_argument("--dyna-horizon", type=int, default=8,
                    help="Length of each imagined trajectory")
    ap.add_argument("--no-dr", action="store_true")
    ap.add_argument("--no-multitask", action="store_true")
    ap.add_argument("--resume", type=str, default=None,
                    help="Path to a pretrained (CQL-warmstarted) TQC checkpoint")
    ap.add_argument("--log-trajectory", action="store_true",
                    help="Write per-step trajectory CSV from env 0 (~3 MB/episode)")
    ap.add_argument("--trajectory-every", type=int, default=4,
                    help="Subsample factor for trajectory log (default = every 4 steps = hourly)")
    ap.add_argument("--policy-arch", type=int, nargs="+", default=[256, 256],
                    help="Hidden layer sizes for actor+critic MLPs (e.g. 512 512 256)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--bc-init", type=str, default=None,
                    help="Path to a BC-warmstarted checkpoint to seed the actor")

    args = ap.parse_args()

    use_cvar = not args.no_cvar
    use_lag = not args.no_lagrangian
    use_dyna = not args.no_dyna
    use_dr = not args.no_dr
    use_multitask = not args.no_multitask
    dr_scale = 1.0 if use_dr else 0.0

    out_dir = args.out_dir or f"runs/adv_{int(time.time())}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # config dump
    dump_config(out_dir, args, extra={
        "agent": "advanced_TQC",
        "components": {
            "cvar": use_cvar, "lagrangian": use_lag, "dyna": use_dyna,
            "domain_randomization": use_dr, "multi_task": use_multitask,
        },
    })

    fns = [
        make_env_fn(
            args.profile, args.seed + i, args.max_episode_steps,
            use_multitask, dr_scale, task_id=i % N_TASKS,
            trajectory_dir=(out_dir if (args.log_trajectory and i == 0) else None),
            trajectory_every=args.trajectory_every,
        )
        for i in range(args.n_envs)
    ]
    VecCls = SubprocVecEnv if args.use_subproc else DummyVecEnv
    venv = VecCls(fns)
    ep_logger = EpisodeCSVLogger(out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    total_timesteps = args.episodes * args.max_episode_steps

    # Lagrangian setup
    lag = Lagrangian() if use_lag else None

    AgentCls = CVaRTQC if (use_cvar or use_lag) else TQC
    extra_kwargs = {}
    if AgentCls is CVaRTQC:
        extra_kwargs.update(cvar_alpha=args.cvar_alpha if use_cvar else 1.0,
                             lagrangian=lag if use_lag else None)

    init_from = args.resume or args.bc_init
    if init_from and os.path.isfile(init_from):
        print(f"[train] resuming from {init_from}")
        model = AgentCls.load(init_from, env=venv, device=device,
                              tensorboard_log=out_dir, **extra_kwargs)
        model.tensorboard_log = out_dir
    else:
        model = AgentCls(
            policy="MlpPolicy",
            env=venv,
            learning_rate=args.lr,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            gamma=args.gamma,
            train_freq=1,
            gradient_steps=args.utd,        # REDQ-style high UTD
            ent_coef="auto",
            target_entropy=-4.0,
            top_quantiles_to_drop_per_net=args.top_quantiles_drop,
            policy_kwargs=dict(
                net_arch=list(args.policy_arch),
                n_critics=args.n_critics,    # REDQ ensemble
                n_quantiles=25,              # TQC default
            ),
            device=device,
            verbose=1,
            tensorboard_log=out_dir,
            seed=args.seed,
            **extra_kwargs,
        )

    cb_check = CheckpointCallback(
        save_freq=max(1, args.max_episode_steps // args.n_envs * 50),
        save_path=os.path.join(out_dir, "ckpt"),
        name_prefix="adv",
        save_replay_buffer=False,  # too large with ensemble
    )
    cb_adv = AdvancedCallback(
        lagrangian=lag,
        use_cvar=use_cvar,
        alpha_final=args.cvar_alpha,
        total_timesteps=total_timesteps,
        ep_logger=ep_logger,
    )

    print(f"[train] device={device} timesteps={total_timesteps:,} "
          f"n_envs={args.n_envs} flags: "
          f"cvar={use_cvar}({args.cvar_alpha}) lag={use_lag} dyna={use_dyna} "
          f"dr={use_dr} multitask={use_multitask}  "
          f"REDQ:N={args.n_critics} UTD={args.utd}")

    # Dyna callback (replay augmentation) — appended to the callback list
    extra_callbacks = []
    if use_dyna:
        extra_callbacks.append(DynaReplayCallback(
            every_n_steps=args.dyna_every,
            n_branches=args.dyna_branches,
            horizon=args.dyna_horizon,
            profile=args.profile,
            dr_scale=dr_scale,
            multitask_obs=use_multitask,
            seed=args.seed,
            verbose=1,
        ))
    # System monitoring (GPU/CPU/RAM/disk + heartbeat + status.txt)
    extra_callbacks.append(SystemMonitorCallback(
        out_dir=out_dir, period_s=30.0,
        run_label=f"advanced_TQC seed={args.seed}",
    ))

    t0 = time.time()
    try:
        model.learn(total_timesteps=total_timesteps,
                    callback=[cb_check, cb_adv] + extra_callbacks,
                    progress_bar=False, log_interval=1)
    finally:
        ep_logger.close()
        venv.close()
    dt = time.time() - t0
    model.save(os.path.join(out_dir, "final"))
    print(f"[train] done in {dt/60:.1f} min  saved {out_dir}/final.zip")
    print(f"  episodes.csv  -> {out_dir}/episodes.csv")
    if args.log_trajectory:
        print(f"  trajectory.csv -> {out_dir}/trajectory.csv  (subsampled every {args.trajectory_every} steps)")
    print(f"  config.json   -> {out_dir}/config.json")
    print(f"  tensorboard   -> tensorboard --logdir {out_dir}")


if __name__ == "__main__":
    main()
