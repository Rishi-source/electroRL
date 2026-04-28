"""Vanilla SAC training (Phase E-vanilla, paper baseline).

Single-task, no domain randomization, no CQL warm-start, no Lagrangian, no Dyna.
Pure stable-baselines3 SAC with the paper's hyperparameters. The output of this
script is the headline "paper baseline" the advanced stack must beat.

CLI:
  python -m agent.train_sac --episodes 500   # paper-faithful
  python -m agent.train_sac --episodes 10    # smoke / proof-of-concept

Checkpoints + tensorboard logs land under runs/sac_<timestamp>/.
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from physics.constants import EPISODE_STEPS
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper
from agent.logging_utils import (
    dump_config, EpisodeCSVLogger, TrajectoryCSVLogger,
)
from agent.system_monitor import SystemMonitorCallback
from stable_baselines3.common.monitor import Monitor


def make_env_fn(profile_name: str = "hybrid", task_id: int = 0,
                seed: int = 0, max_steps: int = EPISODE_STEPS,
                trajectory_dir: str | None = None,
                trajectory_every: int = 1):
    """Factory for SubprocVecEnv: AEMEnv -> Safety -> Monitor -> (optional Trajectory). Single-task, no DR."""
    def _thunk():
        env = AEMEnv(
            profile_name=profile_name,
            task_id=task_id,
            dr_scale=0.0,                 # vanilla = no DR
            seed=seed,
            max_steps=max_steps,
            include_task_id_in_obs=False,
        )
        env = SafetyCostWrapper(env)
        # Monitor wraps episode end so info["episode"] is populated for callbacks/CSV
        env = Monitor(env)
        if trajectory_dir:
            env = TrajectoryCSVLogger(env, trajectory_dir, every=trajectory_every)
        return env
    return _thunk


class EpisodeMetricsCallback(BaseCallback):
    """Log per-episode aggregates to tensorboard AND a CSV file.

    SB3 by default logs ep_reward_mean from a rolling buffer; we add SOH /
    lifetime / dV/dt / starts and write a per-episode CSV via EpisodeCSVLogger.
    """
    def __init__(self, ep_logger: EpisodeCSVLogger | None = None):
        super().__init__()
        self._ep_count = 0
        self._ep_logger = ep_logger

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            ep = info.get("episode")
            if ep is None:
                continue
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
                    "terminated": False,
                    "truncated": True,
                }
                self._ep_logger.log_episode(row)
        return True


def main():
    """Vanilla SAC entrypoint (paper baseline): plain SB3 SAC with paper hyperparameters."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--profile", type=str, default="hybrid",
                    choices=["solar", "wind", "hybrid"])
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episode-steps", type=int, default=EPISODE_STEPS,
                    help="Cap episode length (set lower for quick smoke runs)")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--use-subproc", action="store_true",
                    help="Use SubprocVecEnv (true parallelism); default DummyVecEnv")
    ap.add_argument("--log-trajectory", action="store_true",
                    help="Write per-step trajectory CSV from env 0 (~3 MB/episode)")
    ap.add_argument("--trajectory-every", type=int, default=4,
                    help="Subsample factor for trajectory log (default = every 4 steps = hourly)")
    ap.add_argument("--policy-arch", type=int, nargs="+", default=[256, 256],
                    help="Hidden layer sizes for actor+critic MLPs (e.g. 512 512 256)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--bc-init", type=str, default=None,
                    help="Path to a BC-warmstarted checkpoint (e.g. runs/bc_warmstart/bc_init.zip)")
    args = ap.parse_args()

    total_timesteps = args.episodes * args.max_episode_steps
    out_dir = args.out_dir or f"runs/sac_{int(time.time())}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # config dump (provenance)
    dump_config(out_dir, args, extra={"agent": "vanilla_SAC"})

    # vec env — only env-0 emits the trajectory CSV
    fns = [
        make_env_fn(
            args.profile, args.task_id, args.seed + i,
            max_steps=args.max_episode_steps,
            trajectory_dir=(out_dir if (args.log_trajectory and i == 0) else None),
            trajectory_every=args.trajectory_every,
        )
        for i in range(args.n_envs)
    ]
    VecCls = SubprocVecEnv if args.use_subproc else DummyVecEnv
    venv = VecCls(fns)
    ep_logger = EpisodeCSVLogger(out_dir)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.bc_init and os.path.isfile(args.bc_init):
        print(f"[train_sac] loading BC warm-start from {args.bc_init}")
        model = SAC.load(args.bc_init, env=venv, device=device,
                         tensorboard_log=out_dir, verbose=1)
        # Force-set tensorboard_log on the loaded model — SB3 sometimes ignores
        # the kwarg when loading from a checkpoint that had None.
        model.tensorboard_log = out_dir
    else:
        model = SAC(
            policy="MlpPolicy",
            env=venv,
            learning_rate=args.lr,
            buffer_size=1_000_000,
            learning_starts=10_000,
            batch_size=256,
            tau=0.005,
            gamma=args.gamma,
            train_freq=1,
            gradient_steps=1,
            ent_coef="auto",
            target_entropy=-4.0,
            policy_kwargs=dict(net_arch=list(args.policy_arch)),
            device=device,
            verbose=1,
            tensorboard_log=out_dir,
            seed=args.seed,
        )
    print(f"[train_sac] device={device} timesteps={total_timesteps:,} "
          f"n_envs={args.n_envs} out={out_dir}")

    cb_check = CheckpointCallback(
        save_freq=max(1, args.max_episode_steps // args.n_envs * 50),
        save_path=os.path.join(out_dir, "ckpt"),
        name_prefix="sac",
        save_replay_buffer=True,
    )
    cb_metrics = EpisodeMetricsCallback(ep_logger=ep_logger)
    cb_sysmon = SystemMonitorCallback(out_dir=out_dir, period_s=30.0,
                                      run_label=f"vanilla_SAC seed={args.seed}")

    t0 = time.time()
    try:
        model.learn(total_timesteps=total_timesteps,
                    callback=[cb_check, cb_metrics, cb_sysmon],
                    progress_bar=False, log_interval=1)
    finally:
        ep_logger.close()
        venv.close()
    dt = time.time() - t0
    model.save(os.path.join(out_dir, "final"))
    print(f"[train_sac] done in {dt/60:.1f} min  saved {out_dir}/final.zip")
    print(f"  episodes.csv  -> {out_dir}/episodes.csv")
    if args.log_trajectory:
        print(f"  trajectory.csv -> {out_dir}/trajectory.csv  (subsampled every {args.trajectory_every} steps)")
    print(f"  config.json   -> {out_dir}/config.json")
    print(f"  tensorboard   -> tensorboard --logdir {out_dir}")


if __name__ == "__main__":
    main()
