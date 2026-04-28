"""B3 baseline: DDPG with linear electrolyzer efficiency surrogate.

The paper compares against a DDPG microgrid dispatcher that does *not* model
degradation explicitly. We mirror that here: SB3 DDPG with the same env but
the degradation cost zeroed out of the reward (so the agent only optimizes
for instantaneous H2 revenue minus electricity, without lifetime awareness).

Implementation notes:
  - DDPG is deterministic; we use OU noise for exploration.
  - Same network architecture as paper (256-256 MLP).
  - The "linear efficiency surrogate" claim is satisfied because no degradation
    feedback is included in the reward; from the agent's perspective the
    H2-per-kWh ratio is purely a function of (j, T, V_cell) — which is exactly
    Faraday + Butler-Volmer at nominal SOH.

CLI:
  python -m baselines.ddpg_microgrid --episodes 500 --n-envs 8 --use-subproc
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from physics.constants import EPISODE_STEPS
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper
from agent.train_sac import EpisodeMetricsCallback
from agent.system_monitor import SystemMonitorCallback
from agent.logging_utils import dump_config, EpisodeCSVLogger


class ZeroDegRewardWrapper(gym.Wrapper):
    """Strip the degradation cost component from the reward (DDPG sees only
    H2 revenue - electricity)."""
    def step(self, action):
        """Forward env.step, then strip r_deg so DDPG doesn't see degradation cost."""
        obs, r, term, trunc, info = self.env.step(action)
        comps = info.get("reward_components", {})
        r_deg = comps.get("r_deg", 0.0)
        r = r - r_deg
        comps["r_deg"] = 0.0
        return obs, r, term, trunc, info


def make_env_fn(profile: str, seed: int, max_steps: int):
    """Factory for SubprocVecEnv: AEMEnv -> ZeroDegReward -> Safety -> Monitor."""
    def _thunk():
        env = AEMEnv(profile_name=profile, task_id=0, dr_scale=0.0,
                     seed=seed, max_steps=max_steps,
                     include_task_id_in_obs=False)
        env = ZeroDegRewardWrapper(env)
        env = SafetyCostWrapper(env)
        env = Monitor(env)
        return env
    return _thunk


def main():
    """B3 baseline entrypoint: SB3 DDPG with OU exploration noise + ZeroDegReward."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--profile", type=str, default="hybrid")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episode-steps", type=int, default=EPISODE_STEPS)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--use-subproc", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or f"runs/b3_ddpg_{int(time.time())}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    dump_config(out_dir, args, extra={"agent": "B3_DDPG"})

    fns = [make_env_fn(args.profile, args.seed + i, args.max_episode_steps)
           for i in range(args.n_envs)]
    venv = (SubprocVecEnv if args.use_subproc else DummyVecEnv)(fns)
    ep_logger = EpisodeCSVLogger(out_dir)

    n_act = venv.action_space.shape[-1]
    action_noise = OrnsteinUhlenbeckActionNoise(
        mean=np.zeros(n_act), sigma=0.2 * np.ones(n_act),
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DDPG(
        policy="MlpPolicy", env=venv,
        learning_rate=3e-4, buffer_size=1_000_000,
        learning_starts=10_000, batch_size=256, tau=0.005, gamma=0.999,
        train_freq=1, gradient_steps=1,
        action_noise=action_noise,
        policy_kwargs=dict(net_arch=[256, 256]),
        device=device, verbose=1, tensorboard_log=out_dir, seed=args.seed,
    )

    cb_check = CheckpointCallback(
        save_freq=max(1, args.max_episode_steps // args.n_envs * 50),
        save_path=str(Path(out_dir) / "ckpt"),
        name_prefix="b3",
        save_replay_buffer=False,
    )
    cb_metrics = EpisodeMetricsCallback(ep_logger=ep_logger)
    cb_sysmon = SystemMonitorCallback(out_dir=out_dir, period_s=30.0,
                                       run_label=f"B3_DDPG seed={args.seed}")

    print(f"[B3 DDPG] device={device} timesteps={args.episodes*args.max_episode_steps:,} out={out_dir}")
    t0 = time.time()
    try:
        model.learn(total_timesteps=args.episodes * args.max_episode_steps,
                    callback=[cb_check, cb_metrics, cb_sysmon], log_interval=1)
    finally:
        ep_logger.close()
        venv.close()
    model.save(str(Path(out_dir) / "final"))
    print(f"[B3 DDPG] done in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
