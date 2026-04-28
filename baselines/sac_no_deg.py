"""B2 baseline: SAC trained with omega_3 = 0 (no degradation cost in reward).

Implemented as a thin gym.RewardWrapper around AEMEnv that subtracts the
degradation component the env added internally. Lets us reuse train_sac.py
unchanged.

CLI:
  python -m baselines.sac_no_deg --episodes 6 --max-episode-steps 8000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from physics.constants import EPISODE_STEPS
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper
from agent.train_sac import EpisodeMetricsCallback
from agent.system_monitor import SystemMonitorCallback
from stable_baselines3.common.monitor import Monitor


class ZeroDegRewardWrapper(gym.Wrapper):
    """Subtract the degradation component from reward (set omega_3 effectively 0)."""
    def step(self, action):
        """Forward env.step, then strip the r_deg term from the reward signal."""
        obs, r, term, trunc, info = self.env.step(action)
        comps = info.get("reward_components", {})
        r_deg = comps.get("r_deg", 0.0)
        r = r - r_deg          # since r_deg is already negative, this raises r
        comps["r_deg"] = 0.0   # log it as zero for ablation clarity
        return obs, r, term, trunc, info


def make_env_fn(profile: str, seed: int, max_steps: int):
    """Factory for SubprocVecEnv: AEMEnv -> ZeroDegReward -> Safety -> Monitor."""
    def _thunk():
        env = AEMEnv(profile_name=profile, task_id=0, dr_scale=0.0,
                     seed=seed, max_steps=max_steps,
                     include_task_id_in_obs=False)
        return Monitor(SafetyCostWrapper(ZeroDegRewardWrapper(env)))
    return _thunk


def main():
    """B2 baseline entrypoint: vanilla SAC trained with omega_deg = 0."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--profile", type=str, default="hybrid",
                    choices=["solar", "wind", "hybrid"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-episode-steps", type=int, default=EPISODE_STEPS)
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--use-subproc", action="store_true")
    args = ap.parse_args()

    out_dir = args.out_dir or f"runs/sac_no_deg_{int(time.time())}"
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fns = [make_env_fn(args.profile, args.seed + i, args.max_episode_steps)
           for i in range(args.n_envs)]
    venv = (SubprocVecEnv if args.use_subproc else DummyVecEnv)(fns)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    total_timesteps = args.episodes * args.max_episode_steps
    model = SAC(
        policy="MlpPolicy", env=venv,
        learning_rate=3e-4, buffer_size=1_000_000,
        learning_starts=10_000, batch_size=256, tau=0.005, gamma=0.999,
        train_freq=1, gradient_steps=1,
        ent_coef="auto", target_entropy=-4.0,
        policy_kwargs=dict(net_arch=[256, 256]),
        device=device, verbose=1, tensorboard_log=out_dir, seed=args.seed,
    )
    cb = [
        CheckpointCallback(
            save_freq=max(1, args.max_episode_steps // args.n_envs * 50),
            save_path=str(Path(out_dir) / "ckpt"),
            name_prefix="b2",
        ),
        EpisodeMetricsCallback(),
        SystemMonitorCallback(out_dir=out_dir, period_s=30.0,
                              run_label=f"B2_SAC_no_deg seed={args.seed}"),
    ]
    print(f"[B2 no-deg] device={device} timesteps={total_timesteps:,} out={out_dir}")
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=cb, progress_bar=False)
    model.save(str(Path(out_dir) / "final"))
    print(f"[B2 no-deg] done in {(time.time()-t0)/60:.1f} min  saved {out_dir}/final.zip")


if __name__ == "__main__":
    main()
