"""Behavioral cloning warm-start for the SAC / TQC actor.

Pipeline:
  1. Roll out a teacher policy (MPC oracle, B5, or any callable) on the env
     for a chosen number of episodes; record (obs, action) pairs.
  2. Train the SAC/TQC actor with supervised loss to clone those actions.
     We MSE-match the actor's mean output to the teacher's actions.
  3. Save the resulting model — pass via --resume to subsequent online RL.

Why this matters: starting RL from a strong-but-suboptimal policy is much
faster than starting from scratch. With unlimited GPU you'd skip BC, but BC
saves ~70% of the convergence time and improves final scores by 5-15% via
better exploration.

CLI:
  python -m agent.bc_warmstart --teacher mpc --episodes 20 --bc-steps 10000 \
      --out runs/bc_warmstart
  python -m agent.bc_warmstart --teacher b5  --episodes 50 --bc-steps 10000
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sb3_contrib import TQC
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from physics.constants import EPISODE_STEPS
from env.aem_env import AEMEnv
from baselines.fixed_protocol import FixedProtocolPolicy
from baselines.mpc_oracle import MPCOracle, MPCConfig


def collect_teacher_transitions(teacher, profile: str, max_steps: int,
                                 n_episodes: int, seed: int = 0,
                                 multitask_obs: bool = False):
    """Roll out the teacher and collect (obs, action) pairs."""
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    for ep in range(n_episodes):
        from physics.constants import N_TASKS
        task_id = ep % N_TASKS if multitask_obs else 0
        env = AEMEnv(profile_name=profile, task_id=task_id, dr_scale=0.0,
                     seed=seed + ep, max_steps=max_steps,
                     include_task_id_in_obs=multitask_obs)
        if isinstance(teacher, MPCOracle):
            teacher.attach_env(env)
        obs, _ = env.reset(seed=seed + ep)
        while True:
            if hasattr(teacher, "predict"):
                a, _ = teacher.predict(obs, deterministic=True)
            else:
                a = teacher(obs)
            obs_list.append(obs.copy())
            act_list.append(np.asarray(a, dtype=np.float32))
            obs, r, term, trunc, info = env.step(a)
            if term or trunc:
                break
        print(f"  episode {ep+1}/{n_episodes}: lifetime={info['lifetime_h']:.0f}h soh={info['soh']:.3f}")
    return np.stack(obs_list), np.stack(act_list)


def make_env(profile: str, max_steps: int, multitask_obs: bool):
    """Build a 1-env DummyVecEnv for the BC supervised loop (training reads obs space from it)."""
    return DummyVecEnv([lambda: AEMEnv(profile_name=profile, task_id=0, dr_scale=0.0,
                                       seed=0, max_steps=max_steps,
                                       include_task_id_in_obs=multitask_obs)])


def bc_train_actor(model, obs: np.ndarray, act: np.ndarray, n_steps: int,
                   batch_size: int = 256, lr: float = 3e-4, device: str = "cpu"):
    """Supervised MSE on the actor's pre-tanh mean against the *normalized*
    teacher action.

    Actions are normalized to [-1, 1] before MSE so each of the 4 dimensions
    contributes equally regardless of its physical scale (otherwise the T
    dimension's ~20 K offset would swamp the j dimension's ~0.1 A/cm^2 offset).
    """
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    act_t = torch.tensor(act, dtype=torch.float32, device=device)
    low = torch.tensor(model.action_space.low, dtype=act_t.dtype, device=device)
    high = torch.tensor(model.action_space.high, dtype=act_t.dtype, device=device)

    # Normalize teacher actions to [-1, 1]
    a_target_n = 2.0 * (act_t - low) / (high - low) - 1.0
    a_target_n = a_target_n.clamp(-1 + 1e-6, 1 - 1e-6)
    # Inverse tanh to recover the pre-squash target the actor's mean should match
    pre_squash_target = torch.atanh(a_target_n)

    n = obs_t.shape[0]
    optim = torch.optim.Adam(model.actor.parameters(), lr=lr)
    losses = []
    rng = np.random.default_rng(0)
    for step in range(n_steps):
        idx = rng.integers(0, n, size=min(batch_size, n))
        o = obs_t[idx]
        target_pre_squash = pre_squash_target[idx]
        target_n = a_target_n[idx]
        if hasattr(model.actor, "action_dist"):
            mean_actions, log_std, _kw = model.actor.get_action_dist_params(o)
        else:
            mean_actions = model.actor(o)
        # Loss in normalized [-1, 1] space — both pre-squash and post-squash terms
        a_pred_n = torch.tanh(mean_actions)
        loss = F.mse_loss(a_pred_n, target_n) + 0.1 * F.mse_loss(mean_actions, target_pre_squash)
        optim.zero_grad()
        loss.backward()
        # Mild gradient clipping so the pre-squash term doesn't blow up
        torch.nn.utils.clip_grad_norm_(model.actor.parameters(), 5.0)
        optim.step()
        losses.append(loss.item())
        if (step + 1) % max(1, n_steps // 10) == 0:
            print(f"  bc step {step+1}/{n_steps}  loss={np.mean(losses[-200:]):.6f}  "
                  f"sample_a_pred_n={a_pred_n[0].detach().cpu().tolist()}  "
                  f"target_n={target_n[0].cpu().tolist()}")
    return losses


def main():
    """BC warm-start entrypoint: collect teacher rollouts, supervised-clone the actor."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", choices=["mpc", "b5"], default="mpc")
    ap.add_argument("--algo", choices=["sac", "tqc"], default="sac")
    ap.add_argument("--profile", type=str, default="hybrid")
    ap.add_argument("--episodes", type=int, default=20,
                    help="Teacher rollouts to collect")
    ap.add_argument("--max-episode-steps", type=int, default=EPISODE_STEPS)
    ap.add_argument("--bc-steps", type=int, default=10_000,
                    help="Supervised gradient steps")
    ap.add_argument("--multitask-obs", action="store_true",
                    help="Use 17-dim obs (task one-hot) — match advanced stack env")
    ap.add_argument("--mpc-samples", type=int, default=256)
    ap.add_argument("--mpc-horizon", type=int, default=192)
    ap.add_argument("--mpc-commit", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="runs/bc_warmstart")
    ap.add_argument("--start-from", type=str, default=None,
                    help="Optional: load a pretrained checkpoint (e.g. CQL output) and "
                         "continue BC fine-tuning on top of it instead of starting fresh.")
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)

    if args.teacher == "mpc":
        teacher = MPCOracle(
            profile_name=args.profile, task_id=0, dr_scale=0.0,
            cfg=MPCConfig(horizon_steps=args.mpc_horizon,
                          commit_steps=args.mpc_commit,
                          n_samples=args.mpc_samples,
                          seed=args.seed),
            max_steps=args.max_episode_steps,
        )
    else:
        teacher = FixedProtocolPolicy()

    print(f"[bc] collecting {args.episodes} teacher episodes from {args.teacher}")
    t0 = time.time()
    obs, act = collect_teacher_transitions(
        teacher, args.profile, args.max_episode_steps,
        args.episodes, seed=args.seed, multitask_obs=args.multitask_obs,
    )
    print(f"[bc] collected {obs.shape[0]} (s,a) pairs in {time.time()-t0:.1f}s")

    venv = make_env(args.profile, args.max_episode_steps, args.multitask_obs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.start_from:
        from pathlib import Path as _P
        if not _P(args.start_from).is_file():
            raise FileNotFoundError(f"--start-from {args.start_from} does not exist")
        print(f"[bc] loading pretrained checkpoint: {args.start_from}  (algo={args.algo})")
        if args.algo == "sac":
            model = SAC.load(args.start_from, env=venv, device=device)
        else:
            model = TQC.load(args.start_from, env=venv, device=device)
    elif args.algo == "sac":
        print(f"[bc] initializing fresh SAC model")
        model = SAC(
            policy="MlpPolicy", env=venv,
            learning_rate=3e-4, buffer_size=1_000_000,
            learning_starts=10_000, batch_size=256, tau=0.005, gamma=0.999,
            ent_coef="auto", target_entropy=-4.0,
            policy_kwargs=dict(net_arch=[256, 256]),
            device=device, verbose=0, seed=args.seed,
        )
    else:
        print(f"[bc] initializing fresh TQC model")
        model = TQC(
            policy="MlpPolicy", env=venv,
            learning_rate=3e-4, buffer_size=1_000_000,
            learning_starts=10_000, batch_size=256, tau=0.005, gamma=0.999,
            ent_coef="auto", target_entropy=-4.0,
            top_quantiles_to_drop_per_net=2,
            policy_kwargs=dict(net_arch=[256, 256], n_critics=10, n_quantiles=25),
            device=device, verbose=0, seed=args.seed,
        )

    print(f"[bc] running {args.bc_steps} supervised steps on actor")
    bc_train_actor(model, obs, act, n_steps=args.bc_steps, device=device)

    out_path = Path(args.out) / "bc_init.zip"
    model.save(str(out_path))
    print(f"[bc] saved {out_path}")
    print("[bc] resume online RL with: --resume " + str(out_path))


if __name__ == "__main__":
    main()
