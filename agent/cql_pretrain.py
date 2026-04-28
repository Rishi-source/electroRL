"""Phase E0 — Conservative Q-Learning offline pretraining.

Builds an offline replay dataset from teacher rollouts (B5 + MPC + random),
trains a CQL policy on it via d3rlpy, then converts the d3rlpy actor weights
into an SB3 SAC checkpoint that downstream `--bc-init` can consume.

Pipeline:
  1. Roll out (B5 fixed protocol, MPC oracle if --include-mpc, random) on the
     simulator across all 5 tasks; record (s, a, r, s', done).
  2. Train d3rlpy CQL on the merged offline dataset for `cql_steps` updates.
  3. Pull the actor's policy network weights and write them into a fresh
     SB3 SAC model with the same architecture. Save as `<out>/cql_init.zip`.

Why not d3rlpy directly: d3rlpy and SB3 use different policy architectures.
We bridge by extracting layer weights from d3rlpy's NormalPolicy and copying
into SB3's SACPolicy. This works because both use the same MLP body shape
when configured identically.

CLI:
  python -m agent.cql_pretrain --episodes 30 --cql-steps 50000 \
      --out runs/cql_init  --multitask-obs
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sb3_contrib import TQC
from stable_baselines3.common.vec_env import DummyVecEnv

from physics.constants import EPISODE_STEPS, N_TASKS
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper
from baselines.fixed_protocol import FixedProtocolPolicy
from baselines.mpc_oracle import MPCOracle, MPCConfig


def collect_offline_dataset(
    episodes_per_teacher: int,
    profile: str,
    max_steps: int,
    seed: int,
    multitask_obs: bool,
    include_mpc: bool = False,
    include_random: bool = True,
):
    """Roll out teachers, return (obs, action, reward, next_obs, terminal)."""
    teachers: list[tuple[str, object]] = [("B5", FixedProtocolPolicy())]
    if include_mpc:
        teachers.append(("MPC", MPCOracle(profile_name=profile, task_id=0,
                                          dr_scale=0.0,
                                          cfg=MPCConfig(horizon_steps=96, commit_steps=24,
                                                        n_samples=64, seed=seed),
                                          max_steps=max_steps)))
    if include_random:
        teachers.append(("random", None))

    obs_list, act_list, r_list, next_obs_list, term_list = [], [], [], [], []
    for ep in range(episodes_per_teacher):
        for teacher_name, teacher in teachers:
            task_id = ep % N_TASKS
            env = SafetyCostWrapper(AEMEnv(profile_name=profile, task_id=task_id,
                                            dr_scale=0.0, seed=seed + ep * 17,
                                            max_steps=max_steps,
                                            include_task_id_in_obs=multitask_obs))
            obs, _ = env.reset(seed=seed + ep * 17)
            if isinstance(teacher, MPCOracle):
                teacher.attach_env(env)
            while True:
                if teacher is None:
                    a = env.action_space.sample()
                elif hasattr(teacher, "predict"):
                    a, _ = teacher.predict(obs, deterministic=True)
                obs_list.append(obs.copy())
                act_list.append(np.asarray(a, dtype=np.float32))
                next_obs, r, term, trunc, info = env.step(a)
                r_list.append(float(r))
                next_obs_list.append(next_obs.copy())
                term_list.append(bool(term))
                obs = next_obs
                if term or trunc:
                    break
        print(f"  episode {ep+1}/{episodes_per_teacher} done across {len(teachers)} teachers")
    obs_arr = np.stack(obs_list).astype(np.float32)
    act_arr = np.stack(act_list).astype(np.float32)
    r_arr = np.array(r_list, dtype=np.float32)
    next_obs_arr = np.stack(next_obs_list).astype(np.float32)
    term_arr = np.array(term_list, dtype=np.bool_)
    print(f"[CQL] offline dataset: {len(obs_arr)} transitions across "
          f"{len(teachers)} teachers x {episodes_per_teacher} episodes")
    return obs_arr, act_arr, r_arr, next_obs_arr, term_arr


def train_cql_d3rlpy(obs, act, r, next_obs, term, cql_steps: int,
                     batch_size: int = 256, alpha_cql: float = 5.0,
                     device: str = "cpu"):
    """Train d3rlpy CQL on the offline transitions. Returns the trained model."""
    import d3rlpy
    # Build dataset. d3rlpy requires that no transition has BOTH terminal=True
    # and timeout=True. We synthesize a timeout only on the last transition if
    # it wasn't already a terminal.
    timeouts = np.zeros_like(term, dtype=np.bool_)
    if not term[-1]:
        timeouts[-1] = True
    dataset = d3rlpy.dataset.MDPDataset(
        observations=obs, actions=act, rewards=r,
        terminals=term.astype(np.float32),
        timeouts=timeouts.astype(np.float32),
    )
    cql = d3rlpy.algos.CQLConfig(
        actor_learning_rate=3e-4,
        critic_learning_rate=3e-4,
        temp_learning_rate=3e-4,
        alpha_learning_rate=3e-4,
        batch_size=batch_size,
        gamma=0.999,
        tau=0.005,
        n_critics=2,
        actor_encoder_factory=d3rlpy.models.encoders.VectorEncoderFactory([256, 256]),
        critic_encoder_factory=d3rlpy.models.encoders.VectorEncoderFactory([256, 256]),
        conservative_weight=alpha_cql,
    ).create(device=device)
    cql.fit(dataset, n_steps=cql_steps, n_steps_per_epoch=max(1, cql_steps // 5),
            show_progress=False)
    return cql


## d3rlpy NormalPolicy <-> SB3 SACPolicy actor: explicit one-to-one map.
## Both have identical architecture (256-256 ReLU + mu/log_std heads); only
## names differ. Mapping verified by inspecting both state_dict() outputs.
D3RLPY_TO_SB3_ACTOR_KEYS = {
    "_encoder._layers.0.weight": "latent_pi.0.weight",
    "_encoder._layers.0.bias":   "latent_pi.0.bias",
    "_encoder._layers.2.weight": "latent_pi.2.weight",
    "_encoder._layers.2.bias":   "latent_pi.2.bias",
    "_mu.weight":                "mu.weight",
    "_mu.bias":                  "mu.bias",
    "_logstd.weight":            "log_std.weight",
    "_logstd.bias":              "log_std.bias",
}


def export_d3rlpy_actor_to_sb3(cql_model, env, out_path: str,
                                n_critics: int = 10, n_quantiles: int = 25) -> None:
    """Copy actor MLP weights from d3rlpy NormalPolicy into a fresh sb3-contrib
    TQC model so downstream `agent.train --bc-init` (which loads as CVaRTQC)
    has the right critic architecture.

    Uses an EXPLICIT key map (D3RLPY_TO_SB3_ACTOR_KEYS) — no fragile shape+suffix
    matching that could mis-bind log_std weights to mu weights.

    Critics are NOT copied (d3rlpy uses 2 plain Q-nets; we initialize fresh
    quantile critics for online RL to retrain). Online training will warm them
    up before exploiting the actor's bias.
    """
    tqc = TQC("MlpPolicy", env, learning_rate=3e-4, batch_size=256, gamma=0.999,
              top_quantiles_to_drop_per_net=2,
              policy_kwargs=dict(net_arch=[256, 256], n_critics=n_critics,
                                 n_quantiles=n_quantiles),
              verbose=0)

    d3_state = cql_model.impl.policy.state_dict()
    sb_state = tqc.policy.actor.state_dict()
    copied, missing = 0, []
    for d3_key, sb_key in D3RLPY_TO_SB3_ACTOR_KEYS.items():
        if d3_key not in d3_state:
            missing.append(("d3rlpy", d3_key)); continue
        if sb_key not in sb_state:
            missing.append(("sb3", sb_key)); continue
        if d3_state[d3_key].shape != sb_state[sb_key].shape:
            missing.append((f"shape mismatch", f"{d3_key}{tuple(d3_state[d3_key].shape)} -> "
                                                f"{sb_key}{tuple(sb_state[sb_key].shape)}"))
            continue
        sb_state[sb_key] = d3_state[d3_key].clone().detach()
        copied += 1
    tqc.policy.actor.load_state_dict(sb_state, strict=True)
    print(f"[CQL] copied {copied}/{len(D3RLPY_TO_SB3_ACTOR_KEYS)} actor parameters via explicit key map")
    if missing:
        for kind, k in missing:
            print(f"   WARNING [{kind}]: {k}")
    tqc.save(out_path)
    print(f"[CQL] saved as sb3-contrib TQC checkpoint (n_critics={n_critics}, n_quantiles={n_quantiles})")


def main():
    """Phase E0 entrypoint: collect offline data, train d3rlpy CQL, export weights to SB3 TQC."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=10,
                    help="Episodes per teacher (B5, MPC, random)")
    ap.add_argument("--max-episode-steps", type=int, default=1000)
    ap.add_argument("--profile", type=str, default="hybrid")
    ap.add_argument("--cql-steps", type=int, default=10_000)
    ap.add_argument("--alpha-cql", type=float, default=5.0)
    ap.add_argument("--multitask-obs", action="store_true")
    ap.add_argument("--include-mpc", action="store_true",
                    help="Include MPC oracle as a teacher (slow; 5x longer dataset)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="runs/cql_init")
    ap.add_argument("--n-critics", type=int, default=10,
                    help="Match the n_critics used in the downstream agent.train --bc-init load")
    ap.add_argument("--n-quantiles", type=int, default=25)
    args = ap.parse_args()

    Path(args.out).mkdir(parents=True, exist_ok=True)
    print(f"[CQL] collecting offline dataset...")
    obs, act, r, next_obs, term = collect_offline_dataset(
        episodes_per_teacher=args.episodes,
        profile=args.profile,
        max_steps=args.max_episode_steps,
        seed=args.seed,
        multitask_obs=args.multitask_obs,
        include_mpc=args.include_mpc,
    )
    print(f"[CQL] training d3rlpy CQL ({args.cql_steps} steps, alpha={args.alpha_cql})")
    t0 = time.time()
    device = "cuda:0" if torch.cuda.is_available() else "cpu:0"
    cql = train_cql_d3rlpy(obs, act, r, next_obs, term,
                           cql_steps=args.cql_steps, alpha_cql=args.alpha_cql,
                           device=device)
    print(f"[CQL] training done in {(time.time()-t0)/60:.1f} min")
    # Build a placeholder env for the SB3 export
    venv = DummyVecEnv([lambda: SafetyCostWrapper(AEMEnv(profile_name=args.profile,
                                                          task_id=0, dr_scale=0.0,
                                                          seed=0,
                                                          max_steps=args.max_episode_steps,
                                                          include_task_id_in_obs=args.multitask_obs))])
    out_path = str(Path(args.out) / "cql_init.zip")
    export_d3rlpy_actor_to_sb3(cql, venv, out_path,
                                n_critics=args.n_critics, n_quantiles=args.n_quantiles)
    print(f"[CQL] exported -> {out_path}")
    print(f"[CQL] resume online RL with: --bc-init {out_path}")


if __name__ == "__main__":
    main()
