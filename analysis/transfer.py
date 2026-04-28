"""Out-of-distribution transfer evaluation.

Three types of OOD evaluation, each producing a row in the final CSV:

  1. Held-out task (membrane chemistry): train on tasks {0,1,2,3}, evaluate on
     task 4. Tests cross-membrane generalization (the multi-task fleet's claim).
  2. Held-out renewable profile: train on hybrid+solar, evaluate on wind.
  3. DR-OOD physics: evaluate at physics parameters drawn from a *wider* prior
     than the training DR (Ea_chem ±2σ off, j0 ±50%, etc.).

Usage (after a multitask + DR training run):
  python -m analysis.transfer --policy runs/full_advanced/final.zip \
      --episodes-per-cell 3 --out-csv runs/full_advanced/transfer.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from physics.constants import (
    TASK_NAMES, MULTI_TASK_PARAMS, DR_PRIORS,
    EPISODE_STEPS,
)
from env.aem_env import AEMEnv
from agent.eval import evaluate_policy
from analysis.lcoh import lcoh
from analysis.compare import _load_sb3
from baselines.fixed_protocol import FixedProtocolPolicy


def _eval_on_env(policy, env, n_episodes: int, seed: int = 0) -> dict:
    reps = evaluate_policy(policy, env, n_episodes=n_episodes, seed=seed)
    lifetimes = np.array([r.lifetime_h for r in reps])
    return {
        "lifetime_mean": float(np.mean(lifetimes)),
        "lifetime_std":  float(np.std(lifetimes)),
        "lifetime_p5":   float(np.percentile(lifetimes, 5)) if len(lifetimes) > 1 else float(lifetimes[0]),
        "lcoh_median":   float(np.median([lcoh(r.total_kg_h2, r.total_kWh_elec, r.lifetime_h) for r in reps])),
        "kg_h2_mean":    float(np.mean([r.total_kg_h2 for r in reps])),
        "soh_mean":      float(np.mean([r.final_soh for r in reps])),
        "violations":    float(np.mean([r.constraint_violations_total for r in reps])),
        "n_episodes":    len(reps),
    }


def held_out_task(policy, n_episodes: int, profile: str, max_steps: int,
                  task_id: int = None) -> list[dict]:
    """Eval on each task individually, marking which is held-out.
    Caller decided which task wasn't in training; we just report all."""
    rows = []
    obs_dim = (12 + len(TASK_NAMES)) if hasattr(policy, "observation_space") and \
              int(np.prod(policy.observation_space.shape)) > 12 else 12
    multitask_obs = obs_dim > 12
    for tid, tname in enumerate(TASK_NAMES):
        env = AEMEnv(profile_name=profile, task_id=tid, dr_scale=0.0,
                     seed=tid, max_steps=max_steps,
                     include_task_id_in_obs=multitask_obs)
        m = _eval_on_env(policy, env, n_episodes)
        rows.append({"category": "task", "ood_value": tname, **m})
    return rows


def held_out_profile(policy, n_episodes: int, profiles_to_eval: list[str],
                     max_steps: int) -> list[dict]:
    """Evaluate `policy` on each of `profiles_to_eval` (e.g. solar, wind, hybrid)."""
    multitask_obs = hasattr(policy, "observation_space") and \
                    int(np.prod(policy.observation_space.shape)) > 12
    rows = []
    for prof in profiles_to_eval:
        env = AEMEnv(profile_name=prof, task_id=0, dr_scale=0.0,
                     seed=0, max_steps=max_steps,
                     include_task_id_in_obs=multitask_obs)
        m = _eval_on_env(policy, env, n_episodes)
        rows.append({"category": "profile", "ood_value": prof, **m})
    return rows


def dr_ood_physics(policy, n_episodes: int, profile: str, max_steps: int,
                   ood_scale: float = 2.0) -> list[dict]:
    """Eval with DR scale 2x the training band, drawing physics parameters
    farther into the tails."""
    multitask_obs = hasattr(policy, "observation_space") and \
                    int(np.prod(policy.observation_space.shape)) > 12
    rows = []
    for tid in range(len(TASK_NAMES)):
        env = AEMEnv(profile_name=profile, task_id=tid, dr_scale=ood_scale,
                     seed=tid, max_steps=max_steps,
                     include_task_id_in_obs=multitask_obs)
        m = _eval_on_env(policy, env, n_episodes)
        rows.append({"category": f"DR_x{ood_scale}", "ood_value": TASK_NAMES[tid], **m})
    return rows


def main():
    """OOD transfer-eval entrypoint: held-out task + held-out profile + DR-OOD physics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="Path to .zip checkpoint")
    ap.add_argument("--episodes-per-cell", type=int, default=3)
    ap.add_argument("--max-episode-steps", type=int, default=EPISODE_STEPS)
    ap.add_argument("--out-csv", type=str, default="runs/transfer.csv")
    ap.add_argument("--profile", type=str, default="hybrid",
                    help="Reference profile for task / DR-OOD evals")
    ap.add_argument("--include-b5", action="store_true")
    ap.add_argument("--ood-dr-scale", type=float, default=2.0)
    args = ap.parse_args()

    policies: list[tuple[str, object]] = []
    policies.append(("trained", _load_sb3(args.policy)))
    if args.include_b5:
        policies.append(("B5", FixedProtocolPolicy()))

    all_rows = []
    for name, pol in policies:
        for r in held_out_task(pol, args.episodes_per_cell, args.profile,
                                args.max_episode_steps):
            all_rows.append({"policy": name, **r})
        for r in held_out_profile(pol, args.episodes_per_cell,
                                  ["solar", "wind", "hybrid"],
                                  args.max_episode_steps):
            all_rows.append({"policy": name, **r})
        for r in dr_ood_physics(pol, args.episodes_per_cell,
                                args.profile, args.max_episode_steps,
                                args.ood_dr_scale):
            all_rows.append({"policy": name, **r})

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        if all_rows:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {args.out_csv}")

    # Summary
    print("\n=== Transfer summary ===")
    print(f"{'policy':10s} {'category':12s} {'ood_value':25s} "
          f"{'life_mean':>9s} {'life_p5':>9s} {'LCOH':>7s} {'soh':>6s}")
    for r in all_rows:
        print(f"{r['policy']:10s} {r['category']:12s} {r['ood_value']:25s} "
              f"{r['lifetime_mean']:9.0f} {r['lifetime_p5']:9.0f} "
              f"{r['lcoh_median']:7.2f} {r['soh_mean']:6.3f}")


if __name__ == "__main__":
    main()
