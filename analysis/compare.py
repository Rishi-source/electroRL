"""Compare any number of trained policies (and B5) across all 5 tasks x 3 profiles.

Usage:
  python -m analysis.compare \
      --b5 \
      --sac runs/poc_sac/final.zip \
      --tqc runs/poc_adv/final.zip \
      --episodes-per-cell 2

Produces a CSV table of (policy, task, profile, lifetime_h, LCOH, kg_H2, dV/dt,
violations) and a summary by policy.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from physics.constants import TASK_NAMES
from env.aem_env import AEMEnv
from agent.eval import evaluate_policy, summarize, EpisodeReport
from analysis.lcoh import lcoh, LCOHParams
from baselines.fixed_protocol import FixedProtocolPolicy


def _load_sb3(path: str):
    """Load a SAC or TQC checkpoint based on filename / try both."""
    from stable_baselines3 import SAC
    from sb3_contrib import TQC
    from agent.tqc_redq import CVaRTQC
    err_messages = []
    for cls in (CVaRTQC, TQC, SAC):
        try:
            return cls.load(path, device="cpu")
        except Exception as e:
            err_messages.append(f"  {cls.__name__}: {e}")
    raise RuntimeError("Could not load checkpoint:\n" + "\n".join(err_messages))


def evaluate_one(policy, name: str, episodes_per_cell: int = 2,
                 max_steps: int = 35_040, dr_scale: float = 0.0,
                 fixed_seed: int = 0, profiles: tuple = ("hybrid", "solar", "wind")):
    """Evaluate one policy across (profile x task) cells, returning list-of-dict eval rows."""
    rows = []
    for profile in profiles:
        for task_id, task_name in enumerate(TASK_NAMES):
            env = AEMEnv(profile_name=profile, task_id=task_id, dr_scale=dr_scale,
                         seed=fixed_seed, max_steps=max_steps,
                         include_task_id_in_obs=False)
            # If the policy expects a 17-d obs (multi-task) but env gives 12-d,
            # we'll wrap with one-hot append. Detect via observation_space.
            try_obs, _ = env.reset(seed=fixed_seed)
            n_obs_policy = None
            if hasattr(policy, "observation_space"):
                n_obs_policy = int(np.prod(policy.observation_space.shape))
            if n_obs_policy is not None and n_obs_policy != try_obs.shape[0]:
                env = AEMEnv(profile_name=profile, task_id=task_id, dr_scale=dr_scale,
                             seed=fixed_seed, max_steps=max_steps,
                             include_task_id_in_obs=True)
            reps = evaluate_policy(policy, env, n_episodes=episodes_per_cell,
                                   seed=fixed_seed)
            for r in reps:
                cost = lcoh(r.total_kg_h2, r.total_kWh_elec, r.lifetime_h)
                rows.append({
                    "policy": name,
                    "profile": profile,
                    "task": task_name,
                    "lifetime_h": r.lifetime_h,
                    "lcoh_$/kg": cost,
                    "kg_h2": r.total_kg_h2,
                    "kWh": r.total_kWh_elec,
                    "soh_final": r.final_soh,
                    "n_starts": r.n_starts,
                    "violations": r.constraint_violations_total,
                    "dVdt_uV_per_h": r.mean_dV_dt_uV_per_h,
                    "cum_reward": r.cumulative_reward,
                })
    return rows


def main():
    """Head-to-head comparison entrypoint: load multiple checkpoints, eval, write final_table.csv."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--b5", action="store_true", help="Include the fixed-protocol B5 policy")
    ap.add_argument("--sac", type=str, default=None, help="Path to vanilla SAC .zip")
    ap.add_argument("--tqc", type=str, default=None, help="Path to advanced TQC .zip")
    ap.add_argument("--episodes-per-cell", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=35040)
    ap.add_argument("--profiles", nargs="+",
                    default=["hybrid", "solar", "wind"])
    ap.add_argument("--out-csv", type=str, default="runs/comparison.csv")
    args = ap.parse_args()

    all_rows = []
    if args.b5:
        all_rows += evaluate_one(FixedProtocolPolicy(), "B5_fixed_protocol",
                                 args.episodes_per_cell, args.max_steps,
                                 profiles=tuple(args.profiles))
    if args.sac:
        m = _load_sb3(args.sac)
        all_rows += evaluate_one(m, "vanilla_SAC",
                                 args.episodes_per_cell, args.max_steps,
                                 profiles=tuple(args.profiles))
    if args.tqc:
        m = _load_sb3(args.tqc)
        all_rows += evaluate_one(m, "advanced_TQC",
                                 args.episodes_per_cell, args.max_steps,
                                 profiles=tuple(args.profiles))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        if all_rows:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {args.out_csv}")

    # Summary
    print("\n=== summary by policy ===")
    by = {}
    for r in all_rows:
        by.setdefault(r["policy"], []).append(r)
    print(f"{'policy':25s}  {'n':3s}  {'lifetime_h':>10s}  {'LCOH $/kg':>10s}  "
          f"{'kg_H2':>8s}  {'dV/dt uV/h':>11s}  {'soh_final':>10s}")
    for pol, rs in by.items():
        life = np.mean([r["lifetime_h"] for r in rs])
        lcoh_v = np.median([r["lcoh_$/kg"] for r in rs])
        kg = np.mean([r["kg_h2"] for r in rs])
        dv = np.nanmean([r["dVdt_uV_per_h"] for r in rs])
        soh = np.mean([r["soh_final"] for r in rs])
        print(f"{pol:25s}  {len(rs):3d}  {life:10.0f}  {lcoh_v:10.2f}  {kg:8.2f}  "
              f"{dv:+11.2f}  {soh:10.4f}")


if __name__ == "__main__":
    main()
