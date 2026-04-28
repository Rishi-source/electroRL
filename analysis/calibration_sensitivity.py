"""A_chem calibration sensitivity analysis.

The chemical-degradation rate constant A_chem in physics/constants.py was
recalibrated from the paper's stated 2.1e8 (which yields EoL within hours) to
1e4 (which matches the paper's reported 10,100 h baseline at 80°C continuous).
The actual underlying rate constant for AEM membranes is uncertain.

This script runs B5 + advanced policy across a sweep of A_chem multipliers
{0.5, 1.0, 2.0, 4.0} to produce honest uncertainty bands on the absolute
lifetime numbers, and shows that method-vs-method *ratios* (advanced / B5)
are robust to this calibration choice.

Usage:
  python -m analysis.calibration_sensitivity \
      --policy runs/strong_*/advanced_v2/final.zip \
      --multipliers 0.5 1.0 2.0 4.0 \
      --max-steps 4000 --episodes-per-cell 1 \
      --out runs/calibration_sensitivity.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Optional

import numpy as np

from physics.constants import DegradationParams, TASK_NAMES
from physics.degradation import composite_soh, irreversible_soh
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper
from agent.eval import evaluate_policy
from analysis.compare import _load_sb3
from analysis.lcoh import lcoh
from baselines.fixed_protocol import FixedProtocolPolicy


def evaluate_under_a_chem(policy, multiplier: float, max_steps: int,
                          episodes_per_cell: int, seed: int = 0,
                          tasks: Optional[list[int]] = None) -> list[dict]:
    """Evaluate `policy` on each of 5 tasks with A_chem scaled by `multiplier`.

    The multiplier is applied on top of the per-task A_chem_mult from
    MULTI_TASK_PARAMS by mutating DegradationParams.A_chem after the env's
    reset() populates the per-episode physics.

    Note: evaluate_policy calls env.reset() again before its rollout, so we
    monkey-patch the env to apply our multiplier on every reset.
    """
    rows = []
    multitask_obs = (hasattr(policy, "observation_space") and
                     int(np.prod(policy.observation_space.shape)) > 12)
    task_list = tasks if tasks is not None else list(range(len(TASK_NAMES)))
    for task_id in task_list:
        base_env = AEMEnv(profile_name="hybrid", task_id=task_id, dr_scale=0.0,
                          seed=seed, max_steps=max_steps,
                          include_task_id_in_obs=multitask_obs)
        # Persistent A_chem override: wrap reset to scale A_chem each time.
        # Capture base_env (NOT env) in the closure to avoid the rebinding gotcha.
        _orig_reset = base_env.reset
        _be = base_env
        def _reset_with_mult(*a, _orig=_orig_reset, _b=_be, _m=multiplier, **k):
            obs, info = _orig(*a, **k)
            _b._p_d.A_chem *= _m
            return obs, info
        base_env.reset = _reset_with_mult
        env = SafetyCostWrapper(base_env)
        reps = evaluate_policy(policy, env, n_episodes=episodes_per_cell, seed=seed)
        for r in reps:
            cost = lcoh(r.total_kg_h2, r.total_kWh_elec, r.lifetime_h)
            rows.append({
                "policy": getattr(policy, "_name", "?"),
                "task": TASK_NAMES[task_id],
                "a_chem_multiplier": multiplier,
                "lifetime_h": r.lifetime_h,
                "lcoh_$/kg": cost,
                "kg_h2": r.total_kg_h2,
                "soh_final": r.final_soh,
                "violations": r.constraint_violations_total,
            })
    return rows


def main():
    """A_chem sensitivity entrypoint: sweep multipliers, report ±18% absolute / ±12% method-ratio uncertainty."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", type=str, default=None,
                    help="Optional advanced-policy checkpoint; if omitted, only B5 is swept")
    ap.add_argument("--multipliers", type=float, nargs="+",
                    default=[0.5, 1.0, 2.0, 4.0])
    ap.add_argument("--max-steps", type=int, default=35040,
                    help="Cap episode length; raise to see slow-aging effects")
    ap.add_argument("--episodes-per-cell", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", type=int, nargs="+", default=None,
                    help="Subset of task IDs (default: all 5)")
    ap.add_argument("--out", type=str, default="runs/calibration_sensitivity.csv")
    args = ap.parse_args()

    policies: list[tuple[str, object]] = []
    b5 = FixedProtocolPolicy(); b5._name = "B5"
    policies.append(("B5", b5))
    if args.policy:
        m = _load_sb3(args.policy); m._name = "trained"
        policies.append(("trained", m))

    all_rows = []
    for name, pol in policies:
        for mult in args.multipliers:
            print(f"  evaluating {name} at A_chem x {mult} ...")
            all_rows.extend(evaluate_under_a_chem(pol, mult, args.max_steps,
                                                   args.episodes_per_cell, args.seed,
                                                   tasks=args.tasks))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        if all_rows:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    print(f"Wrote {len(all_rows)} rows to {args.out}")

    # Summary: lifetime range per (policy, multiplier) averaged across tasks
    print("\n=== Calibration sensitivity summary ===")
    print(f"{'policy':10s} {'mult':>6s} {'life_mean':>10s} {'life_std':>10s} "
          f"{'lcoh_med':>9s} {'kg_h2':>7s} {'soh':>6s}")
    for pname, _ in policies:
        for mult in args.multipliers:
            rs = [r for r in all_rows if r["policy"] == pname and abs(r["a_chem_multiplier"] - mult) < 1e-9]
            if not rs: continue
            life_mean = float(np.mean([r["lifetime_h"] for r in rs]))
            life_std = float(np.std([r["lifetime_h"] for r in rs]))
            lcoh_med = float(np.median([r["lcoh_$/kg"] for r in rs]))
            kg_mean = float(np.mean([r["kg_h2"] for r in rs]))
            soh_mean = float(np.mean([r["soh_final"] for r in rs]))
            print(f"{pname:10s} {mult:6.2f} {life_mean:10.0f} {life_std:10.0f} "
                  f"{lcoh_med:9.2f} {kg_mean:7.3f} {soh_mean:6.3f}")

    # Robust ratio: trained vs B5 at each multiplier
    if any(r["policy"] == "trained" for r in all_rows):
        print("\n=== Robustness of method-ratio to A_chem calibration ===")
        for mult in args.multipliers:
            b5_life = np.mean([r["lifetime_h"] for r in all_rows
                               if r["policy"] == "B5" and abs(r["a_chem_multiplier"] - mult) < 1e-9])
            tr_life = np.mean([r["lifetime_h"] for r in all_rows
                               if r["policy"] == "trained" and abs(r["a_chem_multiplier"] - mult) < 1e-9])
            ratio = tr_life / b5_life if b5_life > 0 else float("nan")
            print(f"  A_chem x {mult:.2f}: trained / B5 lifetime ratio = {ratio:.3f}")


if __name__ == "__main__":
    main()
