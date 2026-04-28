"""Multi-seed orchestrator for variance reporting.

Runs the same training command N times with seeds {seed_base, seed_base+1, ...},
aggregates per-seed final_table.csv into a mean +/- std table.

Usage:
  # 5 seeds of vanilla SAC
  python -m agent.multi_seed \
      --method sac --episodes 200 --seeds 5 --seed-base 42 \
      --max-episode-steps 35040 --n-envs 8 --use-subproc \
      --out-dir runs/multi_sac

  # 5 seeds of advanced stack
  python -m agent.multi_seed \
      --method advanced --episodes 200 --seeds 5 --seed-base 42 \
      --bc-init runs/bc/bc_init.zip \
      --out-dir runs/multi_advanced

After all runs complete, prints a summary table with mean/std/p5/p95 of:
  - cumulative reward, lifetime, LCOH, kg_h2, soh, violations
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

from analysis.compare import _load_sb3, evaluate_one
from analysis.lcoh import lcoh
from baselines.fixed_protocol import FixedProtocolPolicy


def train_one_seed(method: str, seed: int, args, root: Path) -> Path:
    """Spawn one seed of `method` via subprocess; returns the path to its `final.zip`."""
    out = root / f"seed_{seed:04d}"
    if method == "sac":
        cmd = [sys.executable, "-m", "agent.train_sac"]
    elif method == "advanced":
        cmd = [sys.executable, "-m", "agent.train"]
    elif method == "ddpg":
        cmd = [sys.executable, "-m", "baselines.ddpg_microgrid"]
    elif method == "sac_no_deg":
        cmd = [sys.executable, "-m", "baselines.sac_no_deg"]
    else:
        raise ValueError(f"unknown --method {method}")
    cmd += [
        "--episodes", str(args.episodes),
        "--max-episode-steps", str(args.max_episode_steps),
        "--n-envs", str(args.n_envs),
        "--seed", str(seed),
        "--out-dir", str(out),
    ]
    if args.use_subproc:
        cmd.append("--use-subproc")
    if method == "advanced":
        cmd += ["--n-critics", str(args.n_critics),
                "--utd", str(args.utd),
                "--cvar-alpha", str(args.cvar_alpha)]
        if args.bc_init:
            cmd += ["--bc-init", args.bc_init]
    print(f"[seed {seed}] {' '.join(cmd)}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[seed {seed}] done in {(time.time()-t0)/60:.1f} min")
    return out / "final.zip"


def evaluate_seed(ckpt_path: Path, name: str, args) -> dict:
    """Evaluate the trained model on the eval profiles, return aggregated metrics."""
    if not ckpt_path.exists():
        return {"error": f"missing {ckpt_path}"}
    m = _load_sb3(str(ckpt_path))
    rows = evaluate_one(m, name, args.eval_episodes_per_cell,
                        args.max_episode_steps, profiles=tuple(args.profiles))
    return {
        "n_rows": len(rows),
        "lifetime_mean": float(np.mean([r["lifetime_h"] for r in rows])),
        "lifetime_p5":   float(np.percentile([r["lifetime_h"] for r in rows], 5)),
        "lcoh_median":   float(np.median([r["lcoh_$/kg"] for r in rows])),
        "kg_h2_mean":    float(np.mean([r["kg_h2"] for r in rows])),
        "soh_mean":      float(np.mean([r["soh_final"] for r in rows])),
        "violations":    float(np.mean([r["violations"] for r in rows])),
        "cum_reward":    float(np.mean([r["cum_reward"] for r in rows])),
    }


def aggregate(per_seed: list[dict]) -> dict:
    """Mean / std / p5 / p95 across seeds for each numeric metric."""
    keys = ("lifetime_mean", "lifetime_p5", "lcoh_median", "kg_h2_mean",
            "soh_mean", "violations", "cum_reward")
    out = {}
    for k in keys:
        vals = np.array([s[k] for s in per_seed if k in s], dtype=float)
        if len(vals) == 0:
            continue
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"]  = float(np.std(vals))
        out[f"{k}_p5"]   = float(np.percentile(vals, 5)) if len(vals) > 1 else float(vals[0])
        out[f"{k}_p95"]  = float(np.percentile(vals, 95)) if len(vals) > 1 else float(vals[0])
    out["n_seeds"] = len(per_seed)
    return out


def main():
    """Multi-seed orchestrator entrypoint: train N seeds, evaluate each, aggregate variance bars."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["sac", "advanced", "ddpg", "sac_no_deg"],
                    default="sac")
    ap.add_argument("--seeds", type=int, default=5, help="Number of seeds to run")
    ap.add_argument("--seed-base", type=int, default=42)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--max-episode-steps", type=int, default=35040)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--use-subproc", action="store_true")
    ap.add_argument("--n-critics", type=int, default=10)
    ap.add_argument("--utd", type=int, default=20)
    ap.add_argument("--cvar-alpha", type=float, default=0.1)
    ap.add_argument("--bc-init", type=str, default=None)
    ap.add_argument("--eval-episodes-per-cell", type=int, default=2)
    ap.add_argument("--profiles", nargs="+", default=["hybrid"])
    ap.add_argument("--out-dir", type=str, default=None)
    args = ap.parse_args()

    root = Path(args.out_dir or f"runs/multi_{args.method}_{int(time.time())}")
    root.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for i in range(args.seeds):
        seed = args.seed_base + i
        ckpt = train_one_seed(args.method, seed, args, root)
        m = evaluate_seed(ckpt, f"{args.method}_s{seed}", args)
        m["seed"] = seed
        per_seed.append(m)

    # Per-seed CSV
    rows_csv = root / "per_seed.csv"
    with open(rows_csv, "w", newline="") as f:
        if per_seed:
            w = csv.DictWriter(f, fieldnames=list(per_seed[0].keys()))
            w.writeheader()
            w.writerows(per_seed)

    # Aggregated summary JSON
    agg = aggregate(per_seed)
    import json
    with open(root / "aggregate.json", "w") as f:
        json.dump(agg, f, indent=2)
    print(f"\n=== {args.method} multi-seed summary (n={agg.get('n_seeds', 0)}) ===")
    for k in ("lifetime_mean", "lcoh_median", "kg_h2_mean", "soh_mean", "violations"):
        m, s = agg.get(f"{k}_mean", float("nan")), agg.get(f"{k}_std", float("nan"))
        print(f"  {k:18s}  {m:10.3f}  +/-  {s:8.3f}")
    print(f"\n  per-seed table: {rows_csv}")
    print(f"  aggregate JSON: {root / 'aggregate.json'}")


if __name__ == "__main__":
    main()
