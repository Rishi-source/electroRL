"""omega3 (degradation-cost weight) sensitivity sweep + Pareto frontier.

Trains N variants of the agent at different ω₃ weights, evaluates each, and
plots the lifetime / LCOH / throughput Pareto frontier. Crucial for the
"very strong results" claim — by sweeping ω₃ we expose the trade-off curve
the paper's single ω₃=2.5 hides.

Usage:
  python -m analysis.pareto \
      --algo advanced \
      --omegas 1.0 2.5 5.0 10.0 20.0 \
      --episodes 100 --max-episode-steps 35040 --n-envs 8

Outputs:
  runs/pareto/<omega>/<full training artifacts>
  runs/pareto/pareto_table.csv
  runs/pareto/pareto_lifetime_vs_lcoh.png
  runs/pareto/pareto_lifetime_vs_throughput.png
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from physics.constants import RewardWeights, TASK_NAMES
from env.aem_env import AEMEnv
from analysis.compare import _load_sb3, evaluate_one
from analysis.lcoh import lcoh
from baselines.fixed_protocol import FixedProtocolPolicy


def train_one(omega3: float, args, root: Path) -> Path:
    """Spawn one omega3 training run via subprocess (env-var override); returns path to its `final.zip`."""
    out = root / f"omega3_{omega3:.2f}"
    cmd = [
        sys.executable, "-m",
        "agent.train" if args.algo == "advanced" else "agent.train_sac",
        "--episodes", str(args.episodes),
        "--max-episode-steps", str(args.max_episode_steps),
        "--n-envs", str(args.n_envs),
        "--seed", str(args.seed),
        "--out-dir", str(out),
    ]
    if args.use_subproc:
        cmd.append("--use-subproc")
    if args.algo == "advanced":
        cmd += ["--n-critics", str(args.n_critics),
                "--utd", str(args.utd),
                "--cvar-alpha", str(args.cvar_alpha)]
    print(f"[pareto] omega3={omega3}: training -> {out}")
    env = os.environ.copy()
    env["AEM_OMEGA_DEG"] = str(omega3)   # picked up by env factory below
    t0 = time.time()
    subprocess.run(cmd, check=True, env=env)
    print(f"[pareto] omega3={omega3} trained in {(time.time()-t0)/60:.1f} min")
    return out / "final.zip"


def evaluate_with_lcoh(policy_path: str, name: str, args) -> dict:
    """Evaluate one trained policy and aggregate to per-policy LCOH/lifetime/violation summary."""
    m = _load_sb3(policy_path)
    rows = evaluate_one(
        m, name, args.eval_episodes_per_cell, args.max_episode_steps,
        profiles=tuple(args.profiles),
    )
    return {
        "policy": name,
        "lifetime_mean": float(np.mean([r["lifetime_h"] for r in rows])),
        "lifetime_p5":   float(np.percentile([r["lifetime_h"] for r in rows], 5)),
        "lcoh_median":   float(np.median([r["lcoh_$/kg"] for r in rows])),
        "kg_h2_mean":    float(np.mean([r["kg_h2"] for r in rows])),
        "soh_mean":      float(np.mean([r["soh_final"] for r in rows])),
        "violations":    float(np.mean([r["violations"] for r in rows])),
    }


def plot_pareto(rows: list[dict], out_dir: Path):
    """Two-panel scatter: lifetime vs LCOH, lifetime vs throughput; one point per omega3 row."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    life = np.array([r["lifetime_mean"] for r in rows])
    lcoh_v = np.array([r["lcoh_median"] for r in rows])
    kg = np.array([r["kg_h2_mean"] for r in rows])
    labels = [r["policy"] for r in rows]

    axes[0].scatter(life, lcoh_v, s=80, c="tab:blue")
    for x, y, lab in zip(life, lcoh_v, labels):
        axes[0].annotate(lab, (x, y), textcoords="offset points",
                         xytext=(5, 5), fontsize=8)
    axes[0].set_xlabel("mean lifetime (h)")
    axes[0].set_ylabel("LCOH ($/kg)")
    axes[0].set_title("Pareto: lifetime vs LCOH")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(life, kg, s=80, c="tab:orange")
    for x, y, lab in zip(life, kg, labels):
        axes[1].annotate(lab, (x, y), textcoords="offset points",
                         xytext=(5, 5), fontsize=8)
    axes[1].set_xlabel("mean lifetime (h)")
    axes[1].set_ylabel("H2 produced (kg/year, per cell)")
    axes[1].set_title("Pareto: lifetime vs throughput")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out = out_dir / "pareto_panels.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


def main():
    """Pareto sweep entrypoint: train at each omega3, evaluate, write CSV + PNG panels."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["advanced", "sac"], default="advanced")
    ap.add_argument("--omegas", type=float, nargs="+",
                    default=[1.0, 2.5, 5.0, 10.0, 20.0])
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--max-episode-steps", type=int, default=35040)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--use-subproc", action="store_true")
    ap.add_argument("--n-critics", type=int, default=10)
    ap.add_argument("--utd", type=int, default=20)
    ap.add_argument("--cvar-alpha", type=float, default=0.1)
    ap.add_argument("--eval-episodes-per-cell", type=int, default=2)
    ap.add_argument("--profiles", nargs="+", default=["hybrid"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="runs/pareto")
    ap.add_argument("--include-b5", action="store_true")
    args = ap.parse_args()

    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    if args.include_b5:
        from analysis.compare import evaluate_one as _eval_one
        b5_rows = _eval_one(FixedProtocolPolicy(), "B5",
                            args.eval_episodes_per_cell, args.max_episode_steps,
                            profiles=tuple(args.profiles))
        rows.append({
            "policy": "B5",
            "lifetime_mean": float(np.mean([r["lifetime_h"] for r in b5_rows])),
            "lifetime_p5":   float(np.percentile([r["lifetime_h"] for r in b5_rows], 5)),
            "lcoh_median":   float(np.median([r["lcoh_$/kg"] for r in b5_rows])),
            "kg_h2_mean":    float(np.mean([r["kg_h2"] for r in b5_rows])),
            "soh_mean":      float(np.mean([r["soh_final"] for r in b5_rows])),
            "violations":    float(np.mean([r["violations"] for r in b5_rows])),
        })

    for w in args.omegas:
        ckpt = train_one(w, args, root)
        rows.append(evaluate_with_lcoh(str(ckpt), f"w3_{w:.2f}", args))

    out_csv = root / "pareto_table.csv"
    with open(out_csv, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {out_csv}")
    plot_pareto(rows, root)

    print("\n=== Pareto summary ===")
    print(f"{'policy':10s} {'life_mean':>9s} {'life_p5':>9s} {'LCOH':>8s} {'kg_H2':>7s} {'viol':>7s}")
    for r in rows:
        print(f"{r['policy']:10s} {r['lifetime_mean']:9.0f} {r['lifetime_p5']:9.0f} "
              f"{r['lcoh_median']:8.2f} {r['kg_h2_mean']:7.2f} {r['violations']:7.2f}")


if __name__ == "__main__":
    main()
