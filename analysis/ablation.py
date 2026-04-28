"""Per-component RL ablation table (FIG6 + new advanced-stack ablation).

Trains short variants of the advanced agent with one component disabled at a
time (--no-cvar / --no-lagrangian / --no-dr / --no-multitask) and records
lifetime / LCOH / dV/dt / 5th-percentile lifetime per variant.

Usage:
  python -m analysis.ablation --episodes 4 --max-episode-steps 4000

The full 500-episode ablation requires ~1 GPU-week (8 variants * 36-60 GPU-h
each). For a smoke pass set --episodes 2-4 to confirm the harness works.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from analysis.compare import _load_sb3, evaluate_one
from analysis.lcoh import lcoh
from baselines.fixed_protocol import FixedProtocolPolicy


VARIANTS = [
    ("full",          []),
    ("no_cvar",       ["--no-cvar"]),
    ("no_lagrangian", ["--no-lagrangian"]),
    ("no_dr",         ["--no-dr"]),
    ("no_multitask",  ["--no-multitask"]),
]


def train_variant(name: str, extra: list[str], episodes: int,
                  max_steps: int, n_envs: int, seed: int) -> Path:
    """Spawn one variant of the advanced stack with `extra` CLI flags; returns path to its `final.zip`."""
    out = Path(f"runs/abl_{name}_{int(time.time())}")
    cmd = [
        sys.executable, "-m", "agent.train",
        "--episodes", str(episodes),
        "--max-episode-steps", str(max_steps),
        "--n-envs", str(n_envs),
        "--n-critics", "5",
        "--utd", "4",
        "--seed", str(seed),
        "--out-dir", str(out),
    ] + extra
    print(f"[abl] training {name}: {' '.join(cmd)}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[abl] {name} trained in {(time.time()-t0)/60:.1f} min")
    return out / "final.zip"


def main():
    """Per-component RL ablation entrypoint: train each variant, evaluate, write summary table."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--max-episode-steps", type=int, default=4000)
    ap.add_argument("--n-envs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--episodes-per-cell", type=int, default=1,
                    help="Eval episodes per (variant, task, profile) cell")
    ap.add_argument("--profiles", nargs="+", default=["hybrid"])
    ap.add_argument("--out-csv", default="runs/ablation.csv")
    ap.add_argument("--include-b5", action="store_true")
    args = ap.parse_args()

    # train
    ckpt_paths: dict[str, Path] = {}
    for name, extra in VARIANTS:
        ckpt = train_variant(name, extra, args.episodes,
                             args.max_episode_steps, args.n_envs, args.seed)
        ckpt_paths[name] = ckpt

    # eval
    rows = []
    for name, ckpt in ckpt_paths.items():
        m = _load_sb3(str(ckpt))
        rows += evaluate_one(m, name, args.episodes_per_cell,
                             max_steps=args.max_episode_steps * 4,
                             profiles=tuple(args.profiles))
    if args.include_b5:
        rows += evaluate_one(FixedProtocolPolicy(), "B5",
                             args.episodes_per_cell,
                             max_steps=args.max_episode_steps * 4,
                             profiles=tuple(args.profiles))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    # summary
    print("\n=== ablation summary ===")
    print(f"{'variant':16s} {'lifetime':>9s} {'LCOH':>8s} {'kg_H2':>7s} {'p5_life':>9s} {'soh':>7s}")
    for variant in [v[0] for v in VARIANTS] + (["B5"] if args.include_b5 else []):
        rs = [r for r in rows if r["policy"] == variant]
        if not rs:
            continue
        life = np.mean([r["lifetime_h"] for r in rs])
        p5 = np.percentile([r["lifetime_h"] for r in rs], 5) if len(rs) > 1 else life
        lcoh_v = np.median([r["lcoh_$/kg"] for r in rs])
        kg = np.mean([r["kg_h2"] for r in rs])
        soh = np.mean([r["soh_final"] for r in rs])
        print(f"{variant:16s} {life:9.0f} {lcoh_v:8.2f} {kg:7.2f} {p5:9.0f} {soh:7.3f}")


if __name__ == "__main__":
    main()
