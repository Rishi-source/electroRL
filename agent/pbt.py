"""Population-Based Training (PBT).

A simple PBT loop:
  - Spawn N parallel agents with random hyperparameters drawn from priors.
  - Train each for `epoch_steps` env steps.
  - Rank by mean reward over the last evaluation window.
  - Bottom-quartile agents copy weights from a randomly chosen top-quartile
    agent and mutate hyperparameters by random scaling.
  - Repeat for K epochs.

This script orchestrates via subprocess so each agent runs in a fully isolated
process — necessary because SB3 agents own a torch model, optimizer, and
replay buffer that don't share well across threads.

PBT requires substantial compute (32 agents x N epochs x epoch wall-time).
For a "very strong results" run on 1 GPU expect 4-7 days; on 8 GPUs ~12-24 h.

Usage:
  python -m agent.pbt --population 8 --epochs 5 \
      --epoch-episodes 50 --max-episode-steps 35040
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional

import numpy as np


HYPER_PRIORS = {
    "lr_log10":   (-4.0, 0.4),     # Adam learning rate
    "tau_log10":  (-2.5, 0.3),     # Polyak coefficient
    "batch_log2": (8.0, 0.5),      # batch size
    "ent_target": (-4.0, 1.0),     # target entropy
    "cvar_alpha": (0.10, 0.05),    # CVaR alpha
}


def sample_hypers(rng: np.random.Generator) -> dict:
    """Sample one set of hyperparameters from the PBT priors (lr, tau, batch, target_entropy, cvar_alpha)."""
    return {
        "lr":   float(10.0 ** rng.normal(*HYPER_PRIORS["lr_log10"])),
        "tau":  float(10.0 ** rng.normal(*HYPER_PRIORS["tau_log10"])),
        "batch_size": int(2 ** rng.normal(*HYPER_PRIORS["batch_log2"])),
        "target_entropy": float(rng.normal(*HYPER_PRIORS["ent_target"])),
        "cvar_alpha": float(np.clip(rng.normal(*HYPER_PRIORS["cvar_alpha"]), 0.05, 0.5)),
    }


def mutate_hypers(parent: dict, rng: np.random.Generator) -> dict:
    """Random multiplicative perturbation."""
    child = dict(parent)
    for k in ("lr", "tau"):
        child[k] = parent[k] * float(rng.choice([0.8, 1.0, 1.25]))
    child["batch_size"] = int(parent["batch_size"] * float(rng.choice([0.5, 1.0, 2.0])))
    child["batch_size"] = max(64, min(child["batch_size"], 1024))
    child["target_entropy"] = parent["target_entropy"] + float(rng.normal(0, 0.5))
    child["cvar_alpha"] = float(np.clip(parent["cvar_alpha"] + rng.normal(0, 0.02),
                                        0.05, 0.5))
    return child


def train_agent(agent_id: int, hypers: dict, args, root: Path,
                resume_from: Optional[Path] = None) -> Path:
    """Train one PBT agent for one epoch via subprocess; resumes from `resume_from` if given."""
    out = root / f"agent_{agent_id:02d}"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "agent.train",
        "--episodes", str(args.epoch_episodes),
        "--max-episode-steps", str(args.max_episode_steps),
        "--n-envs", str(args.n_envs),
        "--n-critics", str(args.n_critics),
        "--utd", str(args.utd),
        "--cvar-alpha", str(hypers["cvar_alpha"]),
        "--seed", str(agent_id * 17 + 1),
        "--out-dir", str(out),
    ]
    if resume_from is not None:
        cmd += ["--resume", str(resume_from)]
    if args.use_subproc:
        cmd.append("--use-subproc")
    print(f"[pbt] agent {agent_id} cmd: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return out / "final.zip"


def score_agent(ckpt: Path, args) -> float:
    """Score by mean cumulative reward over a few eval episodes."""
    from analysis.compare import _load_sb3
    from analysis.compare import evaluate_one
    m = _load_sb3(str(ckpt))
    rows = evaluate_one(m, "_pbt_score", args.score_episodes,
                       max_steps=args.max_episode_steps,
                       profiles=("hybrid",))
    return float(np.mean([r["cum_reward"] for r in rows]))


def main():
    """PBT entrypoint: spawn population, train epoch, rank, copy bottom-quartile from top-quartile parents."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--population", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--epoch-episodes", type=int, default=50)
    ap.add_argument("--max-episode-steps", type=int, default=35_040)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--n-critics", type=int, default=10)
    ap.add_argument("--utd", type=int, default=20)
    ap.add_argument("--use-subproc", action="store_true")
    ap.add_argument("--score-episodes", type=int, default=2)
    ap.add_argument("--out-dir", type=str, default="runs/pbt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = Path(args.out_dir)
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)

    rng = np.random.default_rng(args.seed)
    population = [{"id": i, "hypers": sample_hypers(rng), "ckpt": None,
                   "score": -np.inf} for i in range(args.population)]

    for epoch in range(args.epochs):
        print(f"\n══════ PBT epoch {epoch+1}/{args.epochs} ══════")
        epoch_root = root / f"epoch_{epoch+1:02d}"
        epoch_root.mkdir()
        for agent in population:
            ckpt = train_agent(agent["id"], agent["hypers"], args, epoch_root,
                               resume_from=agent["ckpt"])
            agent["ckpt"] = ckpt
            agent["score"] = score_agent(ckpt, args)
        # rank
        population.sort(key=lambda a: a["score"], reverse=True)
        print(f"[pbt] ranked: {[(a['id'], round(a['score'],2)) for a in population]}")
        # exploit/explore: bottom 25% copy a top-25% parent and mutate
        n_top = max(1, args.population // 4)
        n_bot = max(1, args.population // 4)
        for i in range(args.population - n_bot, args.population):
            parent = population[int(rng.integers(0, n_top))]
            population[i]["hypers"] = mutate_hypers(parent["hypers"], rng)
            population[i]["ckpt"] = parent["ckpt"]
            print(f"[pbt] agent {population[i]['id']} copies from {parent['id']}, "
                  f"new hypers: {population[i]['hypers']}")
        # snapshot leaderboard
        with open(root / "leaderboard.json", "w") as f:
            json.dump([{**a, "ckpt": str(a["ckpt"])} for a in population], f, indent=2)

    print("\n=== PBT done ===")
    for a in population:
        print(f"  agent {a['id']:02d}  score={a['score']:.3f}  "
              f"hypers={a['hypers']}  ckpt={a['ckpt']}")


if __name__ == "__main__":
    main()
