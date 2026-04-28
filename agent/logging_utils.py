"""Detailed CSV + JSON logging for training and evaluation.

Three artifacts per run:
  runs/<dir>/config.json     — full run config (hyperparams, seeds, paper constants)
  runs/<dir>/episodes.csv    — one row per episode (aggregates)
  runs/<dir>/trajectory.csv  — one row per env step (high-frequency, optional)

Trajectory logging is opt-in (it's expensive on disk; ~3 MB/episode at 35040 steps).
Set `STEP_LOG_EVERY` to subsample. Set ENABLE_STEP_LOG=False to disable entirely.
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import gymnasium as gym

from physics.constants import (
    CellGeometry, ElectrochemParams, DegradationParams, RewardWeights,
    DR_PRIORS, MULTI_TASK_PARAMS, TASK_NAMES,
)


# ----- run config dump -----------------------------------------------------------

def dump_config(out_dir: str, args_namespace, extra: Optional[dict] = None) -> Path:
    """Write a config.json snapshotting the run setup, paper constants, and DR priors."""
    p = Path(out_dir) / "config.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args_namespace) if args_namespace else {},
        "paper_constants": {
            "CellGeometry": asdict(CellGeometry()),
            "ElectrochemParams": asdict(ElectrochemParams()),
            "DegradationParams": asdict(DegradationParams()),
            "RewardWeights": asdict(RewardWeights()),
        },
        "domain_randomization_priors": {k: list(v) for k, v in DR_PRIORS.items()},
        "multi_task_params": MULTI_TASK_PARAMS,
        "task_names": TASK_NAMES,
        "extra": extra or {},
    }
    with open(p, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return p


# ----- per-episode logger --------------------------------------------------------

EPISODE_FIELDS = [
    "ep_idx", "task_name", "profile_name", "p_H2",
    "A_chem_mult", "Ea_chem", "j0_a_ref",      # DR draws
    "lifetime_h", "final_soh", "final_soh_irrev",
    "n_starts", "total_kg_h2", "total_kWh_elec",
    "mean_dV_dt_uV_per_h", "constraint_violations_total",
    "r_h2", "r_elec", "r_deg", "r_start", "r_life", "cum_reward",
    "lambda_crossover", "lambda_jL", "lambda_T",      # Lagrangian
    "cvar_alpha",
    "wall_time_sec", "terminated", "truncated",
]


class EpisodeCSVLogger:
    """Append-only per-episode CSV writer used by EpisodeMetricsCallback."""
    def __init__(self, out_dir: str):
        self.path = Path(out_dir) / "episodes.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=EPISODE_FIELDS)
        self._writer.writeheader()
        self._fh.flush()
        self._ep_idx = 0
        self._t0 = time.time()

    def log_episode(self, row: dict) -> None:
        """Append one episode-summary row; missing fields default to empty."""
        self._ep_idx += 1
        out = {k: row.get(k, "") for k in EPISODE_FIELDS}
        out["ep_idx"] = self._ep_idx
        out["wall_time_sec"] = round(time.time() - self._t0, 2)
        self._writer.writerow(out)
        self._fh.flush()

    def close(self) -> None:
        """Flush and close the CSV file handle."""
        try:
            self._fh.close()
        except Exception:
            pass


# ----- per-step trajectory logger -----------------------------------------------

STEP_FIELDS = [
    "ep_idx", "step", "t_h",
    "j", "V_cell", "T", "sigma_mem", "c_KOH", "Q_dot_H2",
    "soh", "soh_irrev", "P_RE", "P_RE_forecast", "p_H2", "t_rec",
    "j_set_raw", "T_set_raw", "Q_set_raw", "mode",
    "E_rev", "eta_act", "eta_ohm", "eta_mt", "bubble_loss",
    "reward", "r_h2", "r_elec", "r_deg", "r_start",
    "cost_crossover", "cost_jL", "cost_T",
    "P_elec_kW", "kg_h2_step", "n_starts",
]


class TrajectoryCSVLogger(gym.Wrapper):
    """Wraps env to emit a per-step CSV. Subsample with `every` to limit size."""

    def __init__(self, env, out_dir: str, every: int = 1, max_rows: int = 5_000_000):
        super().__init__(env)
        self.path = Path(out_dir) / "trajectory.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=STEP_FIELDS)
        self._writer.writeheader()
        self._fh.flush()
        self._every = max(1, every)
        self._row_count = 0
        self._max_rows = max_rows
        self._step = 0
        self._ep_idx = 0

    def reset(self, **kwargs):
        """Reset env and increment internal episode counter for the trajectory log."""
        self._ep_idx += 1
        self._step = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        """Forward env step + (every `every` steps) write one trajectory CSV row."""
        obs, r, term, trunc, info = self.env.step(action)
        self._step += 1
        if (self._row_count < self._max_rows) and (self._step % self._every == 0):
            base = self.env.unwrapped if hasattr(self.env, "unwrapped") else self.env
            row = {
                "ep_idx": self._ep_idx,
                "step": self._step,
                "t_h": getattr(base, "_t_cum_h", 0.0),
                "j": info.get("j", 0.0),
                "V_cell": info.get("V_cell", 0.0),
                "T": float(obs[2]),
                "sigma_mem": float(obs[3]),
                "c_KOH": float(obs[4]),
                "Q_dot_H2": float(obs[5]),
                "soh": info.get("soh", 1.0),
                "soh_irrev": info.get("soh_irrev", 1.0),
                "P_RE": float(obs[8]),
                "P_RE_forecast": float(obs[9]),
                "p_H2": float(obs[10]),
                "t_rec": float(obs[11]),
                "j_set_raw": float(action[0]),
                "T_set_raw": float(action[1]),
                "Q_set_raw": float(action[2]),
                "mode": float(action[3]),
                "reward": r,
                "r_h2": info.get("reward_components", {}).get("r_h2", 0.0),
                "r_elec": info.get("reward_components", {}).get("r_elec", 0.0),
                "r_deg": info.get("reward_components", {}).get("r_deg", 0.0),
                "r_start": info.get("reward_components", {}).get("r_start", 0.0),
                "cost_crossover": float(info.get("cost", [0, 0, 0])[0]),
                "cost_jL":        float(info.get("cost", [0, 0, 0])[1]),
                "cost_T":         float(info.get("cost", [0, 0, 0])[2]),
                "P_elec_kW": info.get("P_elec_kW", 0.0),
                "kg_h2_step": info.get("kg_h2_step", 0.0),
                "n_starts": info.get("n_starts", 0),
                "E_rev": "", "eta_act": "", "eta_ohm": "", "eta_mt": "", "bubble_loss": "",
            }
            self._writer.writerow(row)
            self._row_count += 1
        return obs, r, term, trunc, info

    def close(self):
        """Flush trajectory CSV and forward to parent close()."""
        try:
            self._fh.close()
        except Exception:
            pass
        super().close()
