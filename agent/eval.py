"""Roll out a policy on the env, log metrics in the form needed by analysis/."""

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from env.aem_env import AEMEnv


@dataclass
class EpisodeReport:
    """Per-episode evaluation summary: lifetime, kg H2, LCOH inputs, dV/dt slope."""
    task_name: str
    profile_name: str
    p_H2: float
    A_chem_mult: float
    cumulative_reward: float
    lifetime_h: float
    final_soh: float
    n_starts: int
    total_kg_h2: float
    total_kWh_elec: float
    mean_dV_dt_uV_per_h: float
    constraint_violations_total: float
    reward_components: dict = field(default_factory=dict)
    terminated: bool = False
    truncated: bool = False


def _new_components_accum() -> dict:
    return {"r_h2": 0.0, "r_elec": 0.0, "r_deg": 0.0, "r_start": 0.0, "r_life": 0.0}


def evaluate_policy(
    policy: Any,
    env: AEMEnv,
    n_episodes: int = 1,
    deterministic: bool = True,
    seed: Optional[int] = None,
) -> list[EpisodeReport]:
    """Run `n_episodes` rollouts and return per-episode reports."""
    reports: list[EpisodeReport] = []
    for ep in range(n_episodes):
        obs, info = env.reset(seed=None if seed is None else seed + ep)
        accum = _new_components_accum()
        cum_r = 0.0
        cum_kg = 0.0
        cum_kWh = 0.0
        cum_violation = 0.0
        v_history: list[float] = []
        n_starts = 0
        soh = info.get("soh", 1.0)
        last_info = info
        terminated = truncated = False
        while not (terminated or truncated):
            if hasattr(policy, "predict"):
                a, _ = policy.predict(obs, deterministic=deterministic)
            else:
                a = policy(obs)
            obs, r, terminated, truncated, last_info = env.step(np.asarray(a, dtype=np.float32))
            cum_r += r
            for k in accum:
                accum[k] += last_info["reward_components"][k]
            cum_kg += last_info["kg_h2_step"]
            cum_kWh += last_info["P_elec_kW"] * 0.25
            cum_violation += float(np.asarray(last_info["cost"]).sum())
            v_history.append(float(last_info["V_cell"]))
            n_starts = last_info["n_starts"]
            soh = last_info["soh"]
        # estimate dV/dt over the episode (exclude leading edge)
        if len(v_history) > 200:
            v = np.array(v_history[100:])
            t_h = np.arange(len(v)) * 0.25
            slope_uV_per_h = float(np.polyfit(t_h, v, 1)[0] * 1e6)
        else:
            slope_uV_per_h = float("nan")
        reports.append(EpisodeReport(
            task_name=last_info.get("task_name", "?"),
            profile_name=getattr(env.unwrapped, "profile_name", "?"),
            p_H2=getattr(env.unwrapped, "_p_H2", float("nan")),
            A_chem_mult=getattr(env.unwrapped, "_A_chem_mult", 1.0),
            cumulative_reward=cum_r,
            lifetime_h=last_info["lifetime_h"],
            final_soh=soh,
            n_starts=n_starts,
            total_kg_h2=cum_kg,
            total_kWh_elec=cum_kWh,
            mean_dV_dt_uV_per_h=slope_uV_per_h,
            constraint_violations_total=cum_violation,
            reward_components=accum,
            terminated=terminated,
            truncated=truncated,
        ))
    return reports


def summarize(reports: list[EpisodeReport]) -> dict:
    """Aggregate a list of EpisodeReports into mean/std/p5 per metric."""
    if not reports:
        return {}
    keys = ("cumulative_reward", "lifetime_h", "final_soh", "total_kg_h2",
            "total_kWh_elec", "mean_dV_dt_uV_per_h", "constraint_violations_total",
            "n_starts")
    out = {}
    for k in keys:
        vals = np.array([getattr(r, k) for r in reports], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[f"{k}_mean"] = float(np.mean(vals)) if len(vals) else float("nan")
        out[f"{k}_std"] = float(np.std(vals)) if len(vals) else float("nan")
        if len(vals):
            out[f"{k}_p5"] = float(np.percentile(vals, 5))
    return out
