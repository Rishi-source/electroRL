"""Reproduce paper figures FIG4 (training curves) and FIG5 (48-h trajectory).

Reads tensorboard logs from runs/* directories. matplotlib only.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_tb_scalars(logdir: str, tag: str) -> tuple[np.ndarray, np.ndarray]:
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except ImportError:
        return np.array([]), np.array([])
    ea = event_accumulator.EventAccumulator(logdir)
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return np.array([]), np.array([])
    events = ea.Scalars(tag)
    return np.array([e.step for e in events]), np.array([e.value for e in events])


def fig4_training_curves(rundirs: List[str], labels: List[str], out: str):
    """Reproduce paper FIG4: 4-panel grid of (reward, lifetime, SOH, actor loss) per training run."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    metrics = [("rollout/ep_rew_mean", "Episode reward (mean)"),
               ("episode/lifetime_h", "Episode lifetime (h)"),
               ("episode/final_soh", "Final SOH"),
               ("train/actor_loss", "Actor loss")]
    for ax, (tag, title) in zip(axes.flat, metrics):
        for d, lab in zip(rundirs, labels):
            steps, vals = _read_tb_scalars(d, tag)
            if len(steps):
                ax.plot(steps, vals, label=lab, alpha=0.85)
        ax.set_title(title)
        ax.set_xlabel("env step")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


def fig5_trajectory(policy_path: str, out: str, profile: str = "hybrid",
                     hours: int = 48, task_id: int = 0):
    """Reproduce paper FIG5: 4-panel 48-h trace of (P_RE, j, T, SOH) under the given policy."""
    from analysis.compare import _load_sb3
    from env.aem_env import AEMEnv
    import numpy as np
    m = _load_sb3(policy_path) if policy_path else None
    n_steps = hours * 4
    # Detect whether the policy expects a multi-task (17-dim) or single-task (12-dim) obs
    needs_task_id = False
    if m is not None and hasattr(m, "observation_space"):
        needs_task_id = int(np.prod(m.observation_space.shape)) > 12
    env = AEMEnv(profile_name=profile, task_id=task_id, dr_scale=0.0,
                 seed=0, max_steps=n_steps, include_task_id_in_obs=needs_task_id)
    obs, _ = env.reset(seed=0)
    js, ts, modes, sohs, p_RE, V = [], [], [], [], [], []
    for _ in range(n_steps):
        if m is None:
            from baselines.fixed_protocol import fixed_protocol_action
            a = fixed_protocol_action(obs)
        else:
            a, _ = m.predict(obs, deterministic=True)
        obs, r, term, trunc, info = env.step(a)
        js.append(info["j"])
        ts.append(env._last_obs[2])
        modes.append(float(a[3]))
        sohs.append(info["soh"])
        p_RE.append(env._last_obs[8])
        V.append(info["V_cell"])
        if term or trunc:
            break
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    h = np.arange(len(js)) * 0.25
    axes[0].plot(h, p_RE, color="orange")
    axes[0].set_ylabel("P_RE (kW)")
    axes[1].plot(h, js, color="blue", label="j")
    axes[1].set_ylabel("j (A/cm²)")
    axes[2].plot(h, np.array(ts) - 273.15, color="red")
    axes[2].set_ylabel("T (°C)")
    axes[3].plot(h, sohs, color="purple")
    axes[3].set_ylabel("SOH")
    axes[3].set_xlabel("hours")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    plt.suptitle(f"{profile} | task={task_id} | policy={Path(policy_path or 'B5').stem}")
    plt.tight_layout()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundirs", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--out-fig4", default="runs/fig4_training.png")
    ap.add_argument("--policy", default=None)
    ap.add_argument("--out-fig5", default="runs/fig5_trajectory.png")
    args = ap.parse_args()
    if args.rundirs:
        fig4_training_curves(args.rundirs, args.labels or args.rundirs,
                             args.out_fig4)
    fig5_trajectory(args.policy, args.out_fig5)
