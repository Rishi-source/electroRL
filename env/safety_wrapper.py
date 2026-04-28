"""Lightweight wrapper exposing the per-step constraint cost vector at fixed
keys for the Lagrangian agent.

Already populated by AEMEnv in info["cost"]; this wrapper just promotes it to
top-level attributes used by training utilities.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np


class SafetyCostWrapper(gym.Wrapper):
    """Forwards info['cost'] as a separate field. Cheap; mostly here for
    documentation and to make ablations explicit."""

    COST_NAMES = ("crossover", "jL", "T")

    def step(self, action):
        """Forward env step + add `info["cost_dict"]` and `info["cost_total"]`."""
        obs, r, term, trunc, info = self.env.step(action)
        cost = np.asarray(info.get("cost", np.zeros(3)), dtype=np.float32)
        info.setdefault("cost_dict", {n: float(cost[i]) for i, n in enumerate(self.COST_NAMES)})
        info["cost_total"] = float(cost.sum())
        return obs, r, term, trunc, info
