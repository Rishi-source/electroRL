"""Multi-task wrapper: rotates `task_id` across the fleet at episode reset.

Used for fleet training. The base env appends a one-hot task-id to obs when
constructed with `include_task_id_in_obs=True`.
"""

from __future__ import annotations

from typing import Optional

import gymnasium as gym
import numpy as np

from physics.constants import N_TASKS, TASK_NAMES
from env.aem_env import AEMEnv


def make_multi_task_env(
    profile_name: str = "hybrid",
    dr_scale: float = 1.0,
    seed: Optional[int] = None,
    initial_task: int = 0,
) -> AEMEnv:
    """Construct a single AEMEnv with task-id one-hot in obs.
    The wrapper below rotates task_id on reset."""
    env = AEMEnv(
        profile_name=profile_name,
        task_id=initial_task,
        dr_scale=dr_scale,
        seed=seed,
        include_task_id_in_obs=True,
    )
    return MultiTaskRotation(env)


class MultiTaskRotation(gym.Wrapper):
    """On every reset, advance task_id round-robin or sample uniformly."""

    def __init__(self, env: AEMEnv, mode: str = "uniform"):
        super().__init__(env)
        assert mode in ("uniform", "round_robin")
        self._mode = mode
        self._counter = 0
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        """On every reset, advance task_id (uniform sample or round-robin) before
        delegating to the underlying AEMEnv.reset()."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self._mode == "uniform":
            self.env.unwrapped.task_id = int(self._rng.integers(0, N_TASKS))
        else:
            self.env.unwrapped.task_id = self._counter % N_TASKS
            self._counter += 1
        return self.env.reset(seed=seed, options=options)
