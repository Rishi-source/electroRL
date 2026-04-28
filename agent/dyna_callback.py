"""Dyna-style replay augmentation as an SB3 BaseCallback.

Every `every_n_steps` env steps, spawn a fresh `n_branches` AEMEnv replicas,
run the *current* policy for `horizon` steps from random initial conditions,
and add those (s, a, r, s', done) transitions into the model's replay buffer.

Because we use the exact same physics simulator that the real env uses, these
imagined transitions have zero model error — they're literally additional real
samples generated faster than environment-time. The "Dyna" label is honest.

Constraints:
  - We cannot fork from arbitrary buffer observations because AEMEnv has
    internal state (degradation, renewable index) not encoded in obs. So we
    initialize each imaginary rollout with a fresh env.reset(), giving us
    diverse start states sampled from the env's initial distribution.
  - Imaginary horizon kept short (default 8 steps) to limit per-callback cost.
  - Imaginary transitions are clearly labeled in info["dyna_imagined"] = True.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from physics.constants import N_TASKS
from env.aem_env import AEMEnv
from env.safety_wrapper import SafetyCostWrapper


class DynaReplayCallback(BaseCallback):
    """Periodic Dyna-style replay augmentation.

    Every `every_n_steps` env steps, runs `n_branches` parallel imaginary envs
    for `horizon` steps using the *current* policy and the same physics simulator,
    then injects those transitions into the model's main replay buffer with
    `info["dyna_imagined"] = True`. Sutton 1991 architecture.
    """

    def __init__(
        self,
        every_n_steps: int = 1000,
        n_branches: int = 4,
        horizon: int = 8,
        profile: str = "hybrid",
        dr_scale: float = 0.0,
        multitask_obs: bool = False,
        seed: int = 0,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.every_n_steps = int(every_n_steps)
        self.n_branches = int(n_branches)
        self.horizon = int(horizon)
        self.profile = profile
        self.dr_scale = float(dr_scale)
        self.multitask_obs = bool(multitask_obs)
        self._rng = np.random.default_rng(seed)
        self._counter = 0
        self._added = 0

    def _make_env(self, task_id: int):
        env = AEMEnv(
            profile_name=self.profile,
            task_id=task_id,
            dr_scale=self.dr_scale,
            seed=int(self._rng.integers(0, 1 << 31)),
            max_steps=max(self.horizon * 4, 100),
            include_task_id_in_obs=self.multitask_obs,
        )
        return SafetyCostWrapper(env)

    def _on_step(self) -> bool:
        self._counter += 1
        if self._counter < self.every_n_steps:
            return True
        self._counter = 0

        if self.model.replay_buffer is None or self.model.replay_buffer.size() < 10:
            return True

        n_envs = getattr(self.model.replay_buffer, "n_envs", 1)
        # Run `n_branches` groups, each group spawns n_envs parallel imaginary envs
        for _ in range(max(1, self.n_branches // max(1, n_envs))):
            envs = [self._make_env(int(self._rng.integers(0, N_TASKS))) for _ in range(n_envs)]
            obs_list = [e.reset()[0] for e in envs]
            done_mask = [False] * n_envs
            for _ in range(self.horizon):
                obs_batch = np.stack(obs_list)
                actions, _ = self.model.predict(obs_batch, deterministic=False)
                next_obs_list, r_list, done_list = [], [], []
                infos = []
                for i, env in enumerate(envs):
                    if done_mask[i]:
                        # repeat the terminal transition (no-op for buffer mass)
                        next_obs_list.append(obs_list[i])
                        r_list.append(0.0)
                        done_list.append(True)
                        infos.append({"dyna_imagined": True})
                        continue
                    next_obs, r, term, trunc, info = env.step(actions[i])
                    next_obs_list.append(next_obs)
                    r_list.append(float(r))
                    done = bool(term)
                    done_list.append(done)
                    infos.append({"dyna_imagined": True})
                    if term or trunc:
                        done_mask[i] = True
                obs_arr = np.stack(obs_list).astype(np.float32)
                next_arr = np.stack(next_obs_list).astype(np.float32)
                act_arr = np.asarray(actions, dtype=np.float32).reshape(n_envs, -1)
                r_arr = np.asarray(r_list, dtype=np.float32)
                done_arr = np.asarray(done_list, dtype=np.bool_)
                self.model.replay_buffer.add(obs_arr, next_arr, act_arr, r_arr, done_arr, infos)
                self._added += n_envs
                obs_list = next_obs_list
                if all(done_mask):
                    break
        self.logger.record("dyna/imagined_transitions_total", float(self._added))
        self.logger.record("dyna/replay_buffer_size", float(self.model.replay_buffer.size()))
        return True
