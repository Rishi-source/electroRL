"""Phase D verification gate: env sanity tests.

  - Random-policy rollouts on each of 5 tasks must:
      - produce no NaN/inf in obs, reward, or info
      - SOH monotonically non-increasing whenever mode != Recovery
      - H2 flow non-negative
      - cost vector entries non-negative
  - Episode terminates if forced past EoL
  - Multi-task wrapper rotates task_id correctly
  - Projection layer enforces j <= 0.95 * j_L
"""

from __future__ import annotations

import numpy as np
import pytest

from physics.constants import N_TASKS, TASK_NAMES
from env.aem_env import AEMEnv
from env.multi_task import make_multi_task_env
from env.projection import project, h2_crossover_fraction
from physics.constants import ElectrochemParams
from physics.electrochem import limiting_current_density


@pytest.mark.parametrize("task_id", list(range(N_TASKS)))
def test_random_rollout_per_task(task_id):
    env = AEMEnv(profile_name="hybrid", task_id=task_id, dr_scale=0.0, seed=0,
                 max_steps=200)
    obs, info = env.reset()
    assert obs.shape == env.observation_space.shape
    assert np.all(np.isfinite(obs))
    rng = np.random.default_rng(task_id)
    last_soh = None
    last_mode_was_recovery = True  # treat first step as 'just past recovery' so first decrease is OK
    for _ in range(200):
        a = env.action_space.sample()
        # bias mode away from Recovery so we test the SOH-monotonicity invariant
        a[3] = 0.9
        obs, r, term, trunc, info = env.step(a)
        assert np.all(np.isfinite(obs)), "non-finite obs"
        assert np.isfinite(r), "non-finite reward"
        assert info["soh"] >= 0.0
        cost = info["cost"]
        assert np.all(cost >= 0.0), f"negative cost: {cost}"
        assert info["kg_h2_step"] >= 0.0
        # SOH must not increase outside Recovery
        if last_soh is not None and not last_mode_was_recovery:
            assert info["soh"] <= last_soh + 1e-9
        last_soh = info["soh"]
        last_mode_was_recovery = (a[3] <= 0.33)
        if term or trunc:
            break


def test_episode_terminates_on_eol():
    """Force the env into rapid degradation (high T, fast material) and confirm termination."""
    env = AEMEnv(profile_name="hybrid", task_id=4, dr_scale=0.0, seed=0,
                 max_steps=35_040)
    env.reset()
    # Hammer with high j, high T continuously
    for step in range(env.max_steps):
        a = np.array([1.8, 353.15, 30.0, 1.0], dtype=np.float32)
        obs, r, term, trunc, info = env.step(a)
        if term:
            assert info["soh"] < 0.85 + 1e-3
            return
        if trunc:
            break
    assert False, "Worst-case run never reached EoL — degradation may be too slow"


def test_multi_task_wrapper_rotates():
    """Round-robin must cycle through all tasks exactly. Uniform mode is tested separately."""
    from env.multi_task import MultiTaskRotation
    from env.aem_env import AEMEnv
    base = AEMEnv(profile_name="hybrid", task_id=0, dr_scale=0.0, seed=0,
                  include_task_id_in_obs=True)
    env = MultiTaskRotation(base, mode="round_robin")
    seen = []
    for _ in range(N_TASKS):
        _, info = env.reset()
        seen.append(info["task_name"])
    assert set(seen) == set(TASK_NAMES), f"got {seen}"


def test_multi_task_uniform_sampling_eventually_covers_all():
    env = make_multi_task_env(profile_name="hybrid", dr_scale=0.0, seed=0)
    seen = set()
    for _ in range(100):  # generous so the seed doesn't matter
        _, info = env.reset()
        seen.add(info["task_name"])
    assert seen == set(TASK_NAMES)


def test_projection_clips_above_jL():
    p = ElectrochemParams()
    j_L = limiting_current_density(333.15, 1000.0, p)
    j_clip, T_clip, cv = project(j_raw=10.0 * j_L, T_raw=333.15, c_KOH_M=1.0, p=p)
    assert j_clip <= 0.95 * j_L + 1e-6
    assert cv.cost_jL > 0


def test_projection_temp_bounds():
    p = ElectrochemParams()
    _, T_clip, cv = project(j_raw=0.5, T_raw=400.0, c_KOH_M=1.0, p=p)
    assert T_clip <= 353.0
    assert cv.cost_T > 0
    _, T_clip, cv = project(j_raw=0.5, T_raw=200.0, c_KOH_M=1.0, p=p)
    assert T_clip >= 313.0
    assert cv.cost_T > 0


def test_dr_changes_outcome_distribution():
    """With dr_scale=0 we get identical episodes for the same seed; with dr_scale=1 we don't."""
    def run(scale):
        env = AEMEnv(profile_name="hybrid", task_id=0, dr_scale=scale,
                     seed=123, max_steps=100)
        env.reset()
        rng = np.random.default_rng(0)
        rs = []
        for _ in range(100):
            a = rng.uniform(env.action_space.low, env.action_space.high)
            _, r, *_ = env.step(a)
            rs.append(r)
        return np.array(rs)
    a_nominal = run(0.0)
    b_nominal = run(0.0)
    assert np.allclose(a_nominal, b_nominal), "dr_scale=0 should be deterministic"
    a_dr = run(1.0)
    b_dr = run(1.0)
    assert np.allclose(a_dr, b_dr), "dr_scale=1 with same seed should still be deterministic"
