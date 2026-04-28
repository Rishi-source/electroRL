"""AEM electrolyzer gymnasium env (paper §MDP).

Observation (12 dims): see physics/constants.py OBS_LOW/OBS_HIGH for ordering.
Action (4 dims): [j_set, T_set, Q_set, mode_continuous]; mode bucketed to
  Recovery / Standby / Run after the projection layer.
Reward: paper Eq. 11. info["cost"] returns the per-step constraint costs used
  by the Lagrangian agent. info["reward_components"] breaks down the reward
  into the 5 paper terms for logging.

Termination: SOH < 0.85 (paper §MDP) or end-of-year (35,040 steps).

Domain randomization and multi-task selection are controlled by env kwargs
(`task_id`, `dr_scale`); both default to nominal Sustainion / no DR.
"""

from __future__ import annotations

import math
import os
from dataclasses import asdict
from typing import Any, Optional

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from physics.constants import (
    ACTION_LOW, ACTION_HIGH, OBS_LOW, OBS_HIGH,
    EPISODE_STEPS, EPISODE_DT_S, SECONDS_PER_HOUR,
    CellGeometry, ElectrochemParams, DegradationParams,
    RewardWeights, TASK_NAMES, N_TASKS,
)
from physics.electrochem import (
    cell_voltage, faraday_h2_flow_kg_per_s, faraday_h2_flow_mL_per_min,
    electrical_power_kW, membrane_conductivity,
)
from physics.degradation import (
    update_chemical, update_mechanical, update_bubble,
    bubble_loss_V, composite_soh, irreversible_soh,
    soh_factor_for_conductivity, reset_state,
)
from physics.randomized import sample_episode_params
from env.projection import project
from env.renewables import random_profile_window, PROFILE_NAMES


_DT_H = EPISODE_DT_S / SECONDS_PER_HOUR     # 0.25 h


def _bucket_mode(mode_cont: float) -> str:
    """[0,0.33] -> Recovery, (0.33,0.66] -> Standby, (0.66,1] -> Run."""
    if mode_cont <= 0.33:
        return "Recovery"
    if mode_cont <= 0.66:
        return "Standby"
    return "Run"


class AEMEnv(gym.Env):
    """Single-task AEM electrolyzer environment."""
    metadata = {"render_modes": []}

    def __init__(
        self,
        profile_name: str = "hybrid",
        task_id: int = 0,
        dr_scale: float = 0.0,
        *,
        weights: Optional[RewardWeights] = None,
        seed: Optional[int] = None,
        max_steps: int = EPISODE_STEPS,
        c_KOH_M: float = 1.0,
        Q_set_default_mL_min: float = 30.0,
        include_task_id_in_obs: bool = False,
    ):
        super().__init__()
        assert profile_name in PROFILE_NAMES
        self.profile_name = profile_name
        self.task_id = int(task_id)
        self.dr_scale = float(dr_scale)
        # Optional env-var override for omega_deg (used by Pareto sweep).
        if weights is None:
            base = RewardWeights()
            if "AEM_OMEGA_DEG" in os.environ:
                try:
                    base.omega_deg = float(os.environ["AEM_OMEGA_DEG"])
                except ValueError:
                    pass
            if "AEM_OMEGA_H2" in os.environ:
                try:
                    base.omega_h2 = float(os.environ["AEM_OMEGA_H2"])
                except ValueError:
                    pass
            self.weights = base
        else:
            self.weights = weights
        self.max_steps = int(max_steps)
        self.c_KOH = float(c_KOH_M)
        self.Q_set_default = float(Q_set_default_mL_min)
        self.include_task_id_in_obs = bool(include_task_id_in_obs)

        self.action_space = spaces.Box(
            low=np.array(ACTION_LOW, dtype=np.float32),
            high=np.array(ACTION_HIGH, dtype=np.float32),
            dtype=np.float32,
        )
        if self.include_task_id_in_obs:
            obs_low = np.array(OBS_LOW + [0.0] * N_TASKS, dtype=np.float32)
            obs_high = np.array(OBS_HIGH + [1.0] * N_TASKS, dtype=np.float32)
        else:
            obs_low = np.array(OBS_LOW, dtype=np.float32)
            obs_high = np.array(OBS_HIGH, dtype=np.float32)
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        self._rng = np.random.default_rng(seed)
        self._geom = CellGeometry()
        self._step_idx = 0

        # placeholders, populated in reset()
        self._p_e: ElectrochemParams = ElectrochemParams()
        self._p_d: DegradationParams = DegradationParams()
        self._A_chem_mult = 1.0
        self._deg_state = reset_state(self._p_d)
        self._P_RE = np.zeros(max_steps, dtype=np.float32)
        self._P_RE_forecast = np.zeros(max_steps, dtype=np.float32)
        self._p_H2 = self.weights.p_H2_default
        self._t_rec_h = 0.0
        self._mode_prev = "Run"
        self._t_cum_h = 0.0
        self._V_cell_BoL_lookup: dict = {}
        self._last_obs = np.zeros(self.observation_space.shape[0], dtype=np.float32)
        self._cum_starts = 0
        self._cum_violations = np.zeros(3, dtype=np.float32)

    # ------------------------------------------------------------------ helpers
    def _baseline_voltage(self, j: float, T: float) -> float:
        """V_cell at this (j, T) at SOH=1 (no degradation effects).
        Cached lazily by (round(j,2), round(T,1))."""
        key = (round(float(j), 2), round(float(T), 1))
        v = self._V_cell_BoL_lookup.get(key)
        if v is None:
            v = cell_voltage(j, T, self.c_KOH * 1000.0, self._p_e, self._geom)["V_cell"]
            self._V_cell_BoL_lookup[key] = v
        return v

    def _build_obs(
        self, j: float, V_cell: float, T: float, sigma_mem: float,
        Q_dot_H2: float, P_RE_now: float, P_RE_fore: float,
    ) -> np.ndarray:
        soh = composite_soh(self._deg_state, self._p_d)
        base = np.array([
            j,
            V_cell,
            T,
            sigma_mem,
            self.c_KOH,
            Q_dot_H2,
            self._t_cum_h,
            soh,
            P_RE_now,
            P_RE_fore,
            self._p_H2,
            self._t_rec_h,
        ], dtype=np.float32)
        if self.include_task_id_in_obs:
            one_hot = np.zeros(N_TASKS, dtype=np.float32)
            one_hot[self.task_id % N_TASKS] = 1.0
            return np.concatenate([base, one_hot])
        return base

    # --------------------------------------------------------------------- API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Initialize a new episode: sample DR physics, reload renewable window,
        sample episode-specific p_H2 from U[3, 6]. Returns (obs, info)."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_idx = 0
        self._t_cum_h = 0.0
        self._t_rec_h = 0.0
        self._mode_prev = "Run"
        self._cum_starts = 0
        self._cum_violations[:] = 0.0
        self._V_cell_BoL_lookup = {}

        self._p_e, self._p_d, self._A_chem_mult = sample_episode_params(
            self.task_id, self._rng, dr_scale=self.dr_scale
        )
        # apply contact resistance override sampled by DR
        if hasattr(self._p_e, "R_contact_override"):
            self._geom = CellGeometry(R_contact=self._p_e.R_contact_override)
        else:
            self._geom = CellGeometry()
        self._deg_state = reset_state(self._p_d)

        self._P_RE, self._P_RE_forecast = random_profile_window(
            self._rng, self.profile_name, window_len=self.max_steps
        )
        # H2 price sampled per episode in $3-$6 range (paper sweep)
        self._p_H2 = float(self._rng.uniform(3.0, 6.0))

        # initial state at t=0: assume warm-running at j=0.5 A/cm^2, T=333 K
        T0 = 333.15
        j0 = 0.5
        v0 = cell_voltage(j0, T0, self.c_KOH * 1000.0, self._p_e, self._geom)["V_cell"]
        sigma0 = membrane_conductivity(T0, self._p_e, soh_factor=1.0)
        Q0 = faraday_h2_flow_mL_per_min(j0, self._geom, T0)
        obs = self._build_obs(j0, v0, T0, sigma0, Q0,
                              float(self._P_RE[0]), float(self._P_RE_forecast[0]))
        self._last_obs = obs
        info = {
            "task_id": self.task_id,
            "task_name": TASK_NAMES[self.task_id % N_TASKS],
            "p_H2": self._p_H2,
            "A_chem_mult": self._A_chem_mult,
        }
        return obs, info

    def step(self, action):
        """Apply one 4-dim action: project for safety, update degradation by 15 min,
        compute V_cell + H2 flow + reward, return (obs, reward, terminated, truncated, info)."""
        action = np.asarray(action, dtype=np.float32).flatten()
        j_raw, T_raw, Q_raw, mode_cont = action.tolist()

        # ----- 1) projection -----
        j_clip, T_clip, costs = project(j_raw, T_raw, self.c_KOH, self._p_e)
        Q_clip = float(np.clip(Q_raw, ACTION_LOW[2], ACTION_HIGH[2]))

        mode = _bucket_mode(float(mode_cont))
        in_recovery = (mode == "Recovery")
        in_standby = (mode == "Standby")
        # Actual current actually applied
        if mode == "Run":
            j = j_clip
        else:
            j = 0.0

        # ----- 2) update degradation over dt -----
        update_chemical(self._deg_state, T_clip, _DT_H, self._p_d)
        # mechanical: only on Standby->Run transition
        new_starts = 0
        if (self._mode_prev != "Run") and (mode == "Run"):
            new_starts = 1
            self._cum_starts += 1
        update_mechanical(self._deg_state, new_starts, self._p_d)
        update_bubble(self._deg_state, _DT_H, in_recovery, self._p_d)
        if in_recovery:
            self._t_rec_h = 0.0
        else:
            self._t_rec_h = min(self._t_rec_h + _DT_H, ACTION_HIGH[2])

        # ----- 3) compute V_cell, H2 flow, P_elec -----
        soh_factor = soh_factor_for_conductivity(self._deg_state, self._p_d)
        bub_V = bubble_loss_V(self._deg_state, self._p_d)
        sigma = membrane_conductivity(T_clip, self._p_e, soh_factor=soh_factor)
        v_dict = cell_voltage(
            j, T_clip, self.c_KOH * 1000.0, self._p_e, self._geom,
            soh_factor=soh_factor, bubble_loss_V=bub_V,
        )
        V_cell = float(v_dict["V_cell"])
        Q_H2_mL = faraday_h2_flow_mL_per_min(j, self._geom, T_clip)
        m_H2_kg_s = faraday_h2_flow_kg_per_s(j, self._geom)
        P_elec_kW = electrical_power_kW(j, V_cell, self._geom)

        # ----- 4) reward (paper Eq. 11) -----
        w = self.weights
        dt_h = w.delta_t_h

        # H2 revenue: kg_per_step * $/kg
        kg_step = m_H2_kg_s * EPISODE_DT_S
        r_h2 = w.omega_h2 * kg_step * self._p_H2

        # Electricity cost
        r_elec = -w.omega_elec * P_elec_kW * dt_h * w.c_elec_default

        # Degradation cost: scale (delta V_irreversible / V) * P_rated * c_capex / lifetime
        # Subtract bubble (recoverable) so we don't penalize transient losses.
        v_baseline = self._baseline_voltage(j, T_clip) if j > 1e-3 else V_cell
        dV_irrev = max(0.0, (V_cell - bub_V) - v_baseline)
        # Amortize capex over a 14000-h target lifetime (paper's headline) per step
        TARGET_LIFETIME_H = 14_000.0
        c_deg = (dV_irrev / max(V_cell, 0.5)) * self._geom.P_rated_kW * w.c_capex_per_kW \
                * (dt_h / TARGET_LIFETIME_H)
        r_deg = -w.omega_deg * c_deg

        # Start-stop penalty
        r_start = -w.omega_start * w.C_start * (1.0 if new_starts > 0 else 0.0)

        # Lifetime bonus accrues if we end the year above SOH_eol
        r = r_h2 + r_elec + r_deg + r_start
        components = {
            "r_h2": r_h2, "r_elec": r_elec, "r_deg": r_deg, "r_start": r_start,
            "r_life": 0.0,
        }

        # ----- 5) bookkeeping -----
        self._mode_prev = mode
        self._t_cum_h += dt_h
        self._step_idx += 1
        self._cum_violations += np.array(costs.as_tuple(), dtype=np.float32)

        soh_now = composite_soh(self._deg_state, self._p_d)
        soh_irrev = irreversible_soh(self._deg_state, self._p_d)
        # EoL gate is on irreversible SOH so bubble saturation cannot terminate.
        terminated = bool(soh_irrev < self._p_d.SOH_eol)
        truncated = bool(self._step_idx >= self.max_steps)

        # End-of-episode bonus (only credited at success)
        if truncated and not terminated and soh_irrev >= self._p_d.SOH_eol:
            r_life = w.omega_life
            r += r_life
            components["r_life"] = r_life

        # ----- 6) build next obs -----
        idx = min(self._step_idx, self.max_steps - 1)
        P_RE_now = float(self._P_RE[idx])
        P_RE_fore = float(self._P_RE_forecast[idx])
        obs = self._build_obs(j, V_cell, T_clip, sigma, Q_H2_mL, P_RE_now, P_RE_fore)
        self._last_obs = obs

        info = {
            "cost": np.array(costs.as_tuple(), dtype=np.float32),
            "reward_components": components,
            "soh": soh_now,
            "soh_irrev": soh_irrev,
            "lifetime_h": self._t_cum_h,
            "n_starts": self._cum_starts,
            "V_cell": V_cell,
            "j": j,
            "P_elec_kW": P_elec_kW,
            "kg_h2_step": kg_step,
            "task_name": TASK_NAMES[self.task_id % N_TASKS],
            "task_id": int(self.task_id),
            "profile_name": self.profile_name,
            "p_H2": float(self._p_H2),
            "A_chem_mult": float(self._A_chem_mult),
        }
        return obs, float(r), terminated, truncated, info
