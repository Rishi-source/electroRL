"""B5 — Fixed experimentally-validated protocol (Sustainion-style).

Constant T = 60 C, j tracks available renewable power capped at rated, no
recovery cycling. The simplest sane controller; the paper reports lifetime
~11,800 h and LCOH $3.52/kg for this protocol.
"""

from __future__ import annotations

import numpy as np

from physics.constants import ACTION_HIGH, ACTION_LOW


T_FIXED_K = 333.15      # 60 C
J_MAX = ACTION_HIGH[0]


def fixed_protocol_action(obs: np.ndarray) -> np.ndarray:
    """obs[8] = P_RE (kW). Pick j proportional to available power.
    P_elec ~ V_cell * j * A_cell (single-cell 25 cm^2). Assume V ~ 1.85 V.
    j = P_RE * 1000 / (1.85 * 25)
    """
    P_RE_kW = float(obs[8])
    j_target = np.clip(P_RE_kW * 1000.0 / (1.85 * 25.0), ACTION_LOW[0], J_MAX)
    return np.array([j_target, T_FIXED_K, 30.0, 1.0], dtype=np.float32)


class FixedProtocolPolicy:
    """Stable-baselines3-compatible policy interface (`predict`)."""
    def predict(self, obs, state=None, episode_start=None, deterministic=True):
        """Return the B5 fixed action for one obs or a batch of obs."""
        if obs.ndim == 1:
            return fixed_protocol_action(obs), state
        return np.stack([fixed_protocol_action(o) for o in obs]), state
