"""TQC subclass with CVaR_alpha actor objective and Lagrangian penalty.

Inherits from sb3_contrib.TQC. Overrides .train() with a near-verbatim copy of
sb3_contrib.TQC.train(), changing only:
  - the actor's value aggregator (CVaR_alpha lower-tail mean instead of .mean())
  - an additive Lagrangian penalty on safety-cost violations

REDQ ensemble = TQC's `n_critics > 2` + `gradient_steps > 1`. We rely on TQC for
that; no override needed.

Cost vector
-----------
The three constraint costs (cost_crossover, cost_jL, cost_T) are deterministic
functions of (j_raw, T_raw, c_KOH). We recompute them analytically inside the
actor loss (`_analytical_cost`) using the *nominal* ElectrochemParams. This
avoids needing a learned cost predictor and the Lagrangian penalty is fully
differentiable in the action.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch as th
from sb3_contrib import TQC
from sb3_contrib.common.utils import quantile_huber_loss
from stable_baselines3.common.utils import polyak_update

from physics.constants import ElectrochemParams, ACTION_LOW, ACTION_HIGH, F_FARADAY
from env.projection import (
    H2_CROSSOVER_E_PERM_KJ_PER_MOL,
    H2_CROSSOVER_K_PERM,
    H2_CROSSOVER_LEL_FRACTION,
    H2_CROSSOVER_T_REF_K,
    J_LIMIT_FRACTION,
)


class CVaRTQC(TQC):
    """TQC variant: CVaR_alpha actor objective + Lagrangian safety penalty."""

    def __init__(self, *args, cvar_alpha: float = 0.1, lagrangian=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._cvar_alpha = float(cvar_alpha)
        self._lag = lagrangian
        self._cost_phys = ElectrochemParams()

    def set_cvar_alpha(self, alpha: float) -> None:
        """Update the CVaR-α level (called by the schedule in cvar_anneal)."""
        self._cvar_alpha = float(alpha)

    def _analytical_cost(self, obs: th.Tensor, action: th.Tensor) -> th.Tensor:
        """Per-(s,a) cost vector (cost_crossover, cost_jL, cost_T). Differentiable in action."""
        j_raw = action[:, 0]
        T_raw = action[:, 1]
        c_KOH = obs[:, 4].clamp(min=0.5, max=3.0)

        T_lo, T_hi = float(ACTION_LOW[1]), float(ACTION_HIGH[1])
        cost_T = th.relu(T_lo - T_raw) + th.relu(T_raw - T_hi)

        # j_L = n_e * F * D(T) * c_OH (mol/m^3) / delta_diff   [A/m^2 -> A/cm^2 by 1e-4]
        T_clip = T_raw.clamp(T_lo, T_hi)
        D = self._cost_phys.D_OH * (T_clip / 333.15)
        delta = self._cost_phys.delta_diff
        n_e = self._cost_phys.n_e
        j_L = (n_e * F_FARADAY * D * (c_KOH * 1000.0) / delta) * 1e-4   # A/cm^2
        cap = J_LIMIT_FRACTION * j_L
        cost_jL = th.relu(j_raw - cap) / cap.clamp(min=1e-3)

        # Same H2-crossover model as env/projection.py — single source of truth
        R_kJ = 8.314e-3
        cof = (H2_CROSSOVER_K_PERM * j_raw.clamp(min=0.0)
               * th.exp(H2_CROSSOVER_E_PERM_KJ_PER_MOL / R_kJ
                        * (1.0 / H2_CROSSOVER_T_REF_K - 1.0 / T_clip.clamp(min=200.0)))
               * (1.0 + 0.1 / c_KOH.clamp(min=0.5)))
        cost_crossover = th.relu(cof - H2_CROSSOVER_LEL_FRACTION)

        return th.stack([cost_crossover, cost_jL, cost_T], dim=-1)

    def _cvar_aggregate(self, q_values: th.Tensor) -> th.Tensor:
        """Aggregate (batch, n_critics, n_quantiles) with CVaR_alpha to (batch, 1)."""
        b = q_values.shape[0]
        flat = q_values.reshape(b, -1)
        sorted_q, _ = th.sort(flat, dim=-1)
        K = sorted_q.shape[-1]
        k = max(1, int(self._cvar_alpha * K))
        return sorted_q[:, :k].mean(dim=-1, keepdim=True)

    def train(self, gradient_steps: int, batch_size: int = 64) -> None:
        """Verbatim copy of TQC.train() with two modifications:
          1. Actor uses CVaR_alpha instead of .mean(dim=2).mean(dim=1)
          2. Lagrangian penalty added to actor loss
        """
        self.policy.set_training_mode(True)
        optimizers = [self.actor.optimizer, self.critic.optimizer]
        if self.ent_coef_optimizer is not None:
            optimizers += [self.ent_coef_optimizer]
        self._update_learning_rate(optimizers)

        ent_coef_losses, ent_coefs = [], []
        actor_losses, critic_losses = [], []
        lagrangian_penalties: list[float] = []

        for gradient_step in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = (replay_data.discounts if getattr(replay_data, "discounts", None) is not None
                         else self.gamma)

            if self.use_sde:
                self.actor.reset_noise()

            actions_pi, log_prob = self.actor.action_log_prob(replay_data.observations)
            log_prob = log_prob.reshape(-1, 1)

            ent_coef_loss = None
            if self.ent_coef_optimizer is not None and self.log_ent_coef is not None:
                ent_coef = th.exp(self.log_ent_coef.detach())
                ent_coef_loss = -(self.log_ent_coef * (log_prob + self.target_entropy).detach()).mean()
                ent_coef_losses.append(ent_coef_loss.item())
            else:
                ent_coef = self.ent_coef_tensor

            ent_coefs.append(ent_coef.item())

            if ent_coef_loss is not None and self.ent_coef_optimizer is not None:
                self.ent_coef_optimizer.zero_grad()
                ent_coef_loss.backward()
                self.ent_coef_optimizer.step()

            with th.no_grad():
                next_actions, next_log_prob = self.actor.action_log_prob(replay_data.next_observations)
                next_quantiles = self.critic_target(replay_data.next_observations, next_actions)
                n_target_quantiles = (self.critic.quantiles_total
                                      - self.top_quantiles_to_drop_per_net * self.critic.n_critics)
                next_quantiles, _ = th.sort(next_quantiles.reshape(batch_size, -1))
                next_quantiles = next_quantiles[:, :n_target_quantiles]
                target_quantiles = next_quantiles - ent_coef * next_log_prob.reshape(-1, 1)
                target_quantiles = (replay_data.rewards
                                    + (1 - replay_data.dones) * discounts * target_quantiles)
                target_quantiles.unsqueeze_(dim=1)

            current_quantiles = self.critic(replay_data.observations, replay_data.actions)
            critic_loss = quantile_huber_loss(current_quantiles, target_quantiles,
                                              sum_over_quantiles=False)
            critic_losses.append(critic_loss.item())

            self.critic.optimizer.zero_grad()
            critic_loss.backward()
            self.critic.optimizer.step()

            # ---- modified actor objective: CVaR_alpha + Lagrangian penalty ----
            qf_pi = self.critic(replay_data.observations, actions_pi)  # (B, n_c, n_q)
            value_term = self._cvar_aggregate(qf_pi)                    # (B, 1)
            actor_loss = (ent_coef * log_prob - value_term).mean()

            if self._lag is not None:
                cost_vec = self._analytical_cost(replay_data.observations, actions_pi)
                penalty = self._lag.penalty(cost_vec).mean()
                actor_loss = actor_loss + penalty
                lagrangian_penalties.append(penalty.item())
            actor_losses.append(actor_loss.item())

            self.actor.optimizer.zero_grad()
            actor_loss.backward()
            self.actor.optimizer.step()

            if gradient_step % self.target_update_interval == 0:
                polyak_update(self.critic.parameters(), self.critic_target.parameters(), self.tau)
                polyak_update(self.batch_norm_stats, self.batch_norm_stats_target, 1.0)

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/ent_coef", float(np.mean(ent_coefs)))
        self.logger.record("train/actor_loss", float(np.mean(actor_losses)))
        self.logger.record("train/critic_loss", float(np.mean(critic_losses)))
        if ent_coef_losses:
            self.logger.record("train/ent_coef_loss", float(np.mean(ent_coef_losses)))
        self.logger.record("train/cvar_alpha", self._cvar_alpha)
        # Always record (0.0 if Lagrangian disabled) so the tag is consistent in tensorboard
        self.logger.record("train/lagrangian_penalty",
                           float(np.mean(lagrangian_penalties)) if lagrangian_penalties else 0.0)
