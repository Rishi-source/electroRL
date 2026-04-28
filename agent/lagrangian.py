"""Lagrangian dual variables for hard safety constraints.

Maintains three independent dual variables (lambda_crossover, lambda_jL, lambda_T)
updated online from a sliding-window estimate of mean per-step constraint cost.
Use a PI controller on the cost-vs-threshold gap to suppress oscillation.

API:
    lag = Lagrangian(thresholds=(0.005, 0.005, 0.001))
    lag.observe(cost_vector)            # called per env step
    lag.update()                         # called per gradient step
    extra_loss = lag.augment(actor_loss, q_extra_for_costs)  # scalar
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class LagrangianConfig:
    """Hyperparameters for the PI-controlled Lagrangian dual update."""
    thresholds: tuple = (0.005, 0.005, 0.001)
    window_steps: int = 1000
    eta_lambda: float = 1e-3       # proportional gain
    eta_integral: float = 1e-5     # integral gain
    lambda_max: float = 100.0
    lambda_init: float = 1.0


class Lagrangian:
    """PI-controlled dual variables for the three safety constraints
    (cost_crossover, cost_jL, cost_T). Stooke et al. 2020 PID-Lagrangian style."""

    def __init__(self, cfg: LagrangianConfig | None = None):
        self.cfg = cfg or LagrangianConfig()
        self._cost_buf = [deque(maxlen=self.cfg.window_steps)
                          for _ in self.cfg.thresholds]
        self._integral = np.zeros(len(self.cfg.thresholds), dtype=np.float64)
        self.lambdas = np.full(len(self.cfg.thresholds),
                               self.cfg.lambda_init, dtype=np.float64)

    def observe(self, cost_vector: np.ndarray) -> None:
        """Push one per-step cost vector into the sliding window."""
        cv = np.asarray(cost_vector, dtype=np.float64).flatten()
        for k in range(len(self.cfg.thresholds)):
            self._cost_buf[k].append(float(cv[k]) if k < len(cv) else 0.0)

    def mean_costs(self) -> np.ndarray:
        """Mean cost per constraint over the current sliding window."""
        means = []
        for k in range(len(self.cfg.thresholds)):
            buf = self._cost_buf[k]
            means.append(float(np.mean(buf)) if len(buf) else 0.0)
        return np.array(means, dtype=np.float64)

    def update(self) -> dict:
        """One PI step on each dual variable. Returns a dict of telemetry scalars
        keyed by `lagr/{lambda,mean_cost}_{crossover,jL,T}` for tensorboard."""
        means = self.mean_costs()
        gaps = means - np.asarray(self.cfg.thresholds, dtype=np.float64)
        self._integral += gaps
        self._integral = np.clip(self._integral, -self.cfg.lambda_max,
                                 self.cfg.lambda_max)
        delta = self.cfg.eta_lambda * gaps + self.cfg.eta_integral * self._integral
        self.lambdas = np.clip(self.lambdas + delta, 0.0, self.cfg.lambda_max)
        return {
            "lagr/mean_cost_crossover": float(means[0]),
            "lagr/mean_cost_jL": float(means[1]),
            "lagr/mean_cost_T": float(means[2]),
            "lagr/lambda_crossover": float(self.lambdas[0]),
            "lagr/lambda_jL": float(self.lambdas[1]),
            "lagr/lambda_T": float(self.lambdas[2]),
        }

    def penalty(self, cost_t: torch.Tensor) -> torch.Tensor:
        """Return a scalar penalty `sum_k lambda_k * cost_k(s,a)` for a batch."""
        if cost_t.dim() == 1:
            cost_t = cost_t.unsqueeze(0)
        lam = torch.as_tensor(self.lambdas, dtype=cost_t.dtype, device=cost_t.device)
        return (lam * cost_t).sum(dim=-1)
