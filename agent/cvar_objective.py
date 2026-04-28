"""CVaR_alpha schedule helper.

The CVaR_alpha aggregator itself lives in agent/tqc_redq.py (CVaRTQC._cvar_aggregate)
because it operates on the critic's full quantile tensor. This module only owns the
training-progress alpha schedule that anneals alpha from 1.0 (mean-optimization) down
to alpha_final.
"""


def cvar_anneal(progress: float, alpha_final: float = 0.1,
                alpha_initial: float = 1.0, transition: float = 0.2) -> float:
    """Anneal alpha from `alpha_initial` (=1.0 = mean) to `alpha_final` over the
    first `transition` fraction of training. Linear interpolation."""
    if progress >= transition:
        return alpha_final
    frac = progress / max(transition, 1e-9)
    return alpha_initial * (1.0 - frac) + alpha_final * frac
