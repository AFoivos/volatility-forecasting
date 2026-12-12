"""Train-only numerical initialization policy for research GARCH models.

This is an optimizer recovery policy, not model/hyperparameter selection.
If arch's default initialization fails, three predetermined feasible seeds
are tried using only the training mean/variance. Only converged estimates
are eligible; selection uses training likelihood, never test losses.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from arch.univariate.base import ARCHModelResult

from src.models.garch import GARCHModel


def fit_research_garch(
    returns: pd.Series,
    *,
    cutoff: pd.Timestamp,
    return_scale: float,
    optimizer_maxiter: int,
    optimizer_ftol: float,
    p: int = 1,
    q: int = 1,
    mean: str = "constant",
    distribution: str = "t",
) -> tuple[GARCHModel, ARCHModelResult, dict]:
    """Fit with explicit cutoff, convergence gate and auditable recovery.

    Returns
    -------
    tuple
        Configured model, converged arch result, and optimizer audit.

    Raises
    ------
    ValueError
        If the training variance is zero or every initialization fails.
        Failed fits are never substituted for forecasts.
    """
    model = GARCHModel(p=p, q=q, mean=mean, distribution=distribution, return_scale=return_scale)
    training = returns.loc[returns.index < cutoff] * return_scale
    variance = training.var(ddof=1)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("GARCH requires positive finite training variance.")
    fit_kwargs = dict(last_obs=cutoff, optimizer_maxiter=optimizer_maxiter,
                      optimizer_ftol=optimizer_ftol)
    default = model.fit(returns, **fit_kwargs)
    attempts = 1
    eligible = []
    if default.convergence_flag == 0 and np.isfinite(default.loglikelihood):
        eligible.append(("arch_default", default))
    else:
        # These seeds remain fixed across datasets/folds and are not
        # chosen by looking at realized evaluation targets.
        for alpha, beta, nu in ((.05, .90, 8.), (.10, .85, 5.), (.15, .80, 10.)):
            seed = np.array([
                *([training.mean()] if mean == "constant" else []),
                variance * (1-alpha-beta),
                *([alpha / p] * p), *([beta / q] * q),
                *([nu] if distribution == "t" else []),
            ])
            fitted = model.fit(returns, starting_values=seed, **fit_kwargs)
            attempts += 1
            if fitted.convergence_flag == 0 and np.isfinite(fitted.loglikelihood):
                eligible.append((f"stationary_seed_{alpha}_{beta}_{nu}", fitted))
    if not eligible:
        raise ValueError(f"All {attempts} GARCH initializations failed at {cutoff}.")
    initialization, fitted = max(eligible, key=lambda item: item[1].loglikelihood)
    audit = {
        "garch_fit_attempts": attempts, "garch_initialization": initialization,
        "garch_convergence_flag": int(fitted.convergence_flag),
        "garch_loglikelihood": float(fitted.loglikelihood),
        "garch_iterations": int(fitted.optimization_result.nit),
    }
    return model, fitted, audit


__all__ = ["fit_research_garch"]
