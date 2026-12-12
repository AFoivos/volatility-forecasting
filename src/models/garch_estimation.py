"""Fit GARCH and retry if it does not converge."""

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
    """Fit on data before the cutoff.

    If the default start fails, try three fixed starting points and keep the best likelihood.
    """
    model = GARCHModel(p=p, q=q, mean=mean, distribution=distribution, return_scale=return_scale)
    training = returns.loc[returns.index < cutoff] * return_scale
    variance = training.var(ddof=1)
    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("GARCH requires positive finite training variance.")
    fit_kwargs = dict(
        last_obs=cutoff, optimizer_maxiter=optimizer_maxiter, optimizer_ftol=optimizer_ftol
    )
    default = model.fit(returns, **fit_kwargs)
    attempts = 1
    eligible = []
    # use the default start if it worked, otherwise try other starts
    if default.convergence_flag == 0 and np.isfinite(default.loglikelihood):
        eligible.append(("arch_default", default))
    else:
        for alpha, beta, nu in ((0.05, 0.90, 8.0), (0.10, 0.85, 5.0), (0.15, 0.80, 10.0)):
            seed = np.array(
                [
                    *([training.mean()] if mean == "constant" else []),
                    variance * (1 - alpha - beta),
                    *([alpha / p] * p),
                    *([beta / q] * q),
                    *([nu] if distribution == "t" else []),
                ]
            )
            fitted = model.fit(returns, starting_values=seed, **fit_kwargs)
            attempts += 1
            if fitted.convergence_flag == 0 and np.isfinite(fitted.loglikelihood):
                eligible.append((f"stationary_seed_{alpha}_{beta}_{nu}", fitted))
    if not eligible:
        raise ValueError(f"All {attempts} GARCH initializations failed at {cutoff}.")
    initialization, fitted = max(eligible, key=lambda item: item[1].loglikelihood)
    audit = {
        "garch_fit_attempts": attempts,
        "garch_initialization": initialization,
        "garch_convergence_flag": int(fitted.convergence_flag),
        "garch_loglikelihood": float(fitted.loglikelihood),
        "garch_iterations": int(fitted.optimization_result.nit),
    }
    return model, fitted, audit


__all__ = ["fit_research_garch"]
