"""Test if two forecasts have different losses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _validate_paired_losses(loss_a: pd.Series, loss_b: pd.Series, *, maxlags: int) -> None:
    if not isinstance(loss_a, pd.Series):
        raise TypeError("loss_a must be a pandas Series.")

    if not isinstance(loss_b, pd.Series):
        raise TypeError("loss_b must be a pandas Series.")

    if isinstance(maxlags, bool) or not isinstance(maxlags, int):
        raise TypeError("maxlags must be an integer.")

    if maxlags < 0:
        raise ValueError("maxlags cannot be negative.")

    if loss_a.empty:
        raise ValueError("loss_a must contain at least one observation.")

    if loss_b.empty:
        raise ValueError("loss_b must contain at least one observation.")

    if not loss_a.index.equals(loss_b.index):
        raise ValueError(
            "loss_a and loss_b must have exactly the same index and observation ordering."
        )

    try:
        loss_a_values = loss_a.to_numpy(dtype=float)
        loss_b_values = loss_b.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("Loss series must contain numeric values.") from exc

    if not np.isfinite(loss_a_values).all():
        raise ValueError("loss_a contains non-finite values.")

    if not np.isfinite(loss_b_values).all():
        raise ValueError("loss_b contains non-finite values.")

    n_observations = len(loss_a)

    if maxlags >= n_observations:
        raise ValueError("maxlags must be smaller than the number of paired observations.")


def compare_paired_losses_hac(
    loss_a: pd.Series, loss_b: pd.Series, *, maxlags: int
) -> dict[str, float | int]:
    """Test if the mean loss difference is zero with Newey-West errors.

    For overlapping h-step targets use maxlags = h - 1.
    """
    _validate_paired_losses(loss_a=loss_a, loss_b=loss_b, maxlags=maxlags)
    loss_difference = loss_a - loss_b
    loss_difference.name = "loss_difference"
    design_matrix = pd.DataFrame({"const": 1.0}, index=loss_difference.index)
    hac_result = sm.OLS(endog=loss_difference, exog=design_matrix).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}, use_t=False
    )

    mean_loss_difference = float(hac_result.params["const"])
    hac_standard_error = float(hac_result.bse["const"])
    t_statistic = float(hac_result.tvalues["const"])
    p_value = float(hac_result.pvalues["const"])
    model_a_lower_loss_rate = float((loss_a < loss_b).mean())

    return {
        "mean_loss_difference": mean_loss_difference,
        "hac_standard_error": hac_standard_error,
        "t_statistic": t_statistic,
        "p_value": p_value,
        "model_a_lower_loss_rate": model_a_lower_loss_rate,
        "n_observations": len(loss_difference),
    }
