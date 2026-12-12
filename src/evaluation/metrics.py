"""Error metrics for volatility forecasts."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _validate_volatility_pair(
    realized_volatility: pd.Series, forecast_volatility: pd.Series
) -> None:
    if not isinstance(realized_volatility, pd.Series):
        raise TypeError("realized_volatility must be a pandas Series.")

    if not isinstance(forecast_volatility, pd.Series):
        raise TypeError("forecast_volatility must be a pandas Series.")

    if realized_volatility.empty:
        raise ValueError("realized_volatility must contain at least one observation.")

    if forecast_volatility.empty:
        raise ValueError("forecast_volatility must contain at least one observation.")

    if not realized_volatility.index.equals(forecast_volatility.index):
        raise ValueError(
            "realized_volatility and forecast_volatility must have "
            "exactly the same index and observation ordering."
        )

    try:
        realized_values = realized_volatility.to_numpy(dtype=float)
        forecast_values = forecast_volatility.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("Volatility series must contain numeric values.") from exc

    if not np.isfinite(realized_values).all():
        raise ValueError("realized_volatility contains non-finite values.")

    if not np.isfinite(forecast_values).all():
        raise ValueError("forecast_volatility contains non-finite values.")

    if (realized_values < 0.0).any():
        raise ValueError("realized_volatility cannot contain negative values.")

    if (forecast_values <= 0.0).any():
        raise ValueError("forecast_volatility must contain strictly positive values.")


def qlike_loss(realized_volatility: pd.Series, forecast_volatility: pd.Series) -> pd.Series:
    """QLIKE = log(forecast variance) + realized variance / forecast variance.

    It punishes forecasts that are too low more than forecasts that are too high.
    """
    _validate_volatility_pair(
        realized_volatility=realized_volatility, forecast_volatility=forecast_volatility
    )

    realized_variance = realized_volatility.pow(2)
    forecast_variance = forecast_volatility.pow(2)
    # QLIKE works on variances, not on standard deviations
    loss = np.log(forecast_variance) + (realized_variance / forecast_variance)
    loss.name = "qlike_loss"

    return loss


def evaluate_volatility_forecast(realized: pd.Series, forecast: pd.Series) -> dict[str, float]:
    """Return MAE, RMSE, correlations and mean QLIKE."""
    _validate_volatility_pair(realized_volatility=realized, forecast_volatility=forecast)
    forecast_error = forecast - realized
    mae = float(forecast_error.abs().mean())
    rmse = float(np.sqrt(forecast_error.pow(2).mean()))
    pearson = float(realized.corr(forecast, method="pearson"))
    spearman = float(realized.corr(forecast, method="spearman"))
    mean_qlike = float(
        qlike_loss(realized_volatility=realized, forecast_volatility=forecast).mean()
    )

    return {"MAE": mae, "RMSE": rmse, "Pearson": pearson, "Spearman": spearman, "QLIKE": mean_qlike}
