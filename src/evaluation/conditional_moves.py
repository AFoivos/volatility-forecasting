"""Future price moves and the state of the forecast."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd


def _validate_horizons(horizons: Sequence[int]) -> tuple[int, ...]:
    if isinstance(horizons, (str, bytes)):
        raise TypeError("horizons must be a sequence of positive integers.")

    normalized_horizons = tuple(horizons)

    if not normalized_horizons:
        raise ValueError("At least one future-return horizon is required.")

    for horizon in normalized_horizons:
        if isinstance(horizon, bool) or not isinstance(horizon, int):
            raise TypeError("Every future-return horizon must be an integer.")

        if horizon <= 0:
            raise ValueError("Every future-return horizon must be positive.")

    if len(set(normalized_horizons)) != len(normalized_horizons):
        raise ValueError("Future-return horizons must be unique.")

    return tuple(sorted(normalized_horizons))


def build_price_move_targets(
    frame: pd.DataFrame,
    *,
    horizons: Sequence[int] = (1, 4),
    timestamp_column: str = "timestamp",
    return_column: str = "log_return",
) -> pd.DataFrame:
    """Build future return targets. They start at the bar after the origin."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")

    if frame.empty:
        raise ValueError("frame must not be empty.")

    for column_name, parameter_name in (
        (timestamp_column, "timestamp_column"),
        (return_column, "return_column"),
    ):
        if not isinstance(column_name, str):
            raise TypeError(f"{parameter_name}  must be a string.")

        if not column_name.strip():
            raise ValueError(f"{parameter_name}  must not be empty.")

    validated_horizons = _validate_horizons(horizons)
    required_columns = {timestamp_column, return_column}
    missing_columns = required_columns - set(frame.columns)

    if missing_columns:
        raise ValueError(f"Missing columns for price-move targets: {sorted(missing_columns)}")

    timestamp_series = frame[timestamp_column]

    if not isinstance(timestamp_series.dtype, pd.DatetimeTZDtype):
        raise TypeError(
            f"Column {timestamp_column!r}  must have a timezone-aware pandas datetime dtype."
        )

    if timestamp_series.isna().any():
        raise ValueError(f"Column {timestamp_column!r}  must not contain NaT.")

    if not timestamp_series.is_unique:
        raise ValueError(f"Column {timestamp_column!r}  must be unique.")

    if not timestamp_series.is_monotonic_increasing:
        raise ValueError(f"Column {timestamp_column!r}  must be in time order.")

    return_series = frame[return_column]

    if not pd.api.types.is_numeric_dtype(return_series):
        raise TypeError(f"Column {return_column!r}  must be numeric.")

    valid_return_values = return_series.dropna().to_numpy(dtype=float, copy=False)

    if not np.isfinite(valid_return_values).all():
        raise ValueError(f"Column {return_column!r}  contains non-finite values.")

    valid_frame = (
        frame.loc[return_series.notna(), [timestamp_column, return_column]]
        .copy()
        .reset_index(drop=True)
    )

    if len(valid_frame) <= max(validated_horizons):
        raise ValueError(
            f"Not enough valid observations for the largest horizon {max(validated_horizons)}."
        )

    result = valid_frame[[timestamp_column]].copy()
    valid_returns = valid_frame[return_column]
    valid_timestamps = valid_frame[timestamp_column]

    for horizon in validated_horizons:
        result[f"past_return_{horizon}"] = valid_returns.rolling(
            window=horizon, min_periods=horizon
        ).sum()

        future_return_path = pd.concat(
            [valid_returns.shift(-step) for step in range(1, horizon + 1)], axis=1
        )

        complete_future_mask = future_return_path.notna().all(axis=1)
        cumulative_future_path = future_return_path.cumsum(axis=1)
        future_return = future_return_path.sum(axis=1, min_count=horizon)
        future_max_up = (
            cumulative_future_path.max(axis=1).clip(lower=0.0).where(complete_future_mask)
        )

        future_max_down = (-cumulative_future_path.min(axis=1).clip(upper=0.0)).where(
            complete_future_mask
        )

        result[f"future_return_{horizon}"] = future_return
        result[f"future_absolute_return_{horizon}"] = future_return.abs()
        result[f"future_max_up_move_{horizon}"] = future_max_up
        result[f"future_max_down_move_{horizon}"] = future_max_down
        result[f"future_direction_{horizon}"] = np.sign(future_return).where(complete_future_mask)
        result[f"future_end_timestamp_{horizon}"] = valid_timestamps.shift(-horizon)

    return result


def classify_expanding_forecast_state(
    forecast: pd.Series,
    *,
    lower_quantile: float = 0.20,
    upper_quantile: float = 0.80,
    min_history: int = 240,
) -> pd.DataFrame:
    """Label forecasts low, normal or high using only earlier forecasts."""
    if not isinstance(forecast, pd.Series):
        raise TypeError("forecast must be a pandas Series.")

    if forecast.empty:
        raise ValueError("forecast must not be empty.")

    if not isinstance(forecast.index, pd.DatetimeIndex):
        raise TypeError("forecast must have a pandas DatetimeIndex.")

    if forecast.index.tz is None:
        raise ValueError("The forecast index must be timezone-aware.")

    if not forecast.index.is_unique:
        raise ValueError("The forecast index must be unique.")

    if not forecast.index.is_monotonic_increasing:
        raise ValueError("The forecast index must be in time order.")

    if not pd.api.types.is_numeric_dtype(forecast):
        raise TypeError("forecast must contain numeric values.")

    forecast_values = forecast.to_numpy(dtype=float, copy=False)

    if not np.isfinite(forecast_values).all():
        raise ValueError("forecast must contain only finite values.")

    if (forecast_values <= 0.0).any():
        raise ValueError("All volatility forecasts must be positive.")

    for value, parameter_name in (
        (lower_quantile, "lower_quantile"),
        (upper_quantile, "upper_quantile"),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{parameter_name}  must be a number.")

        if not np.isfinite(float(value)):
            raise ValueError(f"{parameter_name}  must be finite.")

    if not 0.0 < float(lower_quantile) < float(upper_quantile) < 1.0:
        raise ValueError("The quantiles must satisfy 0 < lower_quantile < upper_quantile < 1.")

    if isinstance(min_history, bool) or not isinstance(min_history, int):
        raise TypeError("min_history must be an integer.")

    if min_history < 2:
        raise ValueError("min_history must be at least 2.")

    historical_forecast = forecast.shift(1)
    # thresholds use earlier forecasts only
    lower_threshold = historical_forecast.expanding(min_periods=min_history).quantile(
        float(lower_quantile)
    )

    upper_threshold = historical_forecast.expanding(min_periods=min_history).quantile(
        float(upper_quantile)
    )

    state = pd.Series(pd.NA, index=forecast.index, dtype="string", name="state")
    thresholds_available = lower_threshold.notna() & upper_threshold.notna()
    state.loc[thresholds_available & (forecast <= lower_threshold)] = "low"
    state.loc[thresholds_available & (forecast >= upper_threshold)] = "high"
    state.loc[thresholds_available & state.isna()] = "normal"

    return pd.DataFrame(
        {
            "forecast": forecast.copy(),
            "lower_threshold": lower_threshold,
            "upper_threshold": upper_threshold,
            "state": state,
        },
        index=forecast.index,
    )


def classify_expanding_direction_target(
    frame: pd.DataFrame,
    *,
    timestamp_column: str,
    future_return_column: str,
    future_end_timestamp_column: str,
    magnitude_quantile: float = 0.70,
    min_history: int = 240,
) -> pd.DataFrame:
    """Label future returns buy, sell or hold using only completed targets."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")

    if frame.empty:
        raise ValueError("frame must not be empty.")

    configured_columns = (timestamp_column, future_return_column, future_end_timestamp_column)

    for column_name in configured_columns:
        if not isinstance(column_name, str):
            raise TypeError("Column names must be strings.")

        if not column_name.strip():
            raise ValueError("Column names must not be empty.")

    missing_columns = set(configured_columns) - set(frame.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns for the expanding direction target: {sorted(missing_columns)}."
        )

    timestamp = frame[timestamp_column]
    future_end = frame[future_end_timestamp_column]
    future_return = frame[future_return_column]

    if not isinstance(timestamp.dtype, pd.DatetimeTZDtype):
        raise TypeError(f"Column {timestamp_column!r}  must be timezone-aware.")

    if not isinstance(future_end.dtype, pd.DatetimeTZDtype):
        raise TypeError(f"Column {future_end_timestamp_column!r}  must be timezone-aware.")

    if timestamp.isna().any():
        raise ValueError("The forecast-origin timestamp must not contain NaT.")

    if not timestamp.is_unique or not timestamp.is_monotonic_increasing:
        raise ValueError("The forecast-origin timestamp must be unique and in time order.")

    if not pd.api.types.is_numeric_dtype(future_return):
        raise TypeError("The future return column must be numeric.")

    valid_future_values = future_return.dropna().to_numpy(dtype=float, copy=False)

    if not np.isfinite(valid_future_values).all():
        raise ValueError("The future return column contains non-finite values.")

    complete_target_mask = future_return.notna() & future_end.notna()

    if not complete_target_mask.any():
        raise ValueError("There is no completed future target.")

    if (future_end.loc[complete_target_mask] <= timestamp.loc[complete_target_mask]).any():
        raise ValueError(
            "Every complete future target must end strictly after its forecast origin."
        )

    if isinstance(magnitude_quantile, bool) or not isinstance(magnitude_quantile, (int, float)):
        raise TypeError("magnitude_quantile must be a number.")

    if not np.isfinite(float(magnitude_quantile)):
        raise ValueError("magnitude_quantile must be finite.")

    if not 0.0 < float(magnitude_quantile) < 1.0:
        raise ValueError("magnitude_quantile must be in (0, 1).")

    if isinstance(min_history, bool) or not isinstance(min_history, int):
        raise TypeError("min_history must be an integer.")

    if min_history < 2:
        raise ValueError("min_history must be at least 2.")

    completed_targets = (
        frame.loc[complete_target_mask, [future_end_timestamp_column, future_return_column]]
        .sort_values(future_end_timestamp_column, kind="mergesort")
        .reset_index(drop=True)
    )

    completed_absolute_return = completed_targets[future_return_column].abs()
    expanding_threshold = (
        completed_absolute_return.expanding(min_periods=min_history)
        .quantile(float(magnitude_quantile))
        .to_numpy(dtype=float)
    )

    completed_end_nanoseconds = (
        completed_targets[future_end_timestamp_column].astype("int64").to_numpy()
    )
    origin_nanoseconds = timestamp.astype("int64").to_numpy()
    completed_counts = np.searchsorted(completed_end_nanoseconds, origin_nanoseconds, side="right")
    threshold_values = np.full(len(frame), np.nan, dtype=float)
    available_threshold_mask = completed_counts >= min_history
    threshold_positions = completed_counts[available_threshold_mask] - 1
    threshold_values[available_threshold_mask] = expanding_threshold[threshold_positions]
    magnitude_threshold = pd.Series(threshold_values, index=frame.index, name="magnitude_threshold")
    direction_label = pd.Series(pd.NA, index=frame.index, dtype="string", name="direction_label")
    label_available = future_return.notna() & magnitude_threshold.notna()
    direction_label.loc[label_available & (future_return > magnitude_threshold)] = "buy"
    direction_label.loc[label_available & (future_return < -magnitude_threshold)] = "sell"
    direction_label.loc[label_available & direction_label.isna()] = "hold"

    return pd.DataFrame(
        {
            "future_return": future_return.copy(),
            "magnitude_threshold": magnitude_threshold,
            "direction_label": direction_label,
        },
        index=frame.index,
    )


__all__ = [
    "build_price_move_targets",
    "classify_expanding_direction_target",
    "classify_expanding_forecast_state",
]
