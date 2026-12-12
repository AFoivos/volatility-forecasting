"""Rolling volatility."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class VolatilityCalculator:
    """Rolling standard deviation of returns."""

    def add_rolling_volatility(
        self,
        df: pd.DataFrame,
        *,
        return_column: str = "log_return",
        output_column: str = "rolling_volatility",
        window: int = 48,
    ) -> pd.DataFrame:
        """Return a copy with the rolling volatility column."""
        result = df.copy()
        self._validate_column_name(return_column, parameter_name="return_column")
        self._validate_column_name(output_column, parameter_name="output_column")
        validated_window = self._validate_window(window)

        if return_column not in result.columns:
            raise KeyError(f"Return column {return_column!r} does not exist in the DataFrame.")

        return_series = result[return_column]

        if not pd.api.types.is_numeric_dtype(return_series):
            raise TypeError(f"Return column {return_column!r} must contain numeric data.")

        valid_returns = return_series.dropna()
        rolling_volatility = valid_returns.rolling(
            window=validated_window, min_periods=validated_window
        ).std(ddof=1)

        aligned_volatility = rolling_volatility.reindex(result.index)
        result[output_column] = aligned_volatility

        return result

    @staticmethod
    def _validate_column_name(value: str, *, parameter_name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{parameter_name} must be a string.")

        if not value.strip():
            raise ValueError(f"{parameter_name} must not be empty.")

    @staticmethod
    def _validate_window(window: int) -> int:
        if not isinstance(window, int) or isinstance(window, bool):
            raise TypeError("window must be an integer.")

        if window <= 0:
            raise ValueError("window must be greater than zero.")

        return window


__all__ = ["VolatilityCalculator"]
