"""Simple price direction features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


SUPPORTED_DIRECTIONAL_CONTEXT_KINDS: tuple[str, ...] = (
    "rolling_return",
    "candle_body_fraction",
    "close_location_value",
    "prior_range_position",
)


@dataclass(frozen=True)
class DirectionalContextCalculator:
    """Past returns, candle body, close location and position in the recent range."""

    def add_directional_context(
        self,
        df: pd.DataFrame,
        *,
        return_column: str,
        open_column: str,
        high_column: str,
        low_column: str,
        close_column: str,
        outputs: Sequence[dict[str, object]],
    ) -> pd.DataFrame:
        """Return a copy with the requested feature columns."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("df must not be empty.")

        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("outputs must be a sequence of dictionaries.")

        normalized_outputs = tuple(outputs)

        if not normalized_outputs:
            raise ValueError("At least one directional output is required.")

        column_parameters = {
            "return_column": return_column,
            "open_column": open_column,
            "high_column": high_column,
            "low_column": low_column,
            "close_column": close_column,
        }

        for parameter_name, column_name in column_parameters.items():
            self._validate_column_name(column_name, parameter_name=parameter_name)

        missing_columns = set(column_parameters.values()) - set(df.columns)

        if missing_columns:
            raise KeyError(f"Missing directional-context input columns: {sorted(missing_columns)}.")

        result = df.copy()

        for column_name in column_parameters.values():
            if not pd.api.types.is_numeric_dtype(result[column_name]):
                raise TypeError(f"Column {column_name!r}  must be numeric.")

        ohlc_columns = [open_column, high_column, low_column, close_column]
        ohlc_values = result[ohlc_columns].to_numpy(dtype=float)

        if not np.isfinite(ohlc_values).all():
            raise ValueError("OHLC columns must contain only finite values.")

        if (result[open_column].to_numpy(dtype=float) <= 0.0).any():
            raise ValueError("The open column must be strictly positive.")

        valid_return_values = result[return_column].dropna().to_numpy(dtype=float, copy=False)

        if not np.isfinite(valid_return_values).all():
            raise ValueError("The return column contains non-finite values.")

        output_columns: set[str] = set()

        for output_index, output in enumerate(normalized_outputs, start=1):
            if not isinstance(output, dict):
                raise TypeError(f"Directional output {output_index}  must be a dictionary.")

            kind = output.get("kind")
            output_column = output.get("col")

            if not isinstance(kind, str):
                raise TypeError(f"Directional output {output_index}  requires a string 'kind'.")

            if kind not in SUPPORTED_DIRECTIONAL_CONTEXT_KINDS:
                raise ValueError(
                    f"Unsupported directional kind {kind!r}. Available kinds: {SUPPORTED_DIRECTIONAL_CONTEXT_KINDS}."
                )

            self._validate_column_name(
                output_column, parameter_name=f"outputs[{output_index}]['col']"
            )

            if output_column in output_columns:
                raise ValueError(
                    f"Output column {output_column!r}  is declared more than once in the same directional instance."
                )

            output_columns.add(output_column)

            if kind == "rolling_return":
                period = self._validate_period(output.get("period"), output_index=output_index)
                valid_returns = result[return_column].dropna()
                rolling_return = valid_returns.rolling(window=period, min_periods=period).sum()
                result[output_column] = rolling_return.reindex(result.index)
            elif kind == "candle_body_fraction":
                result[output_column] = (result[close_column] - result[open_column]) / result[
                    open_column
                ]
            elif kind == "close_location_value":
                candle_range = result[high_column] - result[low_column]
                numerator = 2.0 * result[close_column] - result[high_column] - result[low_column]
                result[output_column] = numerator.div(
                    candle_range.where(candle_range != 0.0)
                ).fillna(0.0)
            elif kind == "prior_range_position":
                period = self._validate_period(output.get("period"), output_index=output_index)
                prior_high = (
                    result[high_column].shift(1).rolling(window=period, min_periods=period).max()
                )
                prior_low = (
                    result[low_column].shift(1).rolling(window=period, min_periods=period).min()
                )
                prior_range = prior_high - prior_low
                centered_position = (
                    2.0 * (result[close_column] - prior_low) / prior_range.where(prior_range != 0.0)
                    - 1.0
                )
                result[output_column] = centered_position.where(prior_range.notna())
                result.loc[prior_range.eq(0.0), output_column] = 0.0

        return result

    @staticmethod
    def _validate_column_name(value: object, *, parameter_name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{parameter_name}  must be a string.")

        if not value.strip():
            raise ValueError(f"{parameter_name}  must not be empty.")

    @staticmethod
    def _validate_period(value: object, *, output_index: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"Directional output {output_index}  requires an integer 'period'.")

        if value <= 0:
            raise ValueError(f"The period of directional output {output_index}  must be positive.")

        return value


__all__ = ["SUPPORTED_DIRECTIONAL_CONTEXT_KINDS", "DirectionalContextCalculator"]
