"""Signed efficiency ratio."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.returns import ReturnType, get_canonical_return_column


@dataclass(frozen=True)
class SignedEfficiencyRatioCalculator:
    """Net move divided by the total path, with its sign."""

    def add_signed_efficiency_ratio(
        self, df: pd.DataFrame, *, return_type: ReturnType, outputs: Sequence[dict[str, object]]
    ) -> pd.DataFrame:
        """Return a copy with the ratio columns."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("df must not be empty.")

        return_column = get_canonical_return_column(return_type)

        if return_column not in df.columns:
            raise KeyError(
                f"Missing the canonical return column {return_column!r}  for return_type={return_type!r}. FeaturePipeline computes it when the 'close' price column exists."
            )

        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("outputs must be a sequence of dictionaries.")

        normalized_outputs = tuple(outputs)

        if not normalized_outputs:
            raise ValueError("At least one signed-efficiency-ratio output is required.")

        result = df.copy()

        if not pd.api.types.is_numeric_dtype(result[return_column]):
            raise TypeError(f"Column {return_column!r}  must be numeric.")

        valid_return_values = result[return_column].dropna().to_numpy(dtype=float, copy=False)

        if not np.isfinite(valid_return_values).all():
            raise ValueError("The return column contains non-finite values.")

        input_returns = result[return_column].astype(float)
        output_columns: set[str] = set()

        for output_index, output in enumerate(normalized_outputs, start=1):
            if not isinstance(output, dict):
                raise TypeError(f"Output {output_index}  must be a dictionary.")

            period = self._validate_period(output.get("period"), output_index=output_index)
            output_column = output.get("col")
            self._validate_column_name(
                output_column, parameter_name=f"outputs[{output_index}]['col']"
            )

            if output_column in output_columns:
                raise ValueError(
                    f"Output column {output_column!r}  is declared more than once in the same instance."
                )

            output_columns.add(output_column)
            rolling_signed_move = input_returns.rolling(window=period, min_periods=period).sum()
            rolling_absolute_path = (
                input_returns.abs().rolling(window=period, min_periods=period).sum()
            )

            efficiency_ratio = rolling_signed_move.div(
                rolling_absolute_path.where(rolling_absolute_path.ne(0.0))
            )

            complete_zero_window = rolling_absolute_path.eq(0.0) & rolling_signed_move.notna()
            efficiency_ratio = efficiency_ratio.mask(complete_zero_window, 0.0)
            result[output_column] = efficiency_ratio.clip(lower=-1.0, upper=1.0)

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
            raise TypeError(f"Output {output_index}  requires an integer 'period'.")

        if value <= 0:
            raise ValueError(f"The period of output {output_index}  must be positive.")

        return value


__all__ = ["SignedEfficiencyRatioCalculator"]
