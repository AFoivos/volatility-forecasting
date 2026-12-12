"""Trend, pullback and range compression features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from src.features.returns import ReturnType, get_canonical_return_column
from src.features.signed_efficiency_ratio import SignedEfficiencyRatioCalculator


SUPPORTED_PRICE_STRUCTURE_KINDS = (
    "trend_return",
    "trend_efficiency",
    "pullback_depth",
    "range_compression",
)


@dataclass(frozen=True)
class PriceStructureCalculator:
    """Compare two consecutive windows that do not overlap."""

    def add_price_structure(
        self,
        df: pd.DataFrame,
        *,
        return_type: ReturnType,
        outputs: Sequence[dict[str, object]],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Return a copy with the structure columns."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")
        if df.empty:
            raise ValueError("df must not be empty.")

        return_column = get_canonical_return_column(return_type)
        required = ("high", "low", "close", return_column)
        missing = set(required) - set(df.columns)
        if missing:
            raise KeyError(f"Missing required columns: {sorted(missing)}.")

        for column in required:
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise TypeError(f"Column {column!r}  must be numeric.")

        prices = df[["high", "low", "close"]].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("high, low and close must be positive and finite.")
        if ((df["low"] > df["close"]) | (df["close"] > df["high"])).any():
            raise ValueError("low <= close <= high is required.")

        returns = df[return_column].astype(float)
        if not np.isfinite(returns.dropna().to_numpy()).all():
            raise ValueError("Returns must be finite or missing.")
        if return_type == "simple" and returns.le(-1.0).any():
            raise ValueError("Simple returns must be greater than -1.")

        if valid_transition_mask is not None:
            if not isinstance(valid_transition_mask, pd.Series):
                raise TypeError("The transition mask must be a pandas Series.")
            if not valid_transition_mask.index.equals(df.index):
                raise ValueError("The mask index does not match df.")
            if (
                not pd.api.types.is_bool_dtype(valid_transition_mask)
                or valid_transition_mask.isna().any()
            ):
                raise ValueError("The mask must be boolean without NaN.")
            returns = returns.where(valid_transition_mask)

        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("outputs must be a sequence of dictionaries.")
        if not outputs:
            raise ValueError("At least one output is required.")

        result = df.copy()
        seen_columns: set[str] = set()
        relative_range = (df["high"] - df["low"]) / df["close"]
        ser_calculator = SignedEfficiencyRatioCalculator()

        for output in outputs:
            kind, column, n, m, minimum_efficiency = self._validate_output(output)
            if column in seen_columns or column in {*required, "timestamp", "open"}:
                raise ValueError(f"Invalid or duplicate output column {column!r}.")
            seen_columns.add(column)
            complete = returns.notna().rolling(n + m, min_periods=n + m).sum().eq(n + m)

            if kind == "trend_return":
                if return_type == "log":
                    value = returns.rolling(n, min_periods=n).sum().shift(m)
                else:
                    value = (1.0 + returns).rolling(n, min_periods=n).apply(
                        np.prod, raw=True
                    ).shift(m) - 1.0
            elif kind == "range_compression":
                recent_range = relative_range.rolling(m, min_periods=m).mean()
                older_range = relative_range.shift(m).rolling(n, min_periods=n).mean()
                value = recent_range.div(older_range.where(older_range.gt(0.0)))
            else:
                strength_frame = ser_calculator.add_signed_efficiency_ratio(
                    pd.DataFrame({return_column: returns}),
                    return_type=return_type,
                    outputs=[{"period": n, "col": "_structure_ser"}],
                )
                strength = strength_frame["_structure_ser"].abs().shift(m)

                if kind == "trend_efficiency":
                    value = strength
                else:
                    older_move = df["close"].shift(m) - df["close"].shift(n + m)
                    recent_move = df["close"] - df["close"].shift(m)
                    value = -recent_move.div(older_move.where(older_move.ne(0.0)))
                    value = value.where(strength.ge(minimum_efficiency))

            value = value.where(complete)
            if not np.isfinite(value.dropna().to_numpy(dtype=float)).all():
                raise ValueError(f"Calculating {column!r}  produced a non-finite value.")
            result[column] = value

        return result

    @staticmethod
    def _validate_output(output: object) -> tuple[str, str, int, int, float]:
        if not isinstance(output, dict):
            raise TypeError("Every output must be a dictionary.")

        kind = output.get("kind")
        if not isinstance(kind, str) or kind not in SUPPORTED_PRICE_STRUCTURE_KINDS:
            raise ValueError(f"Unsupported price-structure kind {kind!r}.")

        required = {"kind", "col", "trend_period", "recent_period"}
        if kind == "pullback_depth":
            required.add("min_efficiency")
        if set(output) != required:
            raise ValueError(f"{kind!r}  requires exactly the keys {sorted(required)}.")

        column = output["col"]
        if not isinstance(column, str) or not column.strip():
            raise ValueError("col must be a non-empty string.")

        periods = []
        for name in ("trend_period", "recent_period"):
            period = output[name]
            if isinstance(period, bool) or not isinstance(period, int):
                raise TypeError(f"{name}  must be an integer.")
            if period <= 0:
                raise ValueError(f"{name}  must be positive.")
            periods.append(period)

        minimum_efficiency = output.get("min_efficiency", 0.0)
        if kind == "pullback_depth":
            if isinstance(minimum_efficiency, bool) or not isinstance(minimum_efficiency, Real):
                raise TypeError("min_efficiency must be a real number.")
            if not np.isfinite(minimum_efficiency) or not 0.0 < minimum_efficiency <= 1.0:
                raise ValueError("min_efficiency must be in (0, 1].")

        return kind, column, periods[0], periods[1], float(minimum_efficiency)


__all__ = ["PriceStructureCalculator", "SUPPORTED_PRICE_STRUCTURE_KINDS"]
