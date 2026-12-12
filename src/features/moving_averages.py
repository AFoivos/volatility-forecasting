"""Moving averages."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd


SUPPORTED_MOVING_AVERAGE_KINDS: tuple[str, ...] = (
    "sma",
    "ema",
    "wma",
    "rma",
    "dema",
    "tema",
    "trima",
    "hma",
    "zlema",
    "kama",
    "alma",
)


@dataclass(frozen=True)
class MovingAverageCalculator:
    """SMA, EMA, WMA and other moving averages."""

    def add_moving_average(
        self,
        df: pd.DataFrame,
        *,
        input_column: str,
        output_column: str,
        kind: str,
        period: int,
        **parameters: Any,
    ) -> pd.DataFrame:
        """Return a copy with the moving average column."""
        result = df.copy()
        self._validate_column_name(input_column, parameter_name="input_column")
        self._validate_column_name(output_column, parameter_name="output_column")

        if input_column not in result.columns:
            raise KeyError(f"Input column {input_column!r} does not exist in the DataFrame.")

        input_series = result[input_column]

        if not pd.api.types.is_numeric_dtype(input_series):
            raise TypeError(f"Input column {input_column!r} must contain numeric data.")

        normalized_kind = self._normalize_kind(kind)
        validated_period = self._validate_period(period)
        resolved_parameters = self._resolve_kind_parameters(
            kind=normalized_kind, parameters=parameters
        )

        series = input_series.astype(float)
        calculated = self._calculate_moving_average(
            series=series,
            kind=normalized_kind,
            period=validated_period,
            parameters=resolved_parameters,
        )

        result[output_column] = calculated

        return result

    @staticmethod
    def _validate_column_name(value: str, *, parameter_name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{parameter_name} must be a string.")

        if not value.strip():
            raise ValueError(f"{parameter_name} must not be empty.")

    @staticmethod
    def _normalize_kind(kind: str) -> str:
        if not isinstance(kind, str):
            raise TypeError("kind must be a string.")

        normalized_kind = kind.strip().lower()

        if not normalized_kind:
            raise ValueError("kind must not be empty.")

        if normalized_kind not in SUPPORTED_MOVING_AVERAGE_KINDS:
            raise ValueError(
                f"Unsupported moving-average kind "
                f"{normalized_kind!r}. "
                "Available kinds: "
                f"{list(SUPPORTED_MOVING_AVERAGE_KINDS)}"
            )

        return normalized_kind

    @staticmethod
    def _validate_period(period: int) -> int:
        if not isinstance(period, int) or isinstance(period, bool):
            raise TypeError("period must be an integer.")

        if period <= 0:
            raise ValueError("period must be greater than zero.")

        return period

    def _resolve_kind_parameters(self, *, kind: str, parameters: dict[str, Any]) -> dict[str, Any]:
        allowed_parameters_by_kind: dict[str, set[str]] = {
            "kama": {"fast_period", "slow_period"},
            "alma": {"offset", "sigma"},
        }

        allowed_parameters = allowed_parameters_by_kind.get(kind, set())
        unexpected_parameters = set(parameters) - allowed_parameters

        if unexpected_parameters:
            raise ValueError(
                f"Moving-average kind {kind!r} does not support "
                "the following parameters: "
                f"{sorted(unexpected_parameters)}."
            )

        if kind == "kama":
            fast_period = parameters.get("fast_period", 2)
            slow_period = parameters.get("slow_period", 30)
            fast_period = self._validate_positive_integer_parameter(
                fast_period, parameter_name="fast_period"
            )

            slow_period = self._validate_positive_integer_parameter(
                slow_period, parameter_name="slow_period"
            )

            if fast_period >= slow_period:
                raise ValueError("KAMA requires fast_period < slow_period.")

            return {"fast_period": fast_period, "slow_period": slow_period}

        if kind == "alma":
            offset = parameters.get("offset", 0.85)
            sigma = parameters.get("sigma", 6.0)
            offset = self._validate_real_parameter(offset, parameter_name="offset")
            sigma = self._validate_real_parameter(sigma, parameter_name="sigma")

            if not 0.0 <= offset <= 1.0:
                raise ValueError("ALMA offset must be between 0 and 1.")

            if sigma <= 0.0:
                raise ValueError("ALMA sigma must be greater than zero.")

            return {"offset": offset, "sigma": sigma}

        return {}

    @staticmethod
    def _validate_positive_integer_parameter(value: Any, *, parameter_name: str) -> int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{parameter_name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{parameter_name} must be greater than zero.")

        return value

    @staticmethod
    def _validate_real_parameter(value: Any, *, parameter_name: str) -> float:
        if not isinstance(value, Real) or isinstance(value, bool):
            raise TypeError(f"{parameter_name} must be a real number.")

        return float(value)

    def _calculate_moving_average(
        self, *, series: pd.Series, kind: str, period: int, parameters: dict[str, Any]
    ) -> pd.Series:
        if kind == "kama":
            return self._calculate_kama(
                series,
                period,
                fast_period=parameters["fast_period"],
                slow_period=parameters["slow_period"],
            )

        if kind == "alma":
            return self._calculate_alma(
                series, period, offset=parameters["offset"], sigma=parameters["sigma"]
            )

        calculators = {
            "sma": self._calculate_sma,
            "ema": self._calculate_ema,
            "wma": self._calculate_wma,
            "rma": self._calculate_rma,
            "dema": self._calculate_dema,
            "tema": self._calculate_tema,
            "trima": self._calculate_trima,
            "hma": self._calculate_hma,
            "zlema": self._calculate_zlema,
        }

        calculator = calculators[kind]

        return calculator(series, period)

    @staticmethod
    def _calculate_sma(series: pd.Series, period: int) -> pd.Series:
        return series.rolling(window=period, min_periods=period).mean()

    @staticmethod
    def _calculate_ema(series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False, min_periods=period).mean()

    @staticmethod
    def _calculate_wma(series: pd.Series, period: int) -> pd.Series:
        weights = np.arange(1, period + 1, dtype=float)
        weight_sum = weights.sum()

        return series.rolling(window=period, min_periods=period).apply(
            lambda window: np.dot(window, weights) / weight_sum, raw=True
        )

    @staticmethod
    def _calculate_rma(series: pd.Series, period: int) -> pd.Series:
        seed_series = series.rolling(window=period, min_periods=period).mean()
        result = pd.Series(np.nan, index=series.index, dtype=float)
        valid_seed_positions = np.flatnonzero(seed_series.notna().to_numpy())

        if len(valid_seed_positions) == 0:
            return result

        seed_position = int(valid_seed_positions[0])
        result.iloc[seed_position] = seed_series.iloc[seed_position]

        for position in range(seed_position + 1, len(series)):
            current_value = series.iloc[position]
            previous_rma = result.iloc[position - 1]

            if pd.isna(current_value):
                continue

            if pd.isna(previous_rma):
                restart_seed = seed_series.iloc[position]

                if pd.notna(restart_seed):
                    result.iloc[position] = restart_seed

                continue

            result.iloc[position] = (((period - 1) * previous_rma) + current_value) / period

        return result

    def _calculate_dema(self, series: pd.Series, period: int) -> pd.Series:
        ema_1 = self._calculate_ema(series, period)
        ema_2 = self._calculate_ema(ema_1, period)

        return 2.0 * ema_1 - ema_2

    def _calculate_tema(self, series: pd.Series, period: int) -> pd.Series:
        ema_1 = self._calculate_ema(series, period)
        ema_2 = self._calculate_ema(ema_1, period)
        ema_3 = self._calculate_ema(ema_2, period)

        return 3.0 * ema_1 - 3.0 * ema_2 + ema_3

    def _calculate_trima(self, series: pd.Series, period: int) -> pd.Series:
        if period % 2 == 0:
            first_period = period // 2
            second_period = first_period + 1
        else:
            first_period = (period + 1) // 2
            second_period = first_period

        first_sma = self._calculate_sma(series, first_period)

        return self._calculate_sma(first_sma, second_period)

    def _calculate_hma(self, series: pd.Series, period: int) -> pd.Series:
        half_period = max(1, period // 2)
        sqrt_period = max(1, int(round(np.sqrt(period))))
        half_wma = self._calculate_wma(series, half_period)
        full_wma = self._calculate_wma(series, period)
        raw_hma = 2.0 * half_wma - full_wma

        return self._calculate_wma(raw_hma, sqrt_period)

    def _calculate_zlema(self, series: pd.Series, period: int) -> pd.Series:
        lag = (period - 1) // 2

        if lag == 0:
            adjusted_series = series.copy()
        else:
            lagged_series = series.shift(lag)
            adjusted_series = series + (series - lagged_series)

        return self._calculate_ema(adjusted_series, period)

    @staticmethod
    def _calculate_kama(
        series: pd.Series, period: int, *, fast_period: int, slow_period: int
    ) -> pd.Series:
        directional_change = series.diff(periods=period).abs()
        one_period_change = series.diff().abs()
        volatility = one_period_change.rolling(window=period, min_periods=period).sum()
        efficiency_ratio = directional_change / volatility
        efficiency_ratio = efficiency_ratio.mask(volatility.eq(0.0), 0.0)
        fast_alpha = 2.0 / (fast_period + 1.0)
        slow_alpha = 2.0 / (slow_period + 1.0)
        smoothing_constant = (efficiency_ratio * (fast_alpha - slow_alpha) + slow_alpha) ** 2
        seed_series = series.rolling(window=period, min_periods=period).mean()
        result = pd.Series(np.nan, index=series.index, dtype=float)
        valid_seed_positions = np.flatnonzero(seed_series.notna().to_numpy())

        if len(valid_seed_positions) == 0:
            return result

        seed_position = int(valid_seed_positions[0])
        result.iloc[seed_position] = seed_series.iloc[seed_position]

        for position in range(seed_position + 1, len(series)):
            current_price = series.iloc[position]
            previous_kama = result.iloc[position - 1]
            current_sc = smoothing_constant.iloc[position]

            if pd.isna(current_price) or pd.isna(current_sc):
                continue

            if pd.isna(previous_kama):
                restart_seed = seed_series.iloc[position]

                if pd.notna(restart_seed):
                    result.iloc[position] = restart_seed

                continue

            result.iloc[position] = previous_kama + current_sc * (current_price - previous_kama)

        return result

    @staticmethod
    def _calculate_alma(
        series: pd.Series, period: int, *, offset: float, sigma: float
    ) -> pd.Series:
        center = offset * (period - 1)
        width = period / sigma
        positions = np.arange(period, dtype=float)
        weights = np.exp(-((positions - center) ** 2) / (2.0 * (width**2)))
        weight_sum = weights.sum()

        return series.rolling(window=period, min_periods=period).apply(
            lambda window: np.dot(window, weights) / weight_sum, raw=True
        )


__all__ = ["SUPPORTED_MOVING_AVERAGE_KINDS", "MovingAverageCalculator"]
