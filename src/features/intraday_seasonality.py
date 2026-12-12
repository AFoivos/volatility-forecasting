"""Remove the time-of-day pattern from returns."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IntradaySeasonalityProfile:
    """Volatility factor of each time slot, fitted on past data."""

    factors: pd.Series
    slot_volatility: pd.Series
    overall_volatility: float
    slot_minutes: int
    fit_before: pd.Timestamp | None


@dataclass(frozen=True)
class IntradayVolatilitySeasonalityCalculator:
    """Fit and apply the time-of-day profile."""

    def fit_profile(
        self,
        df: pd.DataFrame,
        *,
        return_column: str = "log_return",
        timestamp_column: str = "timestamp",
        slot_minutes: int = 30,
        fit_before: str | pd.Timestamp | None = None,
    ) -> IntradaySeasonalityProfile:
        """Factor = volatility of the slot / overall volatility, before fit_before."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("df must not be empty.")

        self._validate_column_name(return_column, parameter_name="return_column")
        self._validate_column_name(timestamp_column, parameter_name="timestamp_column")

        if return_column not in df.columns:
            raise KeyError(f"Return column {return_column!r} does not exist in the DataFrame.")

        if timestamp_column not in df.columns:
            raise KeyError(
                f"Timestamp column {timestamp_column!r} does not exist in the DataFrame."
            )

        return_series = df[return_column]

        if not pd.api.types.is_numeric_dtype(return_series):
            raise TypeError(f"Return column {return_column!r} must contain numeric data.")

        non_missing_returns = return_series.dropna().to_numpy(dtype=float, copy=False)

        if not np.isfinite(non_missing_returns).all():
            raise ValueError(f"Return column {return_column!r} contains non-finite values.")

        timestamp_series = df[timestamp_column]

        if not pd.api.types.is_datetime64_any_dtype(timestamp_series.dtype):
            raise TypeError(
                f"Timestamp column {timestamp_column!r} must already have pandas datetime dtype."
            )

        validated_slot_minutes = self._validate_slot_minutes(slot_minutes)
        resolved_fit_before = self._resolve_fit_before(fit_before)

        if resolved_fit_before is None:
            training_mask = pd.Series(True, index=df.index, dtype=bool)
        else:
            try:
                training_mask = timestamp_series < resolved_fit_before
            except TypeError as exc:
                raise ValueError(
                    "fit_before is not timezone-compatible with "
                    f"timestamp column {timestamp_column!r}."
                ) from exc

        training_frame = df.loc[training_mask, [timestamp_column, return_column]].copy()
        training_frame = training_frame.dropna(subset=[return_column])

        if len(training_frame) < 2:
            raise ValueError(
                "At least two valid training return observations "
                "are required to estimate volatility seasonality."
            )

        intraday_slot = self._build_intraday_slot(
            training_frame[timestamp_column], slot_minutes=validated_slot_minutes
        )

        training_frame["_intraday_slot"] = intraday_slot
        overall_volatility = float(training_frame[return_column].std(ddof=1))

        if not np.isfinite(overall_volatility):
            raise ValueError(
                "Overall training volatility could not be estimated as a finite value."
            )

        if overall_volatility <= 0.0:
            raise ValueError("Overall training volatility must be greater than zero.")

        slot_volatility = (
            training_frame.groupby("_intraday_slot")[return_column].std(ddof=1).sort_index()
        )

        slot_volatility.index.name = "intraday_slot"
        slot_volatility.name = "slot_volatility"

        if slot_volatility.isna().any():
            invalid_slots = slot_volatility[slot_volatility.isna()].index.tolist()

            raise ValueError(
                "Some intraday slots do not have enough valid "
                "training observations to estimate sample volatility. "
                f"Slots: {invalid_slots}"
            )

        slot_values = slot_volatility.to_numpy(dtype=float, copy=False)

        if not np.isfinite(slot_values).all():
            raise ValueError("Estimated slot volatilities must all be finite.")

        if (slot_volatility <= 0.0).any():
            zero_or_negative_slots = slot_volatility[slot_volatility <= 0.0].index.tolist()

            raise ValueError(
                "Every fitted intraday slot must have strictly "
                "positive volatility. "
                f"Invalid slots: {zero_or_negative_slots}"
            )

        # a factor above 1 means the slot is more volatile than average
        factors = slot_volatility / overall_volatility
        factors.name = "seasonality_factor"
        factor_values = factors.to_numpy(dtype=float, copy=False)

        if not np.isfinite(factor_values).all():
            raise ValueError("Estimated seasonality factors must all be finite.")

        if (factors <= 0.0).any():
            raise ValueError("Estimated seasonality factors must all be strictly positive.")

        return IntradaySeasonalityProfile(
            factors=factors.copy(),
            slot_volatility=slot_volatility.copy(),
            overall_volatility=overall_volatility,
            slot_minutes=validated_slot_minutes,
            fit_before=resolved_fit_before,
        )

    def apply_profile(
        self,
        df: pd.DataFrame,
        *,
        profile: IntradaySeasonalityProfile,
        return_column: str = "log_return",
        timestamp_column: str = "timestamp",
        output_column: str = "adjusted_log_return",
        factor_output_column: str | None = None,
    ) -> pd.DataFrame:
        """Divide each return by the factor of its slot."""
        result = df.copy()

        if not isinstance(profile, IntradaySeasonalityProfile):
            raise TypeError("profile must be an IntradaySeasonalityProfile.")

        self._validate_column_name(return_column, parameter_name="return_column")
        self._validate_column_name(timestamp_column, parameter_name="timestamp_column")
        self._validate_column_name(output_column, parameter_name="output_column")

        if factor_output_column is not None:
            self._validate_column_name(factor_output_column, parameter_name="factor_output_column")

        if return_column not in result.columns:
            raise KeyError(f"Return column {return_column!r} does not exist in the DataFrame.")

        if timestamp_column not in result.columns:
            raise KeyError(
                f"Timestamp column {timestamp_column!r} does not exist in the DataFrame."
            )

        return_series = result[return_column]

        if not pd.api.types.is_numeric_dtype(return_series):
            raise TypeError(f"Return column {return_column!r} must contain numeric data.")

        non_missing_returns = return_series.dropna().to_numpy(dtype=float, copy=False)

        if not np.isfinite(non_missing_returns).all():
            raise ValueError(f"Return column {return_column!r} contains non-finite values.")

        timestamp_series = result[timestamp_column]

        if not pd.api.types.is_datetime64_any_dtype(timestamp_series.dtype):
            raise TypeError(
                f"Timestamp column {timestamp_column!r} must already have pandas datetime dtype."
            )

        intraday_slot = self._build_intraday_slot(
            timestamp_series, slot_minutes=profile.slot_minutes
        )

        applied_factors = intraday_slot.map(profile.factors)
        missing_factor_mask = applied_factors.isna() & return_series.notna()

        if missing_factor_mask.any():
            unseen_slots = sorted(set(intraday_slot.loc[missing_factor_mask].tolist()))

            raise ValueError(
                "Some observations belong to intraday slots that were "
                "not present in the fitted training profile. "
                f"Unseen slots: {unseen_slots}"
            )

        if (applied_factors <= 0.0).any():
            raise ValueError("Applied seasonality factors must be strictly positive.")

        adjusted_returns = return_series.astype(float) / applied_factors
        result[output_column] = adjusted_returns

        if factor_output_column is not None:
            result[factor_output_column] = applied_factors
        return result

    def add_adjusted_returns(
        self,
        df: pd.DataFrame,
        *,
        return_column: str = "log_return",
        timestamp_column: str = "timestamp",
        output_column: str = "adjusted_log_return",
        factor_output_column: str | None = None,
        slot_minutes: int = 30,
        fit_before: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Fit and apply in one step."""
        profile = self.fit_profile(
            df,
            return_column=return_column,
            timestamp_column=timestamp_column,
            slot_minutes=slot_minutes,
            fit_before=fit_before,
        )

        return self.apply_profile(
            df,
            profile=profile,
            return_column=return_column,
            timestamp_column=timestamp_column,
            output_column=output_column,
            factor_output_column=factor_output_column,
        )

    @staticmethod
    def _validate_column_name(value: str, *, parameter_name: str) -> None:
        if not isinstance(value, str):
            raise TypeError(f"{parameter_name} must be a string.")

        if not value.strip():
            raise ValueError(f"{parameter_name} must not be empty.")

    @staticmethod
    def _validate_slot_minutes(slot_minutes: int) -> int:
        if not isinstance(slot_minutes, int) or isinstance(slot_minutes, bool):
            raise TypeError("slot_minutes must be an integer.")

        if slot_minutes <= 0:
            raise ValueError("slot_minutes must be greater than zero.")

        minutes_per_day = 24 * 60

        if minutes_per_day % slot_minutes != 0:
            raise ValueError("slot_minutes must divide 1440 minutes exactly.")

        return slot_minutes

    @staticmethod
    def _resolve_fit_before(fit_before: str | pd.Timestamp | None) -> pd.Timestamp | None:
        if fit_before is None:
            return None

        if not isinstance(fit_before, (str, pd.Timestamp)):
            raise TypeError("fit_before must be a string, pandas Timestamp, or None.")

        try:
            return pd.Timestamp(fit_before)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Could not parse fit_before={fit_before!r} as pandas Timestamp."
            ) from exc

    @staticmethod
    def _build_intraday_slot(timestamps: pd.Series, *, slot_minutes: int) -> pd.Series:
        minutes_since_midnight = timestamps.dt.hour * 60 + timestamps.dt.minute
        aligned_to_slot_grid = (minutes_since_midnight % slot_minutes) == 0
        zero_seconds = timestamps.dt.second == 0
        zero_microseconds = timestamps.dt.microsecond == 0
        valid_alignment = aligned_to_slot_grid & zero_seconds & zero_microseconds

        if not valid_alignment.all():
            invalid_timestamps = timestamps.loc[~valid_alignment].head(5).tolist()

            raise ValueError(
                "Some timestamps are not aligned to the configured "
                f"{slot_minutes}-minute intraday grid. "
                "Examples: "
                f"{invalid_timestamps}"
            )

        return (minutes_since_midnight // slot_minutes).astype(int)


__all__ = ["IntradaySeasonalityProfile", "IntradayVolatilitySeasonalityCalculator"]
