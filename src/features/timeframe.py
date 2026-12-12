"""Calculate a feature on a larger timeframe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from src.data.resampling import OHLCResampler


FeatureAvailability = Literal["bar_open", "bar_close"]

FeatureTimeframe = int | str | None


@dataclass(frozen=True)
class FeatureTimeframeAdapter:
    """Resample the bars and bring the result back to the original rows."""

    source_frequency: str
    timeframe: FeatureTimeframe
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        source_minutes = self._frequency_to_minutes(
            self.source_frequency, parameter_name="source_frequency"
        )

        if self.timeframe is None:
            return

        target_minutes = self._frequency_to_minutes(self.timeframe, parameter_name="timeframe")

        if target_minutes <= source_minutes:
            raise ValueError(
                "The feature timeframe must be strictly greater than the source frequency. Use timeframe=None for native features."
            )

        if target_minutes % source_minutes != 0:
            raise ValueError(
                "The feature timeframe must be an integer multiple of the source frequency."
            )

    @property
    def source_minutes(self) -> int:
        return self._frequency_to_minutes(self.source_frequency, parameter_name="source_frequency")

    @property
    def effective_minutes(self) -> int:
        if self.timeframe is None:
            return self.source_minutes

        return self._frequency_to_minutes(self.timeframe, parameter_name="timeframe")

    @property
    def effective_frequency(self) -> str:
        return f"{self.effective_minutes}min"

    @property
    def resampled(self) -> bool:
        return self.timeframe is not None

    @property
    def resampling_ratio(self) -> int:
        return self.effective_minutes // self.source_minutes

    def prepare_feature_frame(self, source_frame: pd.DataFrame) -> pd.DataFrame:
        """Return the bars on the feature timeframe."""
        if not isinstance(source_frame, pd.DataFrame):
            raise TypeError("source_frame must be a pandas DataFrame.")

        if self.timestamp_column not in source_frame.columns:
            raise ValueError(
                f"source_frame is missing the timestamp column {self.timestamp_column!r}."
            )

        if not self.resampled:
            return source_frame.copy()

        return OHLCResampler(
            source_frequency=self.source_frequency,
            target_frequency=self.effective_frequency,
            timestamp_column=self.timestamp_column,
        ).resample(source_frame)

    def align_to_source(
        self,
        source_frame: pd.DataFrame,
        feature_frame: pd.DataFrame,
        *,
        feature_columns: tuple[str, ...],
        availability: FeatureAvailability = "bar_close",
    ) -> pd.DataFrame:
        """Join the features back, only after the larger bar has closed."""
        self._validate_alignment_inputs(
            source_frame=source_frame,
            feature_frame=feature_frame,
            feature_columns=feature_columns,
            availability=availability,
        )

        source_data = source_frame.drop(columns=list(feature_columns), errors="ignore").copy()
        source_data["_feature_source_order"] = range(len(source_data))
        feature_data = feature_frame[[self.timestamp_column, *feature_columns]].copy()
        target_delta = pd.Timedelta(minutes=self.effective_minutes)

        if availability == "bar_close":
            feature_data["_feature_available_at"] = (
                feature_data[self.timestamp_column] + target_delta
            )
        else:
            feature_data["_feature_available_at"] = feature_data[self.timestamp_column]

        feature_data["_feature_valid_until"] = feature_data["_feature_available_at"] + target_delta
        feature_data = feature_data.drop(columns=[self.timestamp_column]).sort_values(
            "_feature_available_at"
        )
        source_data = source_data.sort_values(self.timestamp_column)
        aligned = pd.merge_asof(
            source_data,
            feature_data,
            left_on=self.timestamp_column,
            right_on="_feature_available_at",
            direction="backward",
            allow_exact_matches=True,
        )

        expired_mask = aligned[self.timestamp_column] >= aligned["_feature_valid_until"]
        aligned.loc[expired_mask, list(feature_columns)] = pd.NA
        aligned = aligned.sort_values("_feature_source_order").drop(
            columns=["_feature_source_order", "_feature_available_at", "_feature_valid_until"]
        )
        aligned.index = source_frame.index

        return aligned

    def _validate_alignment_inputs(
        self,
        *,
        source_frame: pd.DataFrame,
        feature_frame: pd.DataFrame,
        feature_columns: tuple[str, ...],
        availability: FeatureAvailability,
    ) -> None:
        if not isinstance(source_frame, pd.DataFrame):
            raise TypeError("source_frame must be a pandas DataFrame.")

        if not isinstance(feature_frame, pd.DataFrame):
            raise TypeError("feature_frame must be a pandas DataFrame.")

        if source_frame.empty or feature_frame.empty:
            raise ValueError("The source and feature frames must not be empty.")

        if not feature_columns:
            raise ValueError("feature_columns must not be empty.")

        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError("feature_columns contains duplicate names.")

        if availability not in {"bar_open", "bar_close"}:
            raise ValueError("availability must be 'bar_open' or 'bar_close'.")

        required_source = {self.timestamp_column}
        required_feature = {self.timestamp_column, *feature_columns}
        missing_source = required_source - set(source_frame.columns)
        missing_feature = required_feature - set(feature_frame.columns)

        if missing_source:
            raise ValueError(f"Missing source columns: {sorted(missing_source)}.")

        if missing_feature:
            raise ValueError(f"Missing feature columns: {sorted(missing_feature)}.")

        for frame_name, frame in (("source_frame", source_frame), ("feature_frame", feature_frame)):
            timestamp_series = frame[self.timestamp_column]

            if not isinstance(timestamp_series.dtype, pd.DatetimeTZDtype):
                raise ValueError(f"{frame_name}  must have timezone-aware datetime timestamps.")

            if timestamp_series.duplicated().any():
                raise ValueError(f"{frame_name}  contains duplicate timestamps.")

    @staticmethod
    def _frequency_to_minutes(value: int | str, *, parameter_name: str) -> int:
        if isinstance(value, bool):
            raise TypeError(f"{parameter_name}  must not be a boolean.")

        if isinstance(value, int):
            if value <= 0:
                raise ValueError(f"{parameter_name}  must be positive.")
            return value

        if not isinstance(value, str):
            raise TypeError(f"{parameter_name}  must be an integer or a pandas-compatible string.")

        try:
            frequency_delta = pd.Timedelta(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{parameter_name}={value!r}  is not a valid fixed frequency."
            ) from exc

        one_minute = pd.Timedelta(minutes=1)

        if frequency_delta <= pd.Timedelta(0) or frequency_delta % one_minute != pd.Timedelta(0):
            raise ValueError(f"{parameter_name}  must be a positive frequency in whole minutes.")

        return int(frequency_delta / one_minute)


__all__ = ["FeatureAvailability", "FeatureTimeframe", "FeatureTimeframeAdapter"]
