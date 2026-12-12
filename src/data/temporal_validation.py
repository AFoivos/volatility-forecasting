"""Check the timestamps of a dataset."""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalValidator:
    """Check time zone, order, duplicates, frequency and gaps."""

    timestamp_column: str = "timestamp"
    require_utc: bool = True
    expected_frequency: str | None = None

    def validate(self, df: pd.DataFrame) -> None:
        """Raise on errors and warn about gaps."""
        self._validate_datetime_dtype(df)
        self._validate_timezone(df)
        self._validate_no_missing_timestamps(df)
        self._validate_unique_timestamp(df)
        self._validate_chronological_order(df)

        if self.expected_frequency is not None:
            self._validate_frequency_grid(df)
            self._validate_gaps(df)

    def _validate_datetime_dtype(self, df: pd.DataFrame) -> None:
        timestamp_series = df[self.timestamp_column]

        if not pd.api.types.is_datetime64_any_dtype(timestamp_series.dtype):
            raise TypeError(
                "Timestamp column must have a pandas datetime dtype. "
                f"Got {timestamp_series.dtype!r}."
            )

    def _validate_timezone(self, df: pd.DataFrame) -> None:
        if not self.require_utc:
            return

        timestamp_series = df[self.timestamp_column]

        if not isinstance(timestamp_series.dtype, pd.DatetimeTZDtype):
            raise ValueError("Timestamp column must be timezone-aware when require_utc=True.")

        timezone = str(timestamp_series.dtype.tz)

        if timezone != "UTC":
            raise ValueError(
                f"Timestamp column must be normalized to UTC. Got timezone {timezone!r}."
            )

    def _validate_no_missing_timestamps(self, df: pd.DataFrame) -> None:
        timestamp_series = df[self.timestamp_column]
        missing_mask = timestamp_series.isna()
        missing_count = missing_mask.sum()

        if missing_count > 0:
            raise ValueError(f"Found {missing_count} missing timestamps (NaT).")

    def _validate_unique_timestamp(self, df: pd.DataFrame) -> None:
        timestamp_series = df[self.timestamp_column]
        duplicate_mask = timestamp_series.duplicated()
        duplicate_count = duplicate_mask.sum()

        if duplicate_count > 0:
            print(f"[WARNING] Found {duplicate_count} duplicated timestamps.")

    def _validate_chronological_order(self, df: pd.DataFrame) -> None:
        timestamp_series = df[self.timestamp_column]

        if not timestamp_series.is_monotonic_increasing:
            print("[WARNING] Timestamps are not in chronological order.")

    def _validate_frequency_grid(self, df: pd.DataFrame) -> None:
        timestamp_series = df[self.timestamp_column]

        try:
            expected_delta = pd.Timedelta(self.expected_frequency)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid expected_frequency: {self.expected_frequency!r}.") from exc

        if expected_delta <= pd.Timedelta(0):
            raise ValueError("expected_frequency must represent a positive time interval.")

        intervals = timestamp_series.diff().dropna()
        invalid_mask = (intervals % expected_delta) != pd.Timedelta(0)
        invalid_count = invalid_mask.sum()

        if invalid_count > 0:
            raise ValueError(
                f"Found {invalid_count} timestamp intervals "
                "that are not aligned with expected frequency "
                f"{self.expected_frequency!r}."
            )

    def _validate_gaps(self, df: pd.DataFrame) -> None:
        timestamp_series = df[self.timestamp_column]
        expected_delta = pd.Timedelta(self.expected_frequency)
        intervals = timestamp_series.diff().dropna()
        gap_mask = intervals > expected_delta
        gap_count = gap_mask.sum()

        if gap_count > 0:
            print(
                "[WARNING] "
                f"Found {gap_count} temporal gaps larger than "
                f"expected frequency {self.expected_frequency!r}."
            )


__all__ = ["TemporalValidator"]
