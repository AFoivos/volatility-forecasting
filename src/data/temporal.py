"""Summarise the time structure of a dataset."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalProfile:
    """Summary returned by TemporalProfiler."""

    start_timestamp: pd.Timestamp
    end_timestamp: pd.Timestamp
    observation_count: int
    interval_count: int
    total_span: pd.Timedelta
    expected_frequency: str
    expected_interval: pd.Timedelta
    minimum_interval: pd.Timedelta | None
    median_interval: pd.Timedelta | None
    maximum_interval: pd.Timedelta | None
    expected_interval_count: int
    non_expected_interval_count: int
    expected_interval_ratio: float | None


@dataclass(frozen=True)
class TemporalProfiler:
    """Describe the time steps in a dataset."""

    expected_frequency: str
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        try:
            expected_interval = pd.Timedelta(self.expected_frequency)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid expected_frequency: {self.expected_frequency!r}.") from exc

        if expected_interval <= pd.Timedelta(0):
            raise ValueError("expected_frequency must represent a positive time interval.")

    def profile(self, df: pd.DataFrame) -> TemporalProfile:
        """Return the summary."""
        timestamp_series = df[self.timestamp_column]
        start_timestamp = timestamp_series.iloc[0]
        end_timestamp = timestamp_series.iloc[-1]
        observation_count = len(timestamp_series)
        total_span = end_timestamp - start_timestamp
        expected_interval = pd.Timedelta(self.expected_frequency)
        intervals = timestamp_series.diff().dropna()
        interval_count = len(intervals)

        if interval_count == 0:
            return TemporalProfile(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                observation_count=observation_count,
                interval_count=0,
                total_span=total_span,
                expected_frequency=self.expected_frequency,
                expected_interval=expected_interval,
                minimum_interval=None,
                median_interval=None,
                maximum_interval=None,
                expected_interval_count=0,
                non_expected_interval_count=0,
                expected_interval_ratio=None,
            )

        minimum_interval = intervals.min()
        median_interval = intervals.median()
        maximum_interval = intervals.max()
        expected_mask = intervals == expected_interval
        expected_interval_count = int(expected_mask.sum())
        non_expected_interval_count = interval_count - expected_interval_count
        expected_interval_ratio = expected_interval_count / interval_count

        return TemporalProfile(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            observation_count=observation_count,
            interval_count=interval_count,
            total_span=total_span,
            expected_frequency=self.expected_frequency,
            expected_interval=expected_interval,
            minimum_interval=minimum_interval,
            median_interval=median_interval,
            maximum_interval=maximum_interval,
            expected_interval_count=expected_interval_count,
            non_expected_interval_count=non_expected_interval_count,
            expected_interval_ratio=expected_interval_ratio,
        )

    def interval_distribution(self, df: pd.DataFrame) -> pd.DataFrame:
        """Count how often each time step appears."""
        timestamp_series = df[self.timestamp_column]
        intervals = timestamp_series.diff().dropna()

        if intervals.empty:
            return pd.DataFrame(columns=["interval", "count", "share"])

        interval_counts = intervals.value_counts(sort=False).sort_index()
        distribution = interval_counts.rename_axis("interval").reset_index(name="count")
        distribution["share"] = distribution["count"] / len(intervals)

        return distribution


__all__ = ["TemporalProfile", "TemporalProfiler"]
