"""Find gaps between consecutive bars."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class GapAnalyzer:
    """List every gap longer than the expected bar length."""

    expected_frequency: str
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        try:
            expected_interval = pd.Timedelta(self.expected_frequency)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid expected_frequency: {self.expected_frequency!r}.") from exc

        if expected_interval <= pd.Timedelta(0):
            raise ValueError("expected_frequency must represent a positive time interval.")

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return one row per gap with its size and the number of missing bars."""
        timestamp_series = df[self.timestamp_column]
        expected_interval = pd.Timedelta(self.expected_frequency)
        observed_intervals = timestamp_series.diff()
        gap_mask = observed_intervals > expected_interval

        if not gap_mask.any():
            return pd.DataFrame(
                columns=[
                    "previous_timestamp",
                    "next_timestamp",
                    "observed_interval",
                    "expected_interval",
                    "missing_grid_slot_count",
                    "excess_interval_duration",
                ]
            )

        previous_timestamps = timestamp_series.shift(1)
        gaps = pd.DataFrame(
            {
                "previous_timestamp": (previous_timestamps.loc[gap_mask]),
                "next_timestamp": (timestamp_series.loc[gap_mask]),
                "observed_interval": (observed_intervals.loc[gap_mask]),
            }
        )

        gaps["expected_interval"] = expected_interval
        interval_multiple = gaps["observed_interval"] / expected_interval
        gaps["missing_grid_slot_count"] = (interval_multiple - 1).astype("int64")
        gaps["excess_interval_duration"] = gaps["observed_interval"] - expected_interval
        gaps = gaps.reset_index(drop=True)

        return gaps


__all__ = ["GapAnalyzer"]
