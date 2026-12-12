"""Decide which returns are valid."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FixedFrequencyTransitionPolicy:
    """A return is valid only if the two bars are exactly one step apart."""

    expected_frequency: str
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        try:
            expected_interval = pd.Timedelta(self.expected_frequency)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid expected_frequency: {self.expected_frequency!r}.") from exc

        if expected_interval <= pd.Timedelta(0):
            raise ValueError("expected_frequency must represent a positive time interval.")

    def build_mask(self, df: pd.DataFrame) -> pd.Series:
        """Return True where the previous bar is exactly one step earlier."""
        timestamp_series = df[self.timestamp_column]
        expected_interval = pd.Timedelta(self.expected_frequency)
        observed_intervals = timestamp_series.diff()
        # the first row has no previous bar, so it is always False
        valid_transition_mask = observed_intervals == expected_interval
        valid_transition_mask.name = "valid_fixed_frequency_transition"

        return valid_transition_mask


__all__ = ["FixedFrequencyTransitionPolicy"]
