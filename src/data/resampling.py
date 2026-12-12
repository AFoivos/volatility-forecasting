"""Build larger bars from smaller ones."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OHLCResampler:
    """Resample OHLC bars and keep only complete ones."""

    source_frequency: str
    target_frequency: str
    timestamp_column: str = "timestamp"

    def resample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return the larger bars. Incomplete bars are dropped, not filled."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__!r}.")

        required_columns = {self.timestamp_column, "open", "high", "low", "close"}
        available_columns = set(df.columns)
        missing_columns = required_columns - available_columns

        if missing_columns:
            raise ValueError(
                f"Missing required columns for OHLC resampling: {sorted(missing_columns)}"
            )

        source_delta = pd.Timedelta(self.source_frequency)
        target_delta = pd.Timedelta(self.target_frequency)

        if target_delta <= source_delta:
            raise ValueError("target_frequency must be larger than source_frequency.")

        frequency_ratio = target_delta / source_delta

        if not float(frequency_ratio).is_integer():
            raise ValueError("target_frequency must be an integer multiple of source_frequency.")

        expected_source_rows = int(frequency_ratio)
        timestamp_series = df[self.timestamp_column]

        if not isinstance(timestamp_series.dtype, pd.DatetimeTZDtype):
            raise ValueError(
                "timestamp column must contain timezone-aware "
                "pandas datetime values before resampling."
            )

        working_data = df.copy().sort_values(self.timestamp_column).set_index(self.timestamp_column)
        aggregation_rules = {"open": "first", "high": "max", "low": "min", "close": "last"}

        if "volume" in working_data.columns:
            aggregation_rules["volume"] = "sum"

        resampler = working_data.resample(
            self.target_frequency, label="left", closed="left", origin="start_day"
        )

        aggregated_data = resampler.agg(aggregation_rules)
        source_counts = resampler.size()
        # keep a bar only if all its smaller bars exist
        complete_bin_mask = source_counts == expected_source_rows
        complete_data = (
            aggregated_data.loc[complete_bin_mask]
            .dropna(subset=["open", "high", "low", "close"])
            .reset_index()
        )

        if complete_data.empty:
            raise ValueError("Resampling produced no complete target candles.")

        return complete_data


__all__ = ["OHLCResampler"]
