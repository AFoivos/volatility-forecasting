"""Check the prices of a dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetValidator:
    """Check columns, missing values, OHLC consistency and positive prices."""

    required_columns: tuple[str, ...] = ("timestamp", "open", "high", "low", "close")
    timestamp_column: str = "timestamp"

    def validate(self, df: pd.DataFrame) -> None:
        """Raise if a check fails. The data is not changed."""
        self._validate_dataframe_type(df)
        self._validate_not_empty(df)
        self._validate_required_columns(df)
        self._validate_no_missing_values(df)
        self._validate_ohlc_consistency(df)
        self._validate_positive_prices(df)

    def _validate_dataframe_type(self, df: pd.DataFrame) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__!r}.")

    def _validate_not_empty(self, df: pd.DataFrame) -> None:
        if df.empty:
            raise ValueError("Dataset is empty.")

    def _validate_required_columns(self, df: pd.DataFrame) -> None:
        available_columns = set(df.columns)
        required_columns = set(self.required_columns)
        missing_columns = required_columns - available_columns

        if missing_columns:
            missing_columns_sorted = sorted(missing_columns)

            raise ValueError(f"Missing required columns: {missing_columns_sorted}")

    def _validate_no_missing_values(self, df: pd.DataFrame) -> None:
        required_df = df[list(self.required_columns)]
        missing_mask = required_df.isna()
        missing_counts = missing_mask.sum()
        missing_counts = missing_counts[missing_counts > 0]

        if not missing_counts.empty:
            missing_summary = missing_counts.to_dict()
            print(f"[WARNING] Missing values found: {missing_summary}")

    def _validate_ohlc_consistency(self, df: pd.DataFrame) -> None:
        open_series = df["open"]
        high_series = df["high"]
        low_series = df["low"]
        close_series = df["close"]
        invalid_mask = (
            (high_series < open_series)
            | (high_series < close_series)
            | (low_series > open_series)
            | (low_series > close_series)
            | (high_series < low_series)
        )

        invalid_count = invalid_mask.sum()

        if invalid_count > 0:
            raise ValueError(f"Found {invalid_count} rows with invalid OHLC relationships.")

    def _validate_positive_prices(self, df: pd.DataFrame) -> None:
        open_series = df["open"]
        high_series = df["high"]
        low_series = df["low"]
        close_series = df["close"]
        open_invalid_mask = open_series <= 0
        high_invalid_mask = high_series <= 0
        low_invalid_mask = low_series <= 0
        close_invalid_mask = close_series <= 0
        open_invalid_count = open_invalid_mask.sum()
        high_invalid_count = high_invalid_mask.sum()
        low_invalid_count = low_invalid_mask.sum()
        close_invalid_count = close_invalid_mask.sum()
        invalid_summary: dict[str, int] = {}

        if open_invalid_count > 0:
            invalid_summary["open"] = open_invalid_count

        if high_invalid_count > 0:
            invalid_summary["high"] = high_invalid_count

        if low_invalid_count > 0:
            invalid_summary["low"] = low_invalid_count

        if close_invalid_count > 0:
            invalid_summary["close"] = close_invalid_count

        if invalid_summary:
            raise ValueError(f"Non-positive OHLC prices found: {invalid_summary}")


@dataclass(frozen=True)
class QuoteQualityReport:
    """Counts of quote problems."""

    rows: int
    nonfinite_close_quotes: int
    crossed_close_quotes: int
    zero_close_spreads: int
    negative_close_spreads: int


@dataclass(frozen=True)
class BidAskMidValidator:
    """Check that bid, ask and mid prices agree."""

    def validate(self, frame: pd.DataFrame) -> QuoteQualityReport:
        """Return a report of the problems found."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        if frame.empty:
            raise ValueError("The quote dataset is empty.")

        quote_columns = ("bid_close", "ask_close", "spread_close")
        mid_columns = ("mid_open", "mid_high", "mid_low", "mid_close")
        required_columns = quote_columns + mid_columns
        missing = sorted(set(required_columns) - set(frame.columns))

        if missing:
            raise ValueError(f"Missing quote columns: {missing}.")

        try:
            numeric = frame.loc[:, list(required_columns)].apply(pd.to_numeric, errors="raise")
            values = numeric.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError("Bid/ask and mid quote columns must be numeric.") from exc

        if not np.isfinite(values[:, len(quote_columns) :]).all():
            raise ValueError("Mid OHLC contains missing or nonfinite values.")

        bid_close = values[:, 0]
        ask_close = values[:, 1]
        spread_close = values[:, 2]
        finite_close_quotes = np.isfinite(values[:, :3]).all(axis=1)

        return QuoteQualityReport(
            rows=len(frame),
            nonfinite_close_quotes=int((~finite_close_quotes).sum()),
            crossed_close_quotes=int((finite_close_quotes & (ask_close < bid_close)).sum()),
            zero_close_spreads=int((finite_close_quotes & (spread_close == 0)).sum()),
            negative_close_spreads=int((finite_close_quotes & (spread_close < 0)).sum()),
        )


__all__ = ["BidAskMidValidator", "DatasetValidator", "QuoteQualityReport"]
