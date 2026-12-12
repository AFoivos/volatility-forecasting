"""Pick bid or ask prices as OHLC."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class QuoteOHLCAdapter:
    """Copy the bid_* or ask_* columns to open/high/low/close."""

    price_basis: str = "native"

    def __post_init__(self) -> None:
        if self.price_basis not in {"native", "bid", "ask", "mid"}:
            raise ValueError(f"Unsupported price_basis: {self.price_basis!r}")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a new DataFrame. The input is not changed."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("The input must be a pandas DataFrame.")
        result = df.copy()
        if self.price_basis == "native":
            return result

        columns = ("open", "high", "low", "close")
        required = [f"{self.price_basis}_{column}" for column in columns]
        missing = sorted(set(required) - set(df.columns))
        if missing:
            raise ValueError(f"Missing quote OHLC columns: {missing}")
        for column, source in zip(columns, required):
            result[column] = df[source]
        return result


__all__ = ["QuoteOHLCAdapter"]
