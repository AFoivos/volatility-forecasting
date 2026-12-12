"""Use the stored mid prices as OHLC."""

from __future__ import annotations

import pandas as pd


_OHLC_FIELDS: tuple[str, ...] = ("open", "high", "low", "close")


def select_mid_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy where open/high/low/close are the mid prices."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if frame.empty:
        raise ValueError("The quote dataset is empty.")

    mid_columns = tuple(f"mid_{field}" for field in _OHLC_FIELDS)
    missing = sorted(set(mid_columns) - set(frame.columns))

    if missing:
        raise ValueError(f"Missing mid OHLC columns: {missing}.")

    selected = frame.copy()

    for field in _OHLC_FIELDS:
        selected[field] = frame[f"mid_{field}"]

    return selected


__all__ = ["select_mid_ohlc"]
