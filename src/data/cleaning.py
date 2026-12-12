"""Cleaning steps for price data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class DatasetCleaner:
    """Sort rows, drop duplicate timestamps and drop rows with missing prices."""

    timestamp_column: str = "timestamp"
    sort_timestamps: bool = True
    drop_duplicate_timestamps: bool = True
    duplicate_keep: Literal["first", "last"] = "first"
    drop_missing_required_values: bool = False
    required_columns: tuple[str, ...] = ("timestamp", "open", "high", "low", "close")
    reset_index: bool = True

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a cleaned copy. Gaps are not filled."""
        cleaned_df = df.copy()

        if self.sort_timestamps:
            cleaned_df = cleaned_df.sort_values(by=self.timestamp_column)

        if self.drop_duplicate_timestamps:
            cleaned_df = cleaned_df.drop_duplicates(
                subset=[self.timestamp_column], keep=self.duplicate_keep
            )

        if self.drop_missing_required_values:
            cleaned_df = cleaned_df.dropna(subset=list(self.required_columns))

        if self.reset_index:
            cleaned_df = cleaned_df.reset_index(drop=True)

        return cleaned_df


__all__ = ["DatasetCleaner"]
