"""Convert timestamps to UTC."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimestampNormalizer:
    """Parse the timestamp column as UTC."""

    timestamp_column: str = "timestamp"
    utc: bool = True

    def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy with UTC timestamps."""
        normalized_df = df.copy()
        normalized_df[self.timestamp_column] = pd.to_datetime(
            normalized_df[self.timestamp_column], errors="raise", utc=self.utc
        )

        return normalized_df


__all__ = ["TimestampNormalizer"]
