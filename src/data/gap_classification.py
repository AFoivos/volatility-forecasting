"""Label the gaps found in a price series."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class GapClassifier:
    """Label each gap as expected_closure, suspicious or unknown."""

    asset_class: str

    def __post_init__(self) -> None:
        if not isinstance(self.asset_class, str):
            raise ValueError("asset_class must be a non-empty string.")

        if not self.asset_class.strip():
            raise ValueError("asset_class must be a non-empty string.")

    def classify(self, gaps: pd.DataFrame) -> pd.DataFrame:
        """Add the label and the reason for it."""
        previous_timestamps = gaps["previous_timestamp"]
        next_timestamps = gaps["next_timestamp"]
        missing_grid_slot_count = gaps["missing_grid_slot_count"]
        classified = gaps.copy()
        classified["gap_classification"] = "unknown"
        classified["classification_reason"] = "No conservative classification rule matched."

        if classified.empty:
            return classified

        normalized_asset_class = self.asset_class.strip().lower()

        if normalized_asset_class == "crypto":
            classified["gap_classification"] = "suspicious"
            classified["classification_reason"] = (
                "Crypto v1 policy treats detected gaps as "
                "suspicious because no scheduled weekly "
                "market closure is assumed."
            )

            return classified

        if normalized_asset_class == "fx":
            previous_day_of_week = previous_timestamps.dt.dayofweek
            next_day_of_week = next_timestamps.dt.dayofweek
            fx_weekend_mask = (previous_day_of_week == 4) & (next_day_of_week == 6)
            classified.loc[fx_weekend_mask, "gap_classification"] = "expected_closure"
            classified.loc[fx_weekend_mask, "classification_reason"] = (
                "FX Friday-to-Sunday gap matches the recurring weekly market-closure structure."
            )

            single_grid_slot_mask = missing_grid_slot_count == 1
            suspicious_fx_mask = single_grid_slot_mask & ~fx_weekend_mask
            classified.loc[suspicious_fx_mask, "gap_classification"] = "suspicious"
            classified.loc[suspicious_fx_mask, "classification_reason"] = (
                "FX gap contains exactly one intermediate "
                "temporal grid slot and does not match the "
                "Friday-to-Sunday weekend rule."
            )

            return classified

        classified["classification_reason"] = (
            f"No v1 classification policy is defined for asset_class={normalized_asset_class!r}."
        )

        return classified


__all__ = ["GapClassifier"]
