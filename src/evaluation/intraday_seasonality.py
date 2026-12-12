"""Check if the intraday pattern holds out of sample."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.features import IntradaySeasonalityProfile


@dataclass(frozen=True)
class IntradaySeasonalityDiagnostics:
    """Result of comparing the training and evaluation profiles."""

    slot_table: pd.DataFrame
    pearson_correlation: float
    spearman_correlation: float
    training_max_min_ratio: float
    evaluation_max_min_ratio: float
    adjusted_evaluation_max_min_ratio: float
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp | None
    evaluation_observations: int
    evaluation_observed_slots: int
    missing_evaluation_slots: tuple[int, ...]
    slot_coverage_ratio: float

    def select_extreme_slots(
        self,
        *,
        top_n: int = 10,
        period: Literal["training", "evaluation"] = "training",
        direction: Literal["highest", "lowest"] = "highest",
    ) -> pd.DataFrame:
        """Return the slots with the highest or lowest volatility."""
        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError("top_n must be an integer.")

        if top_n <= 0:
            raise ValueError("top_n must be positive.")

        if period not in {"training", "evaluation"}:
            raise ValueError("period must be 'training' or 'evaluation'.")

        if direction not in {"highest", "lowest"}:
            raise ValueError("direction must be 'highest' or 'lowest'.")

        volatility_column = f"{period}_slot_volatility"
        ascending = direction == "lowest"
        available_slots = self.slot_table.dropna(subset=[volatility_column])

        return (
            available_slots.sort_values(volatility_column, ascending=ascending, kind="mergesort")
            .head(top_n)
            .copy()
            .reset_index(drop=True)
        )

    def to_summary_record(self, *, asset: str) -> dict[str, object]:
        """Return the main numbers as a dictionary."""
        if not isinstance(asset, str):
            raise TypeError("asset must be a string.")

        if not asset.strip():
            raise ValueError("asset must not be empty.")

        return {
            "asset": asset,
            "evaluation_start": self.evaluation_start,
            "evaluation_end": self.evaluation_end,
            "evaluation_observations": self.evaluation_observations,
            "observed_slots": len(self.slot_table),
            "evaluation_observed_slots": self.evaluation_observed_slots,
            "missing_evaluation_slots": self.missing_evaluation_slots,
            "slot_coverage_ratio": self.slot_coverage_ratio,
            "pearson_correlation": self.pearson_correlation,
            "spearman_correlation": self.spearman_correlation,
            "training_max_min_ratio": self.training_max_min_ratio,
            "evaluation_max_min_ratio": self.evaluation_max_min_ratio,
            "adjusted_evaluation_max_min_ratio": (self.adjusted_evaluation_max_min_ratio),
        }


@dataclass(frozen=True)
class IntradayVolatilitySeasonalityEvaluator:
    """Compare a fitted profile with later data."""

    def evaluate(
        self,
        frame: pd.DataFrame,
        *,
        profile: IntradaySeasonalityProfile,
        evaluation_start: str | pd.Timestamp,
        evaluation_end: str | pd.Timestamp | None = None,
        timestamp_column: str = "timestamp",
        return_column: str = "log_return",
    ) -> IntradaySeasonalityDiagnostics:
        """Return the diagnostics for the evaluation period."""
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("frame must be a pandas DataFrame.")

        if frame.empty:
            raise ValueError("frame must not be empty.")

        if not isinstance(profile, IntradaySeasonalityProfile):
            raise TypeError("profile must be an IntradaySeasonalityProfile.")

        for value, parameter_name in (
            (timestamp_column, "timestamp_column"),
            (return_column, "return_column"),
        ):
            if not isinstance(value, str):
                raise TypeError(f"{parameter_name}  must be a string.")

            if not value.strip():
                raise ValueError(f"{parameter_name}  must not be empty.")

            if value not in frame.columns:
                raise ValueError(f"Required column {value!r}  does not exist.")

        timestamps = frame[timestamp_column]

        if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
            raise TypeError(
                f"Column {timestamp_column!r}  must be a timezone-aware pandas datetime."
            )

        if timestamps.isna().any():
            raise ValueError(f"Column {timestamp_column!r}  must not contain NaT.")

        if not timestamps.is_monotonic_increasing:
            raise ValueError(f"Column {timestamp_column!r}  must be in time order.")

        if not timestamps.is_unique:
            raise ValueError(f"Column {timestamp_column!r}  must be unique.")

        returns = frame[return_column]

        if not pd.api.types.is_numeric_dtype(returns):
            raise TypeError(f"Column {return_column!r}  must be numeric.")

        non_missing_returns = returns.dropna().to_numpy(dtype=float, copy=False)

        if not np.isfinite(non_missing_returns).all():
            raise ValueError(f"Column {return_column!r}  contains non-finite values.")

        resolved_start = self._parse_boundary(evaluation_start, parameter_name="evaluation_start")
        resolved_end = (
            None
            if evaluation_end is None
            else self._parse_boundary(evaluation_end, parameter_name="evaluation_end")
        )

        if profile.fit_before is None:
            raise ValueError("profile needs an explicit fit_before for out-of-sample evaluation.")

        if profile.fit_before != resolved_start:
            raise ValueError("profile.fit_before must equal evaluation_start.")

        if resolved_end is not None and resolved_end <= resolved_start:
            raise ValueError("evaluation_end must be after evaluation_start.")

        evaluation_mask = timestamps >= resolved_start

        if resolved_end is not None:
            evaluation_mask &= timestamps < resolved_end

        evaluation_frame = (
            frame.loc[evaluation_mask, [timestamp_column, return_column]]
            .dropna(subset=[return_column])
            .copy()
        )

        if len(evaluation_frame) < 2:
            raise ValueError("The evaluation sample needs at least two valid returns.")

        evaluation_frame["intraday_slot"] = self._build_slots(
            evaluation_frame[timestamp_column], slot_minutes=profile.slot_minutes
        )

        evaluation_statistics = evaluation_frame.groupby("intraday_slot", sort=True)[
            return_column
        ].agg(
            evaluation_observations="size",
            evaluation_slot_volatility=lambda values: values.std(ddof=1),
        )

        training_slots = set(profile.slot_volatility.index)
        factor_slots = set(profile.factors.index)
        evaluation_slots = set(evaluation_statistics.index)
        comparable_evaluation_slots = set(
            evaluation_statistics.index[evaluation_statistics["evaluation_slot_volatility"].notna()]
        )

        if training_slots != factor_slots:
            raise ValueError("The profile factors and slot volatilities have different slots.")

        new_in_evaluation = sorted(evaluation_slots - training_slots)

        if new_in_evaluation:
            raise ValueError(
                f"The evaluation sample has slots without a training factor: {new_in_evaluation}."
            )

        missing_in_evaluation = tuple(sorted(training_slots - comparable_evaluation_slots))
        evaluation_observed_slots = len(comparable_evaluation_slots)
        slot_coverage_ratio = evaluation_observed_slots / len(training_slots)

        if evaluation_observed_slots < 2:
            raise ValueError(
                "At least two training slots with valid evaluation volatility are required."
            )

        slot_table = pd.DataFrame(
            {
                "training_slot_volatility": profile.slot_volatility,
                "training_factor": profile.factors,
            }
        ).join(evaluation_statistics, how="left", validate="one_to_one")
        slot_table["evaluation_observations"] = (
            slot_table["evaluation_observations"].fillna(0).astype(int)
        )

        evaluation_overall_volatility = float(evaluation_frame[return_column].std(ddof=1))

        if not np.isfinite(evaluation_overall_volatility) or evaluation_overall_volatility <= 0.0:
            raise ValueError("The overall evaluation volatility must be positive and finite.")

        slot_table["evaluation_factor"] = (
            slot_table["evaluation_slot_volatility"] / evaluation_overall_volatility
        )
        slot_table["adjusted_evaluation_slot_volatility"] = (
            slot_table["evaluation_slot_volatility"] / slot_table["training_factor"]
        )

        slot_table = slot_table.reset_index()
        slot_table["time"] = slot_table["intraday_slot"].map(
            lambda slot: self._format_slot_time(int(slot), slot_minutes=profile.slot_minutes)
        )
        slot_table["training_rank"] = (
            slot_table["training_slot_volatility"].rank(method="min", ascending=False).astype(int)
        )
        slot_table["evaluation_rank"] = (
            slot_table["evaluation_slot_volatility"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )
        slot_table["rank_change"] = (
            slot_table["evaluation_rank"] - slot_table["training_rank"]
        ).astype("Int64")

        slot_table = (
            slot_table[
                [
                    "intraday_slot",
                    "time",
                    "evaluation_observations",
                    "training_slot_volatility",
                    "evaluation_slot_volatility",
                    "training_factor",
                    "evaluation_factor",
                    "adjusted_evaluation_slot_volatility",
                    "training_rank",
                    "evaluation_rank",
                    "rank_change",
                ]
            ]
            .sort_values("intraday_slot")
            .reset_index(drop=True)
        )

        comparable_slot_table = slot_table.dropna(subset=["evaluation_slot_volatility"])
        comparable_training_volatility = comparable_slot_table["training_slot_volatility"]
        evaluation_volatility = comparable_slot_table["evaluation_slot_volatility"]
        pearson_correlation = float(comparable_training_volatility.corr(evaluation_volatility))
        spearman_correlation = float(
            comparable_training_volatility.rank(method="average").corr(
                evaluation_volatility.rank(method="average")
            )
        )

        if not np.isfinite([pearson_correlation, spearman_correlation]).all():
            raise ValueError("The train/evaluation correlations are not finite.")

        training_ratio = self._max_min_ratio(slot_table["training_slot_volatility"])
        evaluation_ratio = self._max_min_ratio(evaluation_volatility)
        adjusted_evaluation_ratio = self._max_min_ratio(
            comparable_slot_table["adjusted_evaluation_slot_volatility"]
        )

        return IntradaySeasonalityDiagnostics(
            slot_table=slot_table.copy(),
            pearson_correlation=pearson_correlation,
            spearman_correlation=spearman_correlation,
            training_max_min_ratio=training_ratio,
            evaluation_max_min_ratio=evaluation_ratio,
            adjusted_evaluation_max_min_ratio=(adjusted_evaluation_ratio),
            evaluation_start=resolved_start,
            evaluation_end=resolved_end,
            evaluation_observations=len(evaluation_frame),
            evaluation_observed_slots=evaluation_observed_slots,
            missing_evaluation_slots=missing_in_evaluation,
            slot_coverage_ratio=slot_coverage_ratio,
        )

    @staticmethod
    def _parse_boundary(value: str | pd.Timestamp, *, parameter_name: str) -> pd.Timestamp:
        if not isinstance(value, (str, pd.Timestamp)):
            raise TypeError(f"{parameter_name}  must be a str or pandas Timestamp.")

        try:
            parsed = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{parameter_name}  cannot be converted to a timestamp.") from exc

        if parsed.tzinfo is None:
            raise ValueError(f"{parameter_name}  must be timezone-aware.")

        return parsed

    @staticmethod
    def _build_slots(timestamps: pd.Series, *, slot_minutes: int) -> pd.Series:
        minutes_since_midnight = timestamps.dt.hour * 60 + timestamps.dt.minute
        aligned = (
            (minutes_since_midnight % slot_minutes == 0)
            & (timestamps.dt.second == 0)
            & (timestamps.dt.microsecond == 0)
        )

        if not aligned.all():
            examples = timestamps.loc[~aligned].head(5).tolist()
            raise ValueError(
                f"Some timestamps are not aligned with {slot_minutes}-minute grid: {examples}."
            )

        return (minutes_since_midnight // slot_minutes).astype(int)

    @staticmethod
    def _format_slot_time(slot: int, *, slot_minutes: int) -> str:
        total_minutes = slot * slot_minutes
        hours, minutes = divmod(total_minutes, 60)
        return f"{hours:02d}:{minutes:02d}"

    @staticmethod
    def _max_min_ratio(values: pd.Series) -> float:
        minimum = float(values.min())
        maximum = float(values.max())

        if not np.isfinite([minimum, maximum]).all() or minimum <= 0.0:
            raise ValueError("The max/min ratio requires positive, finite values.")

        return maximum / minimum


__all__ = ["IntradaySeasonalityDiagnostics", "IntradayVolatilitySeasonalityEvaluator"]
