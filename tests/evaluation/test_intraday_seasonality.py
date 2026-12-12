"""Έλεγχοι reusable αξιολόγησης intraday volatility seasonality."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    IntradaySeasonalityDiagnostics,
    IntradayVolatilitySeasonalityEvaluator,
)
from src.features import (
    IntradaySeasonalityProfile,
    IntradayVolatilitySeasonalityCalculator,
)


def _build_train_test_frame() -> tuple[pd.DataFrame, pd.Timestamp]:
    """Δημιουργεί τέσσερα slots με ίδιο train/test rank profile."""

    timestamps = pd.date_range(
        "2025-01-01 00:00:00",
        periods=32,
        freq="6h",
        tz="UTC",
    )
    split_timestamp = pd.Timestamp(
        "2025-01-05 00:00:00",
        tz="UTC",
    )

    slot_scales = {
        0: 1.0,
        1: 2.0,
        2: 3.0,
        3: 4.0,
    }
    training_pattern = (-1.0, 0.5, 1.5, -0.5)
    evaluation_pattern = tuple(
        2.0 * value
        for value in training_pattern
    )

    returns: list[float] = []

    for position, timestamp in enumerate(timestamps):
        slot = timestamp.hour // 6
        day_position = (position // 4) % 4
        pattern = (
            training_pattern
            if timestamp < split_timestamp
            else evaluation_pattern
        )
        returns.append(
            0.001
            * slot_scales[slot]
            * pattern[day_position]
        )

    return (
        pd.DataFrame(
            {
                "timestamp": timestamps,
                "log_return": returns,
            }
        ),
        split_timestamp,
    )


def _build_diagnostics() -> tuple[
    IntradaySeasonalityDiagnostics,
    pd.DataFrame,
    IntradaySeasonalityProfile,
    pd.Timestamp,
]:
    """Προσαρμόζει training profile και επιστρέφει diagnostics."""

    frame, split_timestamp = _build_train_test_frame()
    calculator = IntradayVolatilitySeasonalityCalculator()
    evaluator = IntradayVolatilitySeasonalityEvaluator()

    profile = calculator.fit_profile(
        frame,
        slot_minutes=360,
        fit_before=split_timestamp,
    )

    diagnostics = evaluator.evaluate(
        frame,
        profile=profile,
        evaluation_start=split_timestamp,
    )

    return diagnostics, frame, profile, split_timestamp


def test_evaluator_recovers_stable_train_test_slot_ranking() -> None:
    """Ίδιο profile με διπλάσια test κλίμακα πρέπει να έχει correlation 1."""

    diagnostics, _, _, _ = _build_diagnostics()

    assert diagnostics.pearson_correlation == pytest.approx(1.0)
    assert diagnostics.spearman_correlation == pytest.approx(1.0)
    assert diagnostics.training_max_min_ratio == pytest.approx(4.0)
    assert diagnostics.evaluation_max_min_ratio == pytest.approx(4.0)
    assert diagnostics.evaluation_observed_slots == 4
    assert diagnostics.missing_evaluation_slots == ()
    assert diagnostics.slot_coverage_ratio == pytest.approx(1.0)

    # Οι training factors αφαιρούν ακριβώς τη σχετική slot κλίμακα.
    assert diagnostics.adjusted_evaluation_max_min_ratio == pytest.approx(
        1.0
    )


def test_evaluator_reports_counts_times_and_ranks() -> None:
    """Ο slot πίνακας πρέπει να είναι πλήρης και αναγνώσιμος."""

    diagnostics, _, _, _ = _build_diagnostics()
    table = diagnostics.slot_table.set_index("time")

    assert set(table.index) == {
        "00:00",
        "06:00",
        "12:00",
        "18:00",
    }
    assert set(table["evaluation_observations"]) == {4}
    assert table.loc["18:00", "training_rank"] == 1
    assert table.loc["18:00", "evaluation_rank"] == 1
    assert (table["rank_change"] == 0).all()


def test_select_extreme_slots_uses_requested_period_and_direction() -> None:
    """Το public selection API πρέπει να διατηρεί τη σωστή κατάταξη."""

    diagnostics, _, _, _ = _build_diagnostics()

    highest = diagnostics.select_extreme_slots(
        top_n=2,
        period="evaluation",
        direction="highest",
    )
    lowest = diagnostics.select_extreme_slots(
        top_n=1,
        period="training",
        direction="lowest",
    )

    assert highest["time"].tolist() == ["18:00", "12:00"]
    assert lowest["time"].tolist() == ["00:00"]


def test_summary_record_keeps_cross_asset_metrics() -> None:
    """Το summary record πρέπει να είναι έτοιμο για cross-asset DataFrame."""

    diagnostics, _, _, split_timestamp = _build_diagnostics()
    record = diagnostics.to_summary_record(asset="SYNTHETIC")

    assert record["asset"] == "SYNTHETIC"
    assert record["evaluation_start"] == split_timestamp
    assert record["evaluation_observations"] == 16
    assert record["observed_slots"] == 4
    assert record["evaluation_observed_slots"] == 4
    assert record["missing_evaluation_slots"] == ()
    assert record["slot_coverage_ratio"] == pytest.approx(1.0)
    assert np.isfinite(record["pearson_correlation"])


def test_evaluator_reports_missing_evaluation_slot_without_failing() -> None:
    """Training slot χωρίς test returns πρέπει να δηλώνεται ως coverage gap."""

    frame, split_timestamp = _build_train_test_frame()
    calculator = IntradayVolatilitySeasonalityCalculator()
    evaluator = IntradayVolatilitySeasonalityEvaluator()

    profile = calculator.fit_profile(
        frame,
        slot_minutes=360,
        fit_before=split_timestamp,
    )

    incomplete_frame = frame.copy()
    missing_slot_mask = (
        (incomplete_frame["timestamp"] >= split_timestamp)
        & (incomplete_frame["timestamp"].dt.hour == 18)
    )
    incomplete_frame.loc[
        missing_slot_mask,
        "log_return",
    ] = np.nan

    diagnostics = evaluator.evaluate(
        incomplete_frame,
        profile=profile,
        evaluation_start=split_timestamp,
    )
    slot_table = diagnostics.slot_table.set_index("time")

    assert diagnostics.evaluation_observed_slots == 3
    assert diagnostics.missing_evaluation_slots == (3,)
    assert diagnostics.slot_coverage_ratio == pytest.approx(0.75)
    assert slot_table.loc["18:00", "evaluation_observations"] == 0
    assert pd.isna(
        slot_table.loc["18:00", "evaluation_slot_volatility"]
    )
    assert pd.isna(slot_table.loc["18:00", "evaluation_rank"])

    evaluation_slots = diagnostics.select_extreme_slots(
        top_n=10,
        period="evaluation",
        direction="lowest",
    )

    assert len(evaluation_slots) == 3
    assert "18:00" not in evaluation_slots["time"].tolist()


def test_evaluator_rejects_profile_from_different_boundary() -> None:
    """Profile άλλου cutoff δεν πρέπει να παρουσιαστεί ως OOS evidence."""

    _, frame, profile, split_timestamp = _build_diagnostics()
    evaluator = IntradayVolatilitySeasonalityEvaluator()

    with pytest.raises(
        ValueError,
        match="fit_before",
    ):
        evaluator.evaluate(
            frame,
            profile=profile,
            evaluation_start=(
                split_timestamp
                + pd.Timedelta(hours=6)
            ),
        )


@pytest.mark.parametrize(
    "kwargs, expected_exception",
    [
        ({"top_n": 0}, ValueError),
        ({"top_n": True}, TypeError),
        ({"period": "future"}, ValueError),
        ({"direction": "middle"}, ValueError),
    ],
)
def test_select_extreme_slots_rejects_invalid_configuration(
    kwargs: dict[str, object],
    expected_exception: type[Exception],
) -> None:
    """Οι ranking ρυθμίσεις πρέπει να είναι ρητές και έγκυρες."""

    diagnostics, _, _, _ = _build_diagnostics()

    with pytest.raises(expected_exception):
        diagnostics.select_extreme_slots(**kwargs)
