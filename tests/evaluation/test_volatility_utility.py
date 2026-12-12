"""Έλεγχοι calibration και normalized risk-targeting χρησιμότητας."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    assess_calibration_monotonicity,
    build_forecast_ledger,
    compare_normalized_risk_targeting_hac,
    evaluate_non_overlapping_risk_targeting,
    summarize_calibration_by_quantile,
)


def _build_utility_ledger() -> pd.DataFrame:
    """Δημιουργεί forecast paths με γνωστή calibration κατάταξη."""

    index = pd.date_range(
        "2025-01-01",
        periods=12,
        freq="30min",
        tz="UTC",
        name="timestamp",
    )

    realized = np.linspace(
        0.010,
        0.032,
        num=len(index),
    )

    wide = pd.DataFrame(
        {
            "evaluation_month": "2025-01",
            "fold_start": index[0],
            "target_end_timestamp": (
                index
                + pd.Timedelta(hours=24)
            ),
            "realized_raw_volatility": realized,
            # Σταθερή μικρή υπερπρόβλεψη: καλό και μονοτονικό candidate.
            "HAR": realized * 1.05,
            # Διαφορετικό αλλά επίσης πληροφοριακό candidate.
            "GARCH_student_t": realized * 0.92 + 0.002,
            # Απλό σταθερό benchmark χωρίς διάκριση καθεστώτων.
            "rolling_240": np.full(
                len(index),
                0.021,
            ),
        },
        index=index,
    )

    return build_forecast_ledger(
        wide,
        asset="EURUSD",
        forecast_horizon=2,
        specification_id="utility_test_v1",
        model_columns=(
            "HAR",
            "GARCH_student_t",
            "rolling_240",
        ),
    )


def test_calibration_summary_detects_monotonic_har_bins() -> None:
    """Υψηλότερα HAR bins πρέπει να έχουν υψηλότερο realized επίπεδο."""

    ledger = _build_utility_ledger()

    calibration = summarize_calibration_by_quantile(
        ledger,
        n_bins=3,
    )
    monotonicity = assess_calibration_monotonicity(
        calibration
    ).set_index("model")

    assert len(
        calibration.loc[
            calibration["model"] == "HAR"
        ]
    ) == 3
    assert bool(
        monotonicity.loc[
            "HAR",
            "mean_realized_monotonic",
        ]
    )
    assert bool(
        monotonicity.loc[
            "HAR",
            "median_realized_monotonic",
        ]
    )


def test_non_overlapping_risk_targeting_evaluates_every_phase() -> None:
    """Για stride 2 πρέπει να αξιολογούνται και οι δύο αρχικές φάσεις."""

    ledger = _build_utility_ledger()

    phase_results = evaluate_non_overlapping_risk_targeting(
        ledger,
        decision_stride=2,
        breach_ratio=1.25,
        severe_breach_ratio=1.50,
    )

    har_results = phase_results.loc[
        phase_results["model"] == "HAR"
    ]

    assert set(har_results["phase"]) == {0, 1}
    assert set(har_results["observations"]) == {6}
    assert (
        har_results["mean_absolute_target_error"]
        < 0.05
    ).all()


def test_non_overlapping_risk_targeting_rejects_wrong_stride() -> None:
    """Δεν πρέπει να ονομάζεται non-overlapping ένα stride άλλου μήκους."""

    ledger = _build_utility_ledger()

    with pytest.raises(
        ValueError,
        match="decision_stride",
    ):
        evaluate_non_overlapping_risk_targeting(
            ledger,
            decision_stride=3,
        )


def test_hac_risk_comparison_preserves_candidate_minus_benchmark_sign() -> None:
    """Αρνητική διαφορά πρέπει να ευνοεί το καλύτερο HAR candidate."""

    ledger = _build_utility_ledger()

    comparison = compare_normalized_risk_targeting_hac(
        ledger,
        benchmark_model="rolling_240",
        candidate_models=(
            "HAR",
            "GARCH_student_t",
        ),
        maxlags=1,
    ).set_index("candidate_model")

    assert (
        comparison.loc[
            "HAR",
            "mean_risk_loss_difference",
        ]
        < 0
    )
    assert comparison.loc[
        "HAR",
        "n_observations",
    ] == 12
