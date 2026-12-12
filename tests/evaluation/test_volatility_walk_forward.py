"""Χρονικά contract tests για το frozen H1 walk-forward experiment.

Τα synthetic δεδομένα ελέγχουν availability και ευθυγράμμιση. Δεν
υποκαθιστούν εκτέλεση στα πραγματικά H1 CSV ή έλεγχο αριθμητικής
σύγκλισης του Student-t GARCH.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.volatility_walk_forward import (
    VolatilityForecastSpec,
    _add_volatility_columns,
    _build_evaluation_calendar,
    _select_training_rows,
)


def _specification() -> VolatilityForecastSpec:
    """Μικρή σταθερή προδιαγραφή μόνο για synthetic contract tests."""

    return VolatilityForecastSpec(
        specification_id="test_h1_h3",
        short_window=3,
        medium_window=5,
        long_window=8,
        forecast_horizon=3,
        initial_train_fraction=0.80,
        garch_return_scale=1000.0,
    )


def _valid_returns(rows: int = 100) -> pd.DataFrame:
    """Δημιουργεί τακτική UTC ακολουθία έγκυρων returns."""

    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2024-01-01",
                periods=rows,
                freq="1h",
                tz="UTC",
            ),
            "log_return": np.arange(1, rows + 1, dtype=float) / 100,
            "adjusted_log_return": np.arange(1, rows + 1, dtype=float) / 50,
        }
    )


def test_calendar_uses_fixed_80_percent_split_and_future_endpoint() -> None:
    """Το H-step endpoint είναι ακριβώς H valid returns μετά το origin."""

    returns = _valid_returns()
    calendar = _build_evaluation_calendar(
        returns["timestamp"],
        _specification(),
    )

    assert len(calendar) == 17
    assert calendar["timestamp"].iloc[0] == returns["timestamp"].iloc[80]
    assert calendar["target_end_timestamp"].iloc[0] == returns["timestamp"].iloc[83]
    assert calendar["timestamp"].iloc[-1] == returns["timestamp"].iloc[96]
    assert calendar["target_end_timestamp"].iloc[-1] == returns["timestamp"].iloc[99]


def test_trailing_predictor_and_future_target_use_disjoint_returns() -> None:
    """Στο origin t ο predictor τελειώνει στο t, ο στόχος αρχίζει στο t+1."""

    returns = _valid_returns(20)
    model_data = _add_volatility_columns(returns, _specification())
    origin = 8

    expected_predictor = returns["adjusted_log_return"].iloc[6:9].std(ddof=1)
    expected_target = returns["log_return"].iloc[9:12].std(ddof=1)

    assert model_data.loc[origin, "vol_short_3"] == pytest.approx(expected_predictor)
    assert model_data.loc[origin, "target_raw_future_volatility"] == pytest.approx(
        expected_target
    )
    assert model_data.loc[origin, "target_end_timestamp"] == returns.loc[11, "timestamp"]


def test_training_excludes_targets_reaching_refit_boundary() -> None:
    """Ένα παλιότερο origin δεν αρκεί αν ο στόχος του λήγει στο OOS fold."""

    returns = _valid_returns(30)
    model_data = _add_volatility_columns(returns, _specification())
    fold_start = returns.loc[12, "timestamp"]
    training = _select_training_rows(
        model_data,
        fold_start=fold_start,
        feature_columns=("vol_short_3", "vol_medium_5", "vol_long_8"),
    )

    assert training["timestamp"].max() == returns.loc[8, "timestamp"]
    assert training["target_end_timestamp"].max() == returns.loc[11, "timestamp"]
    assert (training["target_end_timestamp"] < fold_start).all()


def test_invalid_specification_fails_before_modeling() -> None:
    """Απαγορεύονται μη αυξανόμενα windows και horizon μικρότερο του 2."""

    with pytest.raises(ValueError, match="short < medium < long"):
        VolatilityForecastSpec(
            specification_id="bad_windows",
            short_window=5,
            medium_window=3,
            long_window=8,
            forecast_horizon=3,
            initial_train_fraction=0.80,
            garch_return_scale=1000.0,
        )

    with pytest.raises(ValueError, match="at least 2"):
        VolatilityForecastSpec(
            specification_id="bad_horizon",
            short_window=3,
            medium_window=5,
            long_window=8,
            forecast_horizon=1,
            initial_train_fraction=0.80,
            garch_return_scale=1000.0,
        )
