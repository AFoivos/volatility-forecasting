"""
Έλεγχοι για τα leakage-safe conditional price-move εργαλεία.

Οι βασικές χρονικές συμβάσεις είναι:

1. Οι future targets ξεκινούν αυστηρά μετά το current timestamp.
2. Τα expanding forecast thresholds δεν βλέπουν το current forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    build_price_move_targets,
    classify_expanding_direction_target,
    classify_expanding_forecast_state,
)


def _build_return_frame() -> pd.DataFrame:
    """Δημιουργεί μικρό timezone-aware return frame με ένα gap."""

    timestamps = pd.to_datetime(
        [
            "2026-01-01 00:00:00+00:00",
            "2026-01-01 00:30:00+00:00",
            "2026-01-01 01:00:00+00:00",
            "2026-01-01 02:00:00+00:00",
            "2026-01-01 02:30:00+00:00",
            "2026-01-01 03:00:00+00:00",
            "2026-01-01 03:30:00+00:00",
        ],
        utc=True,
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            # Το NaN στο 02:00 αποκλείει το across-gap transition.
            "log_return": [
                np.nan,
                0.01,
                -0.02,
                np.nan,
                0.03,
                -0.01,
                0.02,
            ],
        }
    )


def test_build_price_move_targets_uses_strictly_future_returns() -> None:
    """Ο future στόχος δεν πρέπει να περιλαμβάνει το current return."""

    result = build_price_move_targets(
        _build_return_frame(),
        horizons=(1, 2),
    )

    first = result.iloc[0]

    assert first["past_return_1"] == pytest.approx(0.01)
    assert first["future_return_1"] == pytest.approx(-0.02)

    # Ο δεύτερος future valid return είναι 0.03 στο 02:30.
    # Το invalid return στο 02:00 δεν καταναλώνει horizon position.
    assert first["future_return_2"] == pytest.approx(0.01)
    assert first["future_end_timestamp_2"] == pd.Timestamp(
        "2026-01-01 02:30:00+00:00"
    )


def test_build_price_move_targets_calculates_path_excursions() -> None:
    """Οι cumulative ανοδικές/καθοδικές διαδρομές είναι σωστές."""

    result = build_price_move_targets(
        _build_return_frame(),
        horizons=(2,),
    )

    first = result.iloc[0]

    # Future cumulative path: -0.02 και μετά 0.01.
    assert first["future_max_up_move_2"] == pytest.approx(0.01)
    assert first["future_max_down_move_2"] == pytest.approx(0.02)
    assert first["future_direction_2"] == pytest.approx(1.0)


def test_build_price_move_targets_keeps_incomplete_tail_missing() -> None:
    """Οι τελευταίες rows δεν πρέπει να πάρουν partial future target."""

    result = build_price_move_targets(
        _build_return_frame(),
        horizons=(2,),
    )

    assert result["future_return_2"].tail(2).isna().all()
    assert result["future_end_timestamp_2"].tail(2).isna().all()


def test_classify_expanding_state_excludes_current_forecast() -> None:
    """Το current ακραίο forecast δεν αλλάζει το δικό του threshold."""

    forecast = pd.Series(
        [1.0, 2.0, 3.0, 100.0],
        index=pd.date_range(
            "2026-01-01",
            periods=4,
            freq="30min",
            tz="UTC",
        ),
        name="HAR",
    )

    result = classify_expanding_forecast_state(
        forecast,
        lower_quantile=0.25,
        upper_quantile=0.75,
        min_history=3,
    )

    last = result.iloc[-1]

    # Το upper threshold προκύπτει μόνο από [1, 2, 3].
    assert last["upper_threshold"] == pytest.approx(2.5)
    assert last["state"] == "high"


def test_classify_expanding_state_preserves_warmup_as_missing() -> None:
    """Πριν συμπληρωθεί το history δεν επιτρέπεται classification."""

    forecast = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=pd.date_range(
            "2026-01-01",
            periods=4,
            freq="30min",
            tz="UTC",
        ),
    )

    result = classify_expanding_forecast_state(
        forecast,
        min_history=3,
    )

    assert result["state"].iloc[:3].isna().all()
    assert result["state"].iloc[3] == "high"


@pytest.mark.parametrize(
    "invalid_horizons, expected_exception",
    [
        ((), ValueError),
        ((0,), ValueError),
        ((1, 1), ValueError),
        ((True,), TypeError),
        ((1.5,), TypeError),
    ],
)
def test_build_price_move_targets_rejects_invalid_horizons(
    invalid_horizons: tuple[object, ...],
    expected_exception: type[Exception],
) -> None:
    """Τα horizons πρέπει να είναι θετικοί, μοναδικοί ακέραιοι."""

    with pytest.raises(expected_exception):
        build_price_move_targets(
            _build_return_frame(),
            horizons=invalid_horizons,
        )


def test_classify_expanding_state_rejects_invalid_quantiles() -> None:
    """Τα quantile thresholds πρέπει να έχουν αυστηρά σωστή σειρά."""

    forecast = pd.Series(
        [1.0, 2.0, 3.0],
        index=pd.date_range(
            "2026-01-01",
            periods=3,
            freq="30min",
            tz="UTC",
        ),
    )

    with pytest.raises(ValueError, match="quantiles"):
        classify_expanding_forecast_state(
            forecast,
            lower_quantile=0.80,
            upper_quantile=0.20,
            min_history=2,
        )


def _build_direction_target_frame() -> pd.DataFrame:
    """Δημιουργεί overlapping targets με explicit completion times."""

    timestamp = pd.date_range(
        "2026-01-01 00:00:00",
        periods=7,
        freq="30min",
        tz="UTC",
    )

    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "future_return_2": [
                0.01,
                -0.02,
                0.03,
                -0.04,
                0.05,
                np.nan,
                np.nan,
            ],
            "future_end_timestamp_2": [
                timestamp[2],
                timestamp[3],
                timestamp[4],
                timestamp[5],
                timestamp[6],
                pd.NaT,
                pd.NaT,
            ],
        }
    )


def test_direction_target_uses_only_already_completed_outcomes() -> None:
    """Το threshold στο t δεν πρέπει να βλέπει incomplete targets."""

    result = classify_expanding_direction_target(
        _build_direction_target_frame(),
        timestamp_column="timestamp",
        future_return_column="future_return_2",
        future_end_timestamp_column="future_end_timestamp_2",
        magnitude_quantile=0.50,
        min_history=2,
    )

    # Στο timestamp[3] έχουν ολοκληρωθεί μόνο τα πρώτα δύο targets:
    # |0.01| και |−0.02|. Το median threshold είναι 0.015.
    assert result.loc[3, "magnitude_threshold"] == pytest.approx(0.015)
    assert result.loc[3, "direction_label"] == "sell"

    # Στο timestamp[2] έχει ολοκληρωθεί μόνο ένα target, άρα warm-up.
    assert pd.isna(result.loc[2, "magnitude_threshold"])
    assert pd.isna(result.loc[2, "direction_label"])


def test_direction_target_preserves_incomplete_tail_as_missing() -> None:
    """Το incomplete future tail δεν πρέπει να βαφτίζεται HOLD."""

    result = classify_expanding_direction_target(
        _build_direction_target_frame(),
        timestamp_column="timestamp",
        future_return_column="future_return_2",
        future_end_timestamp_column="future_end_timestamp_2",
        magnitude_quantile=0.50,
        min_history=2,
    )

    assert result["direction_label"].tail(2).isna().all()


@pytest.mark.parametrize(
    "quantile, min_history, expected_exception",
    [
        (0.0, 2, ValueError),
        (1.0, 2, ValueError),
        (True, 2, TypeError),
        (0.7, 1, ValueError),
        (0.7, True, TypeError),
    ],
)
def test_direction_target_rejects_invalid_configuration(
    quantile: object,
    min_history: object,
    expected_exception: type[Exception],
) -> None:
    """Τα threshold parameters πρέπει να είναι αυστηρά έγκυρα."""

    with pytest.raises(expected_exception):
        classify_expanding_direction_target(
            _build_direction_target_frame(),
            timestamp_column="timestamp",
            future_return_column="future_return_2",
            future_end_timestamp_column="future_end_timestamp_2",
            magnitude_quantile=quantile,
            min_history=min_history,
        )
