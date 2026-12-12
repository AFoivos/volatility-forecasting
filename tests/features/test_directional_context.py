"""Έλεγχοι για τα leakage-safe directional-context features."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    DirectionalContextCalculator,
    FeaturePipeline,
)


def _build_directional_frame() -> pd.DataFrame:
    """Δημιουργεί μικρό deterministic OHLC/return frame."""

    close = pd.Series([100.0, 102.0, 101.0, 104.0, 103.0, 106.0])
    log_return = np.log(close / close.shift(1))

    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=len(close),
                freq="30min",
                tz="UTC",
            ),
            "open": [100.0, 100.5, 102.5, 101.0, 104.5, 103.0],
            "high": [101.0, 103.0, 103.0, 105.0, 105.0, 107.0],
            "low": [99.0, 100.0, 100.0, 100.5, 102.0, 102.5],
            "close": close,
            "log_return": log_return,
        }
    )


def test_directional_context_matches_manual_formulas() -> None:
    """Οι βασικοί directional τύποι πρέπει να αναπαράγονται ακριβώς."""

    frame = _build_directional_frame()
    result = DirectionalContextCalculator().add_directional_context(
        frame,
        return_column="log_return",
        open_column="open",
        high_column="high",
        low_column="low",
        close_column="close",
        outputs=[
            {
                "kind": "rolling_return",
                "period": 2,
                "col": "return_2",
            },
            {
                "kind": "candle_body_fraction",
                "col": "body_fraction",
            },
            {
                "kind": "close_location_value",
                "col": "close_location",
            },
            {
                "kind": "prior_range_position",
                "period": 2,
                "col": "prior_position",
            },
        ],
    )

    expected_return_2 = (
        frame["log_return"].iloc[1]
        + frame["log_return"].iloc[2]
    )
    assert result.loc[2, "return_2"] == pytest.approx(expected_return_2)
    assert result.loc[1, "body_fraction"] == pytest.approx(
        (102.0 - 100.5) / 100.5
    )
    assert result.loc[1, "close_location"] == pytest.approx(
        (2.0 * 102.0 - 103.0 - 100.0) / (103.0 - 100.0)
    )

    # Στη γραμμή 2 το prior range χρησιμοποιεί μόνο τις γραμμές 0 και 1.
    expected_prior_position = (
        2.0 * (101.0 - 99.0) / (103.0 - 99.0) - 1.0
    )
    assert result.loc[2, "prior_position"] == pytest.approx(
        expected_prior_position
    )


def test_prior_range_position_excludes_current_high_and_low() -> None:
    """Το current candle δεν επιτρέπεται να ορίζει το prior range."""

    frame = _build_directional_frame()
    frame.loc[2, "high"] = 1000.0
    frame.loc[2, "low"] = 1.0

    result = DirectionalContextCalculator().add_directional_context(
        frame,
        return_column="log_return",
        open_column="open",
        high_column="high",
        low_column="low",
        close_column="close",
        outputs=[
            {
                "kind": "prior_range_position",
                "period": 2,
                "col": "prior_position",
            },
        ],
    )

    expected = 2.0 * (101.0 - 99.0) / (103.0 - 99.0) - 1.0
    assert result.loc[2, "prior_position"] == pytest.approx(expected)


def test_zero_range_close_location_is_neutral() -> None:
    """Candle χωρίς range παίρνει ουδέτερο close-location value."""

    frame = _build_directional_frame()
    frame.loc[0, ["open", "high", "low", "close"]] = 100.0

    result = DirectionalContextCalculator().add_directional_context(
        frame,
        return_column="log_return",
        open_column="open",
        high_column="high",
        low_column="low",
        close_column="close",
        outputs=[
            {
                "kind": "close_location_value",
                "col": "close_location",
            },
        ],
    )

    assert result.loc[0, "close_location"] == pytest.approx(0.0)


def test_directional_context_default_runs_through_feature_pipeline() -> None:
    """Το registered default πρέπει να εκτελείται από το pipeline."""

    frame = _build_directional_frame()
    result = FeaturePipeline(
        features={
            "directional_context": {},
        },
    ).run(
        frame.drop(columns="log_return"),
        source_frequency="30min",
    )

    expected_columns = {
        "directional_return_1",
        "directional_return_4",
        "candle_body_fraction",
        "close_location_value",
        "prior_range_position_12",
    }
    assert expected_columns.issubset(result.columns)


@pytest.mark.parametrize(
    "output",
    [
        {"kind": "unknown", "col": "x"},
        {"kind": "rolling_return", "period": 0, "col": "x"},
        {"kind": "rolling_return", "period": True, "col": "x"},
    ],
)
def test_directional_context_rejects_invalid_outputs(
    output: dict[str, object],
) -> None:
    """Τα unknown kinds και invalid periods πρέπει να απορρίπτονται."""

    with pytest.raises((TypeError, ValueError)):
        DirectionalContextCalculator().add_directional_context(
            _build_directional_frame(),
            return_column="log_return",
            open_column="open",
            high_column="high",
            low_column="low",
            close_column="close",
            outputs=[output],
        )
