"""Έλεγχοι για το παραμετρικό signed efficiency ratio."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    CANONICAL_RETURN_COLUMNS,
    FeaturePipeline,
    SignedEfficiencyRatioCalculator,
    get_canonical_return_column,
)


def _build_return_frame(
    returns: list[float],
) -> pd.DataFrame:
    """Δημιουργεί deterministic return frame για unit tests."""

    return pd.DataFrame(
        {
            "timestamp": pd.date_range(
                "2026-01-01",
                periods=len(returns),
                freq="30min",
                tz="UTC",
            ),
            "log_return": pd.Series(
                returns,
                dtype=float,
            ),
        }
    )


def _build_ohlc_frame(
    *,
    periods: int,
    frequency: str,
) -> pd.DataFrame:
    """Δημιουργεί ανοδικό OHLC frame για pipeline tests."""

    timestamps = pd.date_range(
        "2026-01-01",
        periods=periods,
        freq=frequency,
        tz="UTC",
    )
    base_price = pd.Series(
        np.arange(periods, dtype=float),
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0 + base_price,
            "high": 101.0 + base_price,
            "low": 99.0 + base_price,
            "close": 100.5 + base_price,
        }
    )


def test_return_types_have_fixed_canonical_column_names() -> None:
    """Τα logical return types πρέπει να έχουν σταθερά names."""

    assert CANONICAL_RETURN_COLUMNS == {
        "simple": "simple_return",
        "log": "log_return",
    }
    assert get_canonical_return_column("simple") == "simple_return"
    assert get_canonical_return_column("log") == "log_return"


def test_signed_efficiency_ratio_matches_manual_formula() -> None:
    """Πολλαπλά periods πρέπει να αναπαράγονται χειροκίνητα."""

    frame = _build_return_frame(
        [
            np.nan,
            0.01,
            0.02,
            -0.01,
            0.00,
            0.03,
        ]
    )
    original = frame.copy(deep=True)

    result = (
        SignedEfficiencyRatioCalculator()
        .add_signed_efficiency_ratio(
            frame,
            return_type="log",
            outputs=[
                {
                    "period": 2,
                    "col": "ser_2",
                },
                {
                    "period": 3,
                    "col": "ser_3",
                },
            ],
        )
    )

    assert result.loc[2, "ser_2"] == pytest.approx(
        (0.01 + 0.02) / (0.01 + 0.02)
    )
    assert result.loc[3, "ser_3"] == pytest.approx(
        (0.01 + 0.02 - 0.01)
        / (0.01 + 0.02 + 0.01)
    )

    pd.testing.assert_frame_equal(frame, original)
    assert "ser_2" not in frame.columns
    assert "ser_3" not in frame.columns


def test_signed_efficiency_ratio_preserves_direction() -> None:
    """Συνεπής άνοδος/πτώση πρέπει να δίνει +1/-1."""

    frame = _build_return_frame(
        [
            0.02,
            0.01,
            0.03,
            -0.02,
            -0.01,
            -0.03,
        ]
    )

    result = (
        SignedEfficiencyRatioCalculator()
        .add_signed_efficiency_ratio(
            frame,
            return_type="log",
            outputs=[
                {
                    "period": 3,
                    "col": "ser_3",
                },
            ],
        )
    )

    assert result.loc[2, "ser_3"] == pytest.approx(1.0)
    assert result.loc[5, "ser_3"] == pytest.approx(-1.0)


def test_zero_window_is_neutral_and_gap_resets_history() -> None:
    """Zero window παίρνει 0, ενώ gap ακυρώνει το rolling history."""

    frame = _build_return_frame(
        [
            np.nan,
            0.00,
            0.00,
            0.00,
            0.10,
            np.nan,
            0.10,
            0.10,
            0.10,
        ]
    )

    result = (
        SignedEfficiencyRatioCalculator()
        .add_signed_efficiency_ratio(
            frame,
            return_type="log",
            outputs=[
                {
                    "period": 3,
                    "col": "ser_3",
                },
            ],
        )
    )

    assert pd.isna(result.loc[2, "ser_3"])
    assert result.loc[3, "ser_3"] == pytest.approx(0.0)
    assert result.loc[4, "ser_3"] == pytest.approx(1.0)

    assert pd.isna(result.loc[5, "ser_3"])
    assert pd.isna(result.loc[6, "ser_3"])
    assert pd.isna(result.loc[7, "ser_3"])
    assert result.loc[8, "ser_3"] == pytest.approx(1.0)


def test_registered_default_runs_through_feature_pipeline() -> None:
    """Το registry default πρέπει να εκτελείται χωρίς override."""

    source = _build_ohlc_frame(
        periods=20,
        frequency="30min",
    )

    result = FeaturePipeline(
        features={
            "signed_efficiency_ratio": {},
        },
    ).run(
        source,
        source_frequency="30min",
    )

    assert "signed_efficiency_ratio_12" in result.columns
    assert result.loc[
        12,
        "signed_efficiency_ratio_12",
    ] == pytest.approx(1.0)


def test_pipeline_calculates_missing_simple_return_dependency() -> None:
    """Το simple return πρέπει να δημιουργείται μόνο όταν λείπει."""

    source = _build_ohlc_frame(
        periods=8,
        frequency="30min",
    )

    result = FeaturePipeline(
        features={
            "signed_efficiency_ratio": {
                "instances": [
                    {
                        "return_type": "simple",
                        "timeframe": None,
                        "outputs": [
                            {
                                "period": 2,
                                "col": "simple_ser_2",
                            },
                        ],
                    },
                ],
            },
        },
    ).run(
        source,
        source_frequency="30min",
    )

    expected_simple_return = source["close"].pct_change()

    pd.testing.assert_series_equal(
        result["simple_return"],
        expected_simple_return,
        check_names=False,
    )
    assert "log_return" not in result.columns
    assert result.loc[2, "simple_ser_2"] == pytest.approx(1.0)


def test_pipeline_reuses_existing_canonical_return_dependency() -> None:
    """Υπάρχουσα canonical return δεν πρέπει να επανυπολογίζεται."""

    source = _build_return_frame(
        [
            np.nan,
            0.01,
            0.02,
            -0.01,
        ]
    )

    result = FeaturePipeline(
        features={
            "signed_efficiency_ratio": {
                "instances": [
                    {
                        "return_type": "log",
                        "timeframe": None,
                        "outputs": [
                            {
                                "period": 2,
                                "col": "log_ser_2",
                            },
                        ],
                    },
                ],
            },
        },
    ).run(
        source,
        source_frequency="30min",
    )

    pd.testing.assert_series_equal(
        result["log_return"],
        source["log_return"],
    )
    assert result.loc[2, "log_ser_2"] == pytest.approx(1.0)


def test_runtime_dict_controls_periods_and_timeframe() -> None:
    """Periods και timeframe πρέπει να έρχονται από το runtime dict."""

    source = _build_ohlc_frame(
        periods=120,
        frequency="1min",
    )

    result = FeaturePipeline(
        features={
            "signed_efficiency_ratio": {
                "instances": [
                    {
                        "return_type": "log",
                        "timeframe": 30,
                        "outputs": [
                            {
                                "period": 2,
                                "col": "ser_30m_2",
                            },
                            {
                                "period": 3,
                                "col": "ser_30m_3",
                            },
                        ],
                    },
                ],
            },
        },
    ).run_with_context(
        source,
        source_frequency="1min",
    )

    assert set(result.feature_frames) == {"30min"}
    assert result.generated_columns_by_timeframe["30min"] == (
        "ser_30m_2",
        "ser_30m_3",
    )

    feature_frame = result.feature_frames["30min"]

    assert feature_frame.loc[
        2,
        "ser_30m_2",
    ] == pytest.approx(1.0)
    assert feature_frame.loc[
        3,
        "ser_30m_3",
    ] == pytest.approx(1.0)

    assert {
        "ser_30m_2",
        "ser_30m_3",
    }.issubset(result.output_frame.columns)


@pytest.mark.parametrize(
    ("output", "expected_exception"),
    [
        (
            {
                "period": 0,
                "col": "ser",
            },
            ValueError,
        ),
        (
            {
                "period": -1,
                "col": "ser",
            },
            ValueError,
        ),
        (
            {
                "period": True,
                "col": "ser",
            },
            TypeError,
        ),
        (
            {
                "period": 2.5,
                "col": "ser",
            },
            TypeError,
        ),
        (
            {
                "period": 2,
                "col": "",
            },
            ValueError,
        ),
    ],
)
def test_signed_efficiency_ratio_rejects_invalid_outputs(
    output: dict[str, object],
    expected_exception: type[Exception],
) -> None:
    """Invalid periods και column names πρέπει να απορρίπτονται."""

    with pytest.raises(expected_exception):
        (
            SignedEfficiencyRatioCalculator()
            .add_signed_efficiency_ratio(
                _build_return_frame(
                    [
                        0.01,
                        0.02,
                        0.03,
                    ]
                ),
                return_type="log",
                outputs=[output],
            )
        )


def test_duplicate_output_columns_are_rejected() -> None:
    """Δύο outputs δεν επιτρέπεται να γράψουν στην ίδια στήλη."""

    with pytest.raises(ValueError, match="περισσότερες από μία"):
        (
            SignedEfficiencyRatioCalculator()
            .add_signed_efficiency_ratio(
                _build_return_frame(
                    [
                        0.01,
                        0.02,
                        0.03,
                    ]
                ),
                return_type="log",
                outputs=[
                    {
                        "period": 2,
                        "col": "duplicate_ser",
                    },
                    {
                        "period": 3,
                        "col": "duplicate_ser",
                    },
                ],
            )
        )


@pytest.mark.parametrize(
    "invalid_value",
    [
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_return_values_are_rejected(
    invalid_value: float,
) -> None:
    """Infinite return values δεν πρέπει να παράγουν silent output."""

    frame = _build_return_frame(
        [
            0.01,
            invalid_value,
            0.03,
        ]
    )

    with pytest.raises(ValueError, match="μη πεπερασμένες"):
        (
            SignedEfficiencyRatioCalculator()
            .add_signed_efficiency_ratio(
                frame,
                return_type="log",
                outputs=[
                    {
                        "period": 2,
                        "col": "ser_2",
                    },
                ],
            )
        )


@pytest.mark.parametrize(
    ("return_type", "expected_exception"),
    [
        (None, TypeError),
        (True, TypeError),
        ("arithmetic", ValueError),
        ("LOG", ValueError),
    ],
)
def test_invalid_return_types_are_rejected(
    return_type: object,
    expected_exception: type[Exception],
) -> None:
    """Μόνο οι logical επιλογές simple/log είναι αποδεκτές."""

    with pytest.raises(expected_exception):
        SignedEfficiencyRatioCalculator().add_signed_efficiency_ratio(
            _build_return_frame(
                [
                    0.01,
                    0.02,
                    0.03,
                ]
            ),
            return_type=return_type,
            outputs=[
                {
                    "period": 2,
                    "col": "ser_2",
                },
            ],
        )
