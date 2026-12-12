"""
Tests for volatility forecast evaluation metrics.

This module verifies the numerical behavior and input-validation contract
of ``src.evaluation.metrics``.

The tests deliberately use small deterministic examples so that the
expected results can be derived manually.

Testing scope
-------------
These tests verify:

1. Observation-level QLIKE calculation.
2. Aggregate MAE / RMSE / correlation / QLIKE metrics.
3. Exact index-alignment requirements.
4. Rejection of invalid volatility values.

The tests do NOT verify:

- HAR or GARCH fitting,
- walk-forward construction,
- seasonality adjustment,
- forecast reconstruction,
- HAC statistical inference.

Those belong to separate architectural layers.
"""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    evaluate_volatility_forecast,
    qlike_loss,
)


def test_qlike_loss_matches_manual_formula() -> None:
    """
    QLIKE should match its variance-space mathematical definition.

    The implemented loss is:

        RV_t = sigma_t^2

        h_t = sigma_hat_t^2

        QLIKE_t = log(h_t) + RV_t / h_t
    """

    # -------------------------------------------------------------
    # Stage 1: Construct a deterministic paired sample
    # -------------------------------------------------------------
    index = pd.date_range(
        "2025-01-01",
        periods=3,
        freq="30min",
        tz="UTC",
    )

    realized = pd.Series(
        [1.0, 2.0, 3.0],
        index=index,
    )

    forecast = pd.Series(
        [1.0, 2.0, 4.0],
        index=index,
    )

    # -------------------------------------------------------------
    # Stage 2: Calculate the expected result manually
    # -------------------------------------------------------------
    realized_variance = realized.pow(2)
    forecast_variance = forecast.pow(2)

    expected = (
        np.log(forecast_variance)
        + realized_variance / forecast_variance
    )

    # -------------------------------------------------------------
    # Stage 3: Compare against the reusable implementation
    # -------------------------------------------------------------
    result = qlike_loss(
        realized_volatility=realized,
        forecast_volatility=forecast,
    )

    np.testing.assert_allclose(
        result.to_numpy(),
        expected.to_numpy(),
    )

    assert result.index.equals(index)
    assert result.name == "qlike_loss"


def test_evaluate_volatility_forecast_matches_manual_errors() -> None:
    """
    MAE and RMSE should match their direct mathematical definitions.
    """

    index = pd.date_range(
        "2025-01-01",
        periods=3,
        freq="30min",
        tz="UTC",
    )

    realized = pd.Series(
        [1.0, 2.0, 3.0],
        index=index,
    )

    forecast = pd.Series(
        [1.0, 3.0, 2.0],
        index=index,
    )

    metrics = evaluate_volatility_forecast(
        realized=realized,
        forecast=forecast,
    )

    # Forecast errors:
    #
    #     [0, +1, -1]
    #
    # Therefore:
    #
    #     MAE = (0 + 1 + 1) / 3 = 2/3
    #
    #     RMSE = sqrt((0² + 1² + (-1)²) / 3)
    #          = sqrt(2/3)
    #
    assert metrics["MAE"] == pytest.approx(
        2.0 / 3.0
    )

    assert metrics["RMSE"] == pytest.approx(
        np.sqrt(2.0 / 3.0)
    )

    assert set(metrics) == {
        "MAE",
        "RMSE",
        "Pearson",
        "Spearman",
        "QLIKE",
    }


def test_evaluation_rejects_misaligned_indices() -> None:
    """
    Equal-length Series must still refer to the same observations.
    """

    realized = pd.Series(
        [1.0, 2.0],
        index=pd.date_range(
            "2025-01-01",
            periods=2,
            freq="30min",
            tz="UTC",
        ),
    )

    forecast = pd.Series(
        [1.0, 2.0],
        index=pd.date_range(
            "2025-01-02",
            periods=2,
            freq="30min",
            tz="UTC",
        ),
    )

    with pytest.raises(
        ValueError,
        match="exactly the same index",
    ):
        evaluate_volatility_forecast(
            realized=realized,
            forecast=forecast,
        )


def test_qlike_rejects_non_positive_forecast() -> None:
    """
    Forecast volatility must be strictly positive.

    QLIKE contains:

        log(h_t)

    where:

        h_t = sigma_hat_t²

    so a zero or negative volatility forecast is outside the valid
    numerical domain.
    """

    index = pd.RangeIndex(2)

    realized = pd.Series(
        [1.0, 2.0],
        index=index,
    )

    forecast = pd.Series(
        [1.0, 0.0],
        index=index,
    )

    with pytest.raises(
        ValueError,
        match="strictly positive",
    ):
        qlike_loss(
            realized_volatility=realized,
            forecast_volatility=forecast,
        )


def test_evaluation_rejects_non_finite_values() -> None:
    """
    NaN and infinite observations must not silently enter evaluation.
    """

    index = pd.RangeIndex(2)

    realized = pd.Series(
        [1.0, np.nan],
        index=index,
    )

    forecast = pd.Series(
        [1.0, 2.0],
        index=index,
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluate_volatility_forecast(
            realized=realized,
            forecast=forecast,
        )

def test_evaluation_rejects_negative_realized_volatility() -> None:
    """
    Realized volatility may be zero, but it cannot be negative.

    Volatility is a standard deviation-like quantity:

        sigma_t >= 0

    Therefore a negative realized value indicates invalid input rather
    than an observation that the evaluation layer should silently accept.
    """

    index = pd.RangeIndex(2)

    realized = pd.Series(
        [1.0, -0.5],
        index=index,
    )

    forecast = pd.Series(
        [1.0, 1.0],
        index=index,
    )

    with pytest.raises(
        ValueError,
        match="cannot contain negative",
    ):
        evaluate_volatility_forecast(
            realized=realized,
            forecast=forecast,
        )


def test_evaluation_allows_zero_realized_volatility() -> None:
    """
    Zero realized volatility is mathematically valid.

    For example, if all returns inside a realized-volatility window were
    identical, the sample could in principle have zero dispersion.

    The forecast must still remain strictly positive because QLIKE uses
    the logarithm of forecast variance.
    """

    index = pd.RangeIndex(2)

    realized = pd.Series(
        [0.0, 1.0],
        index=index,
    )

    forecast = pd.Series(
        [0.5, 1.0],
        index=index,
    )

    metrics = evaluate_volatility_forecast(
        realized=realized,
        forecast=forecast,
    )

    assert np.isfinite(metrics["MAE"])
    assert np.isfinite(metrics["RMSE"])
    assert np.isfinite(metrics["QLIKE"])


def test_evaluation_rejects_infinite_forecast() -> None:
    """
    Positive infinity is not a valid volatility forecast.

    A value may satisfy ``x > 0`` while still being numerically unusable,
    so finiteness must be checked separately from positivity.
    """

    index = pd.RangeIndex(2)

    realized = pd.Series(
        [1.0, 2.0],
        index=index,
    )

    forecast = pd.Series(
        [1.0, np.inf],
        index=index,
    )

    with pytest.raises(
        ValueError,
        match="non-finite",
    ):
        evaluate_volatility_forecast(
            realized=realized,
            forecast=forecast,
        )


def test_evaluation_rejects_empty_series() -> None:
    """
    Forecast metrics require at least one paired observation.
    """

    realized = pd.Series(
        [],
        dtype=float,
    )

    forecast = pd.Series(
        [],
        dtype=float,
    )

    with pytest.raises(
        ValueError,
        match="at least one observation",
    ):
        evaluate_volatility_forecast(
            realized=realized,
            forecast=forecast,
        )


def test_evaluation_requires_pandas_series() -> None:
    """
    The evaluation API deliberately requires pandas Series.

    The timestamp/index is part of the forecast-evaluation contract.
    Accepting plain arrays would remove the ability to verify exact
    observation alignment.
    """

    realized = np.array(
        [1.0, 2.0]
    )

    forecast = pd.Series(
        [1.0, 2.0]
    )

    with pytest.raises(
        TypeError,
        match="pandas Series",
    ):
        evaluate_volatility_forecast(
            realized=realized,
            forecast=forecast,
        )
