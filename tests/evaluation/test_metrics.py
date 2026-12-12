import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate_volatility_forecast, qlike_loss


def test_qlike_loss_matches_manual_formula() -> None:
    index = pd.date_range("2025-01-01", periods=3, freq="30min", tz="UTC")
    realized = pd.Series([1.0, 2.0, 3.0], index=index)
    forecast = pd.Series([1.0, 2.0, 4.0], index=index)
    realized_variance = realized.pow(2)
    forecast_variance = forecast.pow(2)
    expected = np.log(forecast_variance) + realized_variance / forecast_variance
    result = qlike_loss(realized_volatility=realized, forecast_volatility=forecast)
    np.testing.assert_allclose(result.to_numpy(), expected.to_numpy())
    assert result.index.equals(index)
    assert result.name == "qlike_loss"


def test_evaluate_volatility_forecast_matches_manual_errors() -> None:
    index = pd.date_range("2025-01-01", periods=3, freq="30min", tz="UTC")
    realized = pd.Series([1.0, 2.0, 3.0], index=index)
    forecast = pd.Series([1.0, 3.0, 2.0], index=index)
    metrics = evaluate_volatility_forecast(realized=realized, forecast=forecast)
    assert metrics["MAE"] == pytest.approx(2.0 / 3.0)
    assert metrics["RMSE"] == pytest.approx(np.sqrt(2.0 / 3.0))
    assert set(metrics) == {"MAE", "RMSE", "Pearson", "Spearman", "QLIKE"}


def test_evaluation_rejects_misaligned_indices() -> None:
    realized = pd.Series(
        [1.0, 2.0], index=pd.date_range("2025-01-01", periods=2, freq="30min", tz="UTC")
    )

    forecast = pd.Series(
        [1.0, 2.0], index=pd.date_range("2025-01-02", periods=2, freq="30min", tz="UTC")
    )

    with pytest.raises(ValueError, match="exactly the same index"):
        evaluate_volatility_forecast(realized=realized, forecast=forecast)


def test_qlike_rejects_non_positive_forecast() -> None:
    index = pd.RangeIndex(2)
    realized = pd.Series([1.0, 2.0], index=index)
    forecast = pd.Series([1.0, 0.0], index=index)

    with pytest.raises(ValueError, match="strictly positive"):
        qlike_loss(realized_volatility=realized, forecast_volatility=forecast)


def test_evaluation_rejects_non_finite_values() -> None:
    index = pd.RangeIndex(2)
    realized = pd.Series([1.0, np.nan], index=index)
    forecast = pd.Series([1.0, 2.0], index=index)

    with pytest.raises(ValueError, match="non-finite"):
        evaluate_volatility_forecast(realized=realized, forecast=forecast)


def test_evaluation_rejects_negative_realized_volatility() -> None:
    index = pd.RangeIndex(2)
    realized = pd.Series([1.0, -0.5], index=index)
    forecast = pd.Series([1.0, 1.0], index=index)

    with pytest.raises(ValueError, match="cannot contain negative"):
        evaluate_volatility_forecast(realized=realized, forecast=forecast)


def test_evaluation_allows_zero_realized_volatility() -> None:
    index = pd.RangeIndex(2)
    realized = pd.Series([0.0, 1.0], index=index)
    forecast = pd.Series([0.5, 1.0], index=index)
    metrics = evaluate_volatility_forecast(realized=realized, forecast=forecast)
    assert np.isfinite(metrics["MAE"])
    assert np.isfinite(metrics["RMSE"])
    assert np.isfinite(metrics["QLIKE"])


def test_evaluation_rejects_infinite_forecast() -> None:
    index = pd.RangeIndex(2)
    realized = pd.Series([1.0, 2.0], index=index)
    forecast = pd.Series([1.0, np.inf], index=index)

    with pytest.raises(ValueError, match="non-finite"):
        evaluate_volatility_forecast(realized=realized, forecast=forecast)


def test_evaluation_rejects_empty_series() -> None:
    realized = pd.Series([], dtype=float)
    forecast = pd.Series([], dtype=float)

    with pytest.raises(ValueError, match="at least one observation"):
        evaluate_volatility_forecast(realized=realized, forecast=forecast)


def test_evaluation_requires_pandas_series() -> None:
    realized = np.array([1.0, 2.0])
    forecast = pd.Series([1.0, 2.0])

    with pytest.raises(TypeError, match="pandas Series"):
        evaluate_volatility_forecast(realized=realized, forecast=forecast)
