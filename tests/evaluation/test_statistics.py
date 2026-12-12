import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.evaluation import compare_paired_losses_hac, qlike_loss


def test_compare_paired_losses_hac_matches_statsmodels_reference() -> None:
    index = pd.date_range("2025-01-01", periods=8, freq="30min", tz="UTC")
    loss_a = pd.Series([1.00, 1.40, 0.90, 1.70, 1.10, 1.80, 1.20, 1.50], index=index)
    loss_b = pd.Series([1.20, 1.10, 1.00, 1.50, 1.40, 1.60, 1.10, 1.90], index=index)
    maxlags = 2
    result = compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=maxlags)
    loss_difference = loss_a - loss_b
    reference_result = sm.OLS(
        endog=loss_difference.to_numpy(), exog=np.ones(len(loss_difference))
    ).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags}, use_t=False)

    assert set(result) == {
        "mean_loss_difference",
        "hac_standard_error",
        "t_statistic",
        "p_value",
        "model_a_lower_loss_rate",
        "n_observations",
    }

    assert result["mean_loss_difference"] == pytest.approx(float(loss_difference.mean()))
    assert result["hac_standard_error"] == pytest.approx(float(reference_result.bse[0]))
    assert result["t_statistic"] == pytest.approx(float(reference_result.tvalues[0]))
    assert result["p_value"] == pytest.approx(float(reference_result.pvalues[0]))
    assert result["model_a_lower_loss_rate"] == pytest.approx(float((loss_a < loss_b).mean()))
    assert result["n_observations"] == len(index)


def test_compare_paired_losses_hac_preserves_loss_direction() -> None:
    index = pd.RangeIndex(5)
    loss_a = pd.Series([1.0, 1.2, 0.8, 1.1, 0.9], index=index)
    loss_b = pd.Series([1.5, 1.6, 1.1, 1.7, 1.3], index=index)
    result = compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=0)
    assert result["mean_loss_difference"] < 0.0
    assert result["model_a_lower_loss_rate"] == pytest.approx(1.0)


def test_qlike_losses_can_feed_directly_into_hac_comparison() -> None:
    index = pd.date_range("2025-02-01", periods=6, freq="30min", tz="UTC")
    realized = pd.Series([1.0, 1.2, 0.9, 1.4, 1.1, 1.3], index=index)
    forecast_a = pd.Series([1.1, 1.1, 1.0, 1.3, 1.2, 1.2], index=index)
    forecast_b = pd.Series([1.4, 0.9, 1.2, 1.1, 1.4, 1.0], index=index)
    loss_a = qlike_loss(realized_volatility=realized, forecast_volatility=forecast_a)
    loss_b = qlike_loss(realized_volatility=realized, forecast_volatility=forecast_b)
    result = compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=1)
    assert loss_a.index.equals(index)
    assert loss_b.index.equals(index)
    assert result["n_observations"] == len(index)
    assert result["mean_loss_difference"] == pytest.approx(float((loss_a - loss_b).mean()))


def test_compare_paired_losses_hac_rejects_misaligned_indices() -> None:
    loss_a = pd.Series(
        [1.0, 1.1, 1.2], index=pd.date_range("2025-01-01", periods=3, freq="30min", tz="UTC")
    )

    loss_b = pd.Series(
        [1.0, 1.1, 1.2], index=pd.date_range("2025-01-02", periods=3, freq="30min", tz="UTC")
    )

    with pytest.raises(ValueError, match="exactly the same index"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=1)


@pytest.mark.parametrize(
    ("invalid_value", "expected_message"),
    [(np.nan, "non-finite"), (np.inf, "non-finite"), (-np.inf, "non-finite")],
)
def test_compare_paired_losses_hac_rejects_non_finite_values(
    invalid_value: float, expected_message: str
) -> None:
    index = pd.RangeIndex(4)
    loss_a = pd.Series([1.0, invalid_value, 1.2, 1.3], index=index)
    loss_b = pd.Series([1.1, 1.0, 1.3, 1.2], index=index)

    with pytest.raises(ValueError, match=expected_message):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=1)


def test_compare_paired_losses_hac_rejects_non_numeric_values() -> None:
    index = pd.RangeIndex(3)
    loss_a = pd.Series([1.0, "invalid", 1.2], index=index)
    loss_b = pd.Series([1.1, 1.0, 1.3], index=index)

    with pytest.raises(TypeError, match="numeric values"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=1)


def test_compare_paired_losses_hac_rejects_non_finite_loss_b() -> None:
    index = pd.RangeIndex(4)
    loss_a = pd.Series([1.0, 1.1, 1.2, 1.3], index=index)
    loss_b = pd.Series([1.1, 1.0, np.nan, 1.2], index=index)

    with pytest.raises(ValueError, match="loss_b contains non-finite values"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=1)


def test_compare_paired_losses_hac_rejects_empty_series() -> None:
    loss_a = pd.Series([], dtype=float)
    loss_b = pd.Series([], dtype=float)

    with pytest.raises(ValueError, match="at least one observation"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=0)


@pytest.mark.parametrize("invalid_loss_a", [[1.0, 1.1, 1.2], np.array([1.0, 1.1, 1.2])])
def test_compare_paired_losses_hac_requires_pandas_series(invalid_loss_a: object) -> None:
    loss_b = pd.Series([1.0, 1.1, 1.2])

    with pytest.raises(TypeError, match="pandas Series"):
        compare_paired_losses_hac(loss_a=invalid_loss_a, loss_b=loss_b, maxlags=1)


def test_compare_paired_losses_hac_requires_loss_b_pandas_series() -> None:
    loss_a = pd.Series([1.0, 1.1, 1.2])

    with pytest.raises(TypeError, match="loss_b must be a pandas Series"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=[1.1, 1.0, 1.3], maxlags=1)


@pytest.mark.parametrize("invalid_maxlags", [True, 1.5, "1", None])
def test_compare_paired_losses_hac_rejects_non_integer_maxlags(invalid_maxlags: object) -> None:
    loss_a = pd.Series([1.0, 1.1, 1.2])
    loss_b = pd.Series([1.1, 1.0, 1.3])

    with pytest.raises(TypeError, match="maxlags must be an integer"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=invalid_maxlags)


def test_compare_paired_losses_hac_rejects_negative_maxlags() -> None:
    loss_a = pd.Series([1.0, 1.1, 1.2])
    loss_b = pd.Series([1.1, 1.0, 1.3])

    with pytest.raises(ValueError, match="cannot be negative"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=-1)


def test_compare_paired_losses_hac_rejects_maxlags_not_smaller_than_sample() -> None:
    loss_a = pd.Series([1.0, 1.1, 1.2])
    loss_b = pd.Series([1.1, 1.0, 1.3])

    with pytest.raises(ValueError, match="smaller than the number"):
        compare_paired_losses_hac(loss_a=loss_a, loss_b=loss_b, maxlags=len(loss_a))
