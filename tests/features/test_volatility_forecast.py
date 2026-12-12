"""Σημαντικά temporal contracts του forecasting feature preparation."""

import numpy as np
import pandas as pd
import pytest

from src.features.volatility_forecast import (
    build_volatility_targets, prepare_forecast_returns,
    prepare_volatility_fold, projected_intraday_factors,
)


def test_future_target_exact_alignment_and_unscored_tail() -> None:
    values = pd.Series([0.01, 0.03, -0.02, 0.04, -0.03, 0.02],
                       index=pd.date_range("2025-01-01", periods=6, freq="h", tz="UTC"))
    targets = build_volatility_targets(values, 3)
    assert np.isclose(targets.iloc[0].realized_raw_volatility, values.iloc[1:4].std(ddof=1))
    assert targets.iloc[0].target_end_timestamp == values.index[3]
    assert targets.iloc[-3:].realized_raw_volatility.isna().all()


def test_gap_mask_and_bar_close_availability() -> None:
    times = pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T01:00Z", "2025-01-01T04:00Z"])
    data = pd.DataFrame({"timestamp": times, "close": [100., 101., 102.]})
    returns = prepare_forecast_returns(data, frequency="1h")
    assert len(returns) == 1
    assert returns.timestamp.iloc[0] == pd.Timestamp("2025-01-01T02:00Z")
    assert np.isclose(returns.log_return.iloc[0], np.log(101 / 100))


def test_future_changes_do_not_change_train_profile_or_origin_features() -> None:
    rng = np.random.default_rng(20)
    times = pd.date_range("2025-01-01", periods=24*45, freq="h", tz="UTC")
    returns = pd.DataFrame({"timestamp": times, "log_return": rng.normal(0, .001, len(times))})
    cutoff = pd.Timestamp("2025-02-01", tz="UTC")
    origin = pd.Timestamp("2025-02-03", tz="UTC")
    frame, train, profile = prepare_volatility_fold(
        returns, cutoff=cutoff, frequency="1h", windows=(4, 12, 24), horizon=3,
    )
    changed = returns.copy()
    changed.loc[changed.timestamp > origin, "log_return"] *= 100
    other, other_train, other_profile = prepare_volatility_fold(
        changed, cutoff=cutoff, frequency="1h", windows=(4, 12, 24), horizon=3,
    )
    assert train.training_target_end.max() < cutoff
    pd.testing.assert_frame_equal(train, other_train)
    pd.testing.assert_series_equal(profile.factors, other_profile.factors)
    pd.testing.assert_series_equal(frame.loc[origin, ["vol_4", "vol_12", "vol_24"]],
                                   other.loc[origin, ["vol_4", "vol_12", "vol_24"]])
    assert projected_intraday_factors(pd.DatetimeIndex([origin]), profile,
                                     frequency="1h", horizon=3).shape == (1, 3)


def test_flat_training_windows_are_preserved_without_clipping() -> None:
    rng = np.random.default_rng(21)
    times = pd.date_range("2025-01-01", periods=24*45, freq="h", tz="UTC")
    values = rng.normal(0, .001, len(times))
    values[100:120] = 0
    _, train, _ = prepare_volatility_fold(
        pd.DataFrame({"timestamp": times, "log_return": values}),
        cutoff=pd.Timestamp("2025-02-01", tz="UTC"), frequency="1h",
        windows=(4, 12, 24), horizon=3,
    )
    assert (train.adjusted_target == 0).any()
    assert (train.adjusted_target >= 0).all()


def test_duplicate_timestamps_are_rejected_not_silently_masked() -> None:
    times = pd.to_datetime(["2025-01-01T00:00Z", "2025-01-01T00:00Z"])
    with pytest.raises(ValueError, match="unique"):
        prepare_forecast_returns(pd.DataFrame({"timestamp": times, "close": [100., 101.]}), frequency="1h")
