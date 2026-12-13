from __future__ import annotations

import numpy as np
import pytest

from scripts.forecast_accuracy import accuracy


def test_perfect_forecast_scores_one() -> None:
    realised = np.random.default_rng(0).uniform(1, 2, size=200)
    scores = accuracy(realised, realised, horizon=4)
    assert scores["r2"] == pytest.approx(1)
    assert scores["median_error_pct"] == pytest.approx(0)
    assert scores["high_forecast_above_median_pct"] == pytest.approx(100)


def test_constant_bias_gives_the_expected_error() -> None:
    realised = np.random.default_rng(1).uniform(1, 2, size=200)
    assert accuracy(1.2 * realised, realised, horizon=4)["median_error_pct"] == pytest.approx(20)


def test_scores_are_averaged_over_the_start_points() -> None:
    forecast = np.array([1, 5, 2, 5, 3, 5, 4, 5], dtype=float)
    realised = np.array([1, 4, 2, 5, 3, 6, 4, 5], dtype=float)
    # Start 0 is perfect (R2 = 1). Start 1 always forecasts the mean (R2 = 0).
    assert accuracy(forecast, realised, horizon=2)["r2"] == pytest.approx(0.5)
