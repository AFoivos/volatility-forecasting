"""Contracts for parameterized volatility diagnostics; not notebook execution."""

import numpy as np
import pandas as pd

from src.evaluation.volatility_research import study_current_future_volatility


def test_state_bins_and_training_summaries_never_see_evaluation_returns() -> None:
    times = pd.date_range("2025-01-01", periods=300, freq="h", tz="UTC")
    returns = pd.Series(np.random.default_rng(22).normal(0, .001, 300), index=times)
    cutoff = times[220]
    kwargs = dict(windows=(3, 9, 20), horizon=4, cutoff=cutoff, n_bins=3)
    first = study_current_future_volatility(returns, **kwargs)
    changed = returns.where(returns.index < cutoff, returns * 100)
    second = study_current_future_volatility(changed, **kwargs)
    for before, after in zip(first, second):
        pd.testing.assert_frame_equal(before.loc[before.period == "training"].reset_index(drop=True),
                                      after.loc[after.period == "training"].reset_index(drop=True))
    assert set(first[2].phase) == set(range(4))
