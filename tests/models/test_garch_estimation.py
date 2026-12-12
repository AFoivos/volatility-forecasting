from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.models.garch_estimation as estimation


def test_recovery_seeds_are_training_only(monkeypatch) -> None:
    seeds = []

    class FakeModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, returns, *, starting_values=None, **kwargs):
            if starting_values is not None:
                seeds.append(starting_values.copy())
            return SimpleNamespace(
                convergence_flag=1 if starting_values is None else 0,
                loglikelihood=-1.0,
                optimization_result=SimpleNamespace(nit=3),
            )

    monkeypatch.setattr(estimation, "GARCHModel", FakeModel)
    times = pd.date_range("2025-01-01", periods=20, freq="h", tz="UTC")
    returns = pd.Series(np.random.default_rng(1).normal(size=20), index=times)
    kwargs = dict(cutoff=times[10], return_scale=1.0, optimizer_maxiter=50, optimizer_ftol=0.001)
    _, _, audit = estimation.fit_research_garch(returns, **kwargs)
    before = np.array(seeds)
    seeds.clear()
    estimation.fit_research_garch(returns.where(times < times[10], returns * 100), **kwargs)
    np.testing.assert_array_equal(before, np.array(seeds))
    assert audit["garch_fit_attempts"] == 4 and audit["garch_convergence_flag"] == 0


def test_all_failed_fits_are_rejected(monkeypatch) -> None:
    class FailedModel:
        def __init__(self, **kwargs):
            pass

        def fit(self, *args, **kwargs):
            return SimpleNamespace(convergence_flag=8, loglikelihood=-1.0)

    monkeypatch.setattr(estimation, "GARCHModel", FailedModel)
    returns = pd.Series(
        [0.01, 0.02, -0.01, 0.03], index=pd.date_range("2025-01-01", periods=4, freq="h", tz="UTC")
    )
    with pytest.raises(ValueError, match="All 4"):
        estimation.fit_research_garch(
            returns,
            cutoff=returns.index[-1],
            return_scale=1000,
            optimizer_maxiter=10,
            optimizer_ftol=0.001,
        )
