import numpy as np
import pandas as pd
import pytest

from src.features.volatility_forecast import prepare_volatility_fold
from src.models.volatility_pipeline import VolatilityForecastConfig, VolatilityForecastPipeline


def test_har_garch_prediction_is_invariant_to_future_returns() -> None:
    rng = np.random.default_rng(120)
    times = pd.date_range("2025-01-01", periods=24 * 45, freq="h", tz="UTC")
    returns = pd.DataFrame(
        {"timestamp": times, "log_return": rng.standard_t(8, len(times)) * 0.001}
    )
    cutoff = pd.Timestamp("2025-02-01", tz="UTC")
    origin = pd.Timestamp("2025-02-03", tz="UTC")
    config = VolatilityForecastConfig(windows=(4, 12, 24), horizon=3)
    pipeline = VolatilityForecastPipeline(config)
    outputs = []
    for frame in (
        returns,
        returns.assign(
            log_return=returns.log_return.where(times <= origin, returns.log_return * 10)
        ),
    ):
        modeled, train, profile = prepare_volatility_fold(
            frame, cutoff=cutoff, frequency="1h", windows=config.windows, horizon=config.horizon
        )
        outputs.append(
            pipeline._predict_fold(
                modeled, train, profile, pd.DatetimeIndex([origin]), cutoff, "1h"
            )
        )
    np.testing.assert_allclose(outputs[0].to_numpy(), outputs[1].to_numpy(), rtol=1e-10)


def test_configuration_rejects_invalid_temporal_assumptions() -> None:
    with pytest.raises(ValueError, match="timezone"):
        VolatilityForecastConfig(evaluation_start="2026-01-01")
    with pytest.raises(ValueError, match="windows"):
        VolatilityForecastConfig(windows=(48, 48, 960))
    with pytest.raises(ValueError, match="horizon"):
        VolatilityForecastConfig(horizon=0)
    with pytest.raises(ValueError, match="evaluation_end"):
        VolatilityForecastConfig(evaluation_end="2025-01-01T00:00Z")
    with pytest.raises(ValueError, match="refit_months"):
        VolatilityForecastConfig(refit_months=0)
    with pytest.raises(ValueError, match="enabled_models"):
        VolatilityForecastConfig(enabled_models=("unknown",))


def test_asset_specific_configuration_does_not_mutate_base() -> None:
    from dataclasses import replace

    base = VolatilityForecastConfig()
    gold = replace(
        base,
        windows=(24, 120, 480),
        horizon=24,
        refit_months=3,
        garch_p=2,
        garch_mean="zero",
        enabled_models=("HAR",),
    )
    assert base.horizon == 48 and gold.horizon == 24
    assert gold.refit_months == 3 and gold.enabled_models == ("HAR",)
