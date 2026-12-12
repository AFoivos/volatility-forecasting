from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import IntradaySeasonalityProfile, IntradayVolatilitySeasonalityCalculator


def _build_single_slot_profile() -> IntradaySeasonalityProfile:
    factors = pd.Series([1.0], index=pd.Index([0], name="intraday_slot"), name="seasonality_factor")
    slot_volatility = pd.Series(
        [0.01], index=pd.Index([0], name="intraday_slot"), name="slot_volatility"
    )

    return IntradaySeasonalityProfile(
        factors=factors,
        slot_volatility=slot_volatility,
        overall_volatility=0.01,
        slot_minutes=30,
        fit_before=pd.Timestamp("2025-01-02 00:00:00", tz="UTC"),
    )


def test_apply_profile_allows_unseen_slot_when_return_is_missing() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-01-01 00:00:00+00:00", "2025-01-05 22:00:00+00:00"], utc=True
            ),
            "log_return": [0.01, np.nan],
        }
    )

    calculator = IntradayVolatilitySeasonalityCalculator()
    result = calculator.apply_profile(
        frame,
        profile=_build_single_slot_profile(),
        factor_output_column="intraday_seasonality_factor",
    )

    assert result.loc[0, "adjusted_log_return"] == pytest.approx(0.01)
    assert result.loc[0, "intraday_seasonality_factor"] == pytest.approx(1.0)
    assert pd.isna(result.loc[1, "adjusted_log_return"])
    assert pd.isna(result.loc[1, "intraday_seasonality_factor"])


def test_apply_profile_rejects_unseen_slot_with_real_return() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-01-01 00:00:00+00:00", "2025-01-01 22:00:00+00:00"], utc=True
            ),
            "log_return": [0.01, 0.02],
        }
    )

    calculator = IntradayVolatilitySeasonalityCalculator()

    with pytest.raises(ValueError, match=r"Unseen slots: \[44\]"):
        calculator.apply_profile(frame, profile=_build_single_slot_profile())
