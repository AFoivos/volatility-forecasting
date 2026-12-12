from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    FORECAST_LEDGER_COLUMNS,
    build_forecast_ledger,
    combine_forecast_ledgers,
    compute_forecast_ledger_sha256,
    read_forecast_ledger,
    validate_forecast_ledger,
    write_forecast_ledger,
)


TEST_MODELS = ("HAR", "GARCH_student_t", "rolling_240")


def _build_wide_forecasts(*, start: str = "2025-01-01") -> pd.DataFrame:
    index = pd.date_range(start, periods=6, freq="30min", tz="UTC", name="timestamp")
    realized = np.array([0.010, 0.012, 0.014, 0.016, 0.018, 0.020])
    frame = pd.DataFrame(
        {
            "evaluation_month": "2025-01",
            "fold_start": index[0],
            "target_end_timestamp": (index + pd.Timedelta(hours=24)),
            "realized_raw_volatility": realized,
            "HAR": realized * 1.05,
            "GARCH_student_t": realized * 0.95,
            "rolling_240": np.full(len(index), 0.015),
        },
        index=index,
    )

    return frame


def _build_ledger(*, asset: str = "EURUSD", start: str = "2025-01-01") -> pd.DataFrame:
    return build_forecast_ledger(
        _build_wide_forecasts(start=start),
        asset=asset,
        forecast_horizon=48,
        specification_id="volatility_walk_forward_30m_h48_v1",
        model_columns=TEST_MODELS,
    )


def test_build_forecast_ledger_preserves_traceability_and_qlike() -> None:
    ledger = _build_ledger()
    assert tuple(ledger.columns) == FORECAST_LEDGER_COLUMNS
    assert len(ledger) == 6 * len(TEST_MODELS)
    assert set(ledger["model"]) == set(TEST_MODELS)
    assert set(ledger["asset"]) == {"EURUSD"}
    assert set(ledger["horizon"]) == {48}
    expected_qlike = np.log(ledger["forecast_volatility"] ** 2) + (
        ledger["realized_volatility"] ** 2 / ledger["forecast_volatility"] ** 2
    )

    assert np.allclose(ledger["qlike_loss"], expected_qlike)
    validate_forecast_ledger(ledger)


def test_build_forecast_ledger_rejects_non_future_target_end() -> None:
    forecasts = _build_wide_forecasts()
    forecasts.loc[forecasts.index[0], "target_end_timestamp"] = forecasts.index[0]

    with pytest.raises(ValueError, match="target_end_timestamp"):
        build_forecast_ledger(
            forecasts,
            asset="EURUSD",
            forecast_horizon=48,
            specification_id="volatility_walk_forward_30m_h48_v1",
            model_columns=TEST_MODELS,
        )


def test_validate_forecast_ledger_rejects_modified_qlike() -> None:
    ledger = _build_ledger()
    corrupted = ledger.copy()
    corrupted.loc[0, "qlike_loss"] += 0.5

    with pytest.raises(ValueError, match="qlike_loss"):
        validate_forecast_ledger(corrupted)


def test_write_and_read_forecast_ledger_are_deterministic(tmp_path: Path) -> None:
    ledger = _build_ledger()
    output_path = tmp_path / "eurusd_ledger.csv"
    first_path = write_forecast_ledger(ledger, output_path)
    first_hash = compute_forecast_ledger_sha256(first_path)
    second_path = write_forecast_ledger(ledger, output_path)
    loaded = read_forecast_ledger(second_path)
    assert first_path == second_path
    assert len(first_hash) == 64
    assert compute_forecast_ledger_sha256(second_path) == first_hash
    pd.testing.assert_frame_equal(loaded, ledger, check_exact=True)
    changed = ledger.copy()
    changed.loc[0, "forecast_volatility"] *= 1.01
    changed.loc[0, "qlike_loss"] = np.log(changed.loc[0, "forecast_volatility"] ** 2) + (
        changed.loc[0, "realized_volatility"] ** 2 / changed.loc[0, "forecast_volatility"] ** 2
    )

    with pytest.raises(FileExistsError, match="allow_overwrite=True"):
        write_forecast_ledger(changed, output_path)


def test_combine_forecast_ledgers_preserves_distinct_assets() -> None:
    eurusd = _build_ledger(asset="EURUSD", start="2025-01-01")
    xauusd = _build_ledger(asset="XAUUSD", start="2025-02-01")
    combined = combine_forecast_ledgers([eurusd, xauusd])
    assert set(combined["asset"]) == {"EURUSD", "XAUUSD"}
    assert len(combined) == len(eurusd) + len(xauusd)
