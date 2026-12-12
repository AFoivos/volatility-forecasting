from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.data import FixedFrequencyTransitionPolicy
from src.features import FeaturePipeline, PriceStructureCalculator
from src.features.registry import FEATURE_REGISTRY


def _source() -> pd.DataFrame:
    close = pd.Series([100.0, 104.0, 108.0, 112.0, 116.0, 114.0, 112.0, *range(113, 126)])
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=len(close), freq="30min", tz="UTC"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
        }
    )
    frame.loc[5:6, "high"] = close.loc[5:6] * 1.002
    frame.loc[5:6, "low"] = close.loc[5:6] * 0.998
    return frame


def _outputs() -> list[dict[str, object]]:
    outputs = []
    for kind in ("trend_return", "trend_efficiency", "pullback_depth", "range_compression"):
        output = {"kind": kind, "trend_period": 4, "recent_period": 2, "col": kind}
        if kind == "pullback_depth":
            output["min_efficiency"] = 0.5
        outputs.append(output)
    return outputs


def _run(frame: pd.DataFrame, *, return_type: str = "log") -> pd.DataFrame:
    return FeaturePipeline(
        features={
            "price_structure": {
                "instances": [
                    {"return_type": return_type, "timeframe": None, "outputs": _outputs()}
                ]
            }
        }
    ).run(
        frame,
        source_frequency="30min",
        valid_transition_mask=FixedFrequencyTransitionPolicy(expected_frequency="30min").build_mask(
            frame
        ),
    )


@pytest.mark.parametrize("return_type", ["log", "simple"])
def test_manual_formulas_and_dependency(return_type: str) -> None:
    source = _source()
    original = source.copy(deep=True)
    result = _run(source, return_type=return_type)
    expected = np.log(116.0 / 100.0) if return_type == "log" else 0.16
    assert result.loc[6, "trend_return"] == pytest.approx(expected)
    assert result.loc[6, "trend_efficiency"] == pytest.approx(1.0)
    assert result.loc[6, "pullback_depth"] == pytest.approx(0.25)
    assert result.loc[6, "range_compression"] == pytest.approx(0.2)
    assert result.loc[:5, [x["col"] for x in _outputs()]].isna().all().all()
    assert f"{return_type}_return" in result
    other = "simple_return" if return_type == "log" else "log_return"
    assert other not in result
    pd.testing.assert_frame_equal(source, original)


@pytest.mark.parametrize(("last_close", "depth"), [(118.0, -0.125), (95.0, 1.3125)])
def test_continuation_and_full_reversal_are_not_clipped(last_close: float, depth: float) -> None:
    source = _source()
    source.loc[6, ["open", "high", "low", "close"]] = last_close
    assert _run(source).loc[6, "pullback_depth"] == pytest.approx(depth)


def test_gap_invalidates_windows_without_overwriting_existing_returns() -> None:
    source = _source()
    source["log_return"] = np.log(source.close / source.close.shift(1))
    source.loc[7:, "timestamp"] += pd.Timedelta("30min")
    original = source.copy(deep=True)
    result = _run(source)
    columns = [x["col"] for x in _outputs()]
    assert result.loc[7:12, columns].isna().all().all()
    assert result.loc[13, columns].notna().all()
    pd.testing.assert_series_equal(result.log_return, source.log_return)
    pd.testing.assert_frame_equal(source, original)


def test_future_changes_do_not_change_past_outputs() -> None:
    source = _source()
    changed = source.copy(deep=True)
    changed.loc[14:, ["open", "high", "low", "close"]] *= 3.0
    columns = [x["col"] for x in _outputs()]
    pd.testing.assert_frame_equal(_run(source).loc[:13, columns], _run(changed).loc[:13, columns])


def test_zero_history_and_weak_trend_have_no_pullback_label() -> None:
    source = _source()
    source[["open", "high", "low", "close"]] = 100.0
    result = _run(source)
    assert result.loc[6, "trend_return"] == 0.0
    assert result.loc[6, "trend_efficiency"] == 0.0
    assert pd.isna(result.loc[6, "pullback_depth"])
    assert pd.isna(result.loc[6, "range_compression"])
    source = _source()
    prices = pd.Series([100.0, 104.0, 100.0, 104.0, 101.0, 100.0, 99.0])
    for column in ("open", "high", "low", "close"):
        source.loc[:6, column] = prices
    assert pd.isna(_run(source).loc[6, "pullback_depth"])


def test_defaults_are_complete_and_execute() -> None:
    before = deepcopy(FEATURE_REGISTRY["price_structure"].default_config)
    result = FeaturePipeline(features={"price_structure": {}}).run(
        _source(), source_frequency="30min"
    )
    assert all(
        kind in result
        for kind in ("trend_return", "trend_efficiency", "pullback_depth", "range_compression")
    )
    assert before == FEATURE_REGISTRY["price_structure"].default_config


def test_multiple_timeframes_compute_after_resampling_and_align_at_close() -> None:
    close = pd.Series(100.0 + np.arange(180, dtype=float))
    source = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=180, freq="1min", tz="UTC"),
            "open": close,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
        }
    )
    instances = [
        {
            "return_type": "log",
            "timeframe": timeframe,
            "outputs": [
                {"kind": "trend_return", "trend_period": 2, "recent_period": 1, "col": column}
            ],
        }
        for timeframe, column in ((None, "native_trend"), (30, "slow_trend"))
    ]
    result = FeaturePipeline(
        features={"price_structure": {"instances": instances}}
    ).run_with_context(source, source_frequency="1min")

    assert set(result.feature_frames) == {"1min", "30min"}
    slow = result.feature_frames["30min"]
    expected = np.log(slow.loc[2, "close"] / slow.loc[0, "close"])
    assert slow.loc[3, "slow_trend"] == pytest.approx(expected)
    available_at = slow.loc[3, "timestamp"] + pd.Timedelta("30min")
    before = result.output_frame.timestamp < available_at
    assert result.output_frame.loc[before, "slow_trend"].isna().all()
    at_close = result.output_frame.timestamp.eq(available_at)
    assert result.output_frame.loc[at_close, "slow_trend"].iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    "change",
    [
        {"trend_period": True},
        {"trend_period": 1.5},
        {"recent_period": 0},
        {"kind": "unknown"},
        {"col": ""},
        {"col": "close"},
        {"typo": 4},
    ],
)
def test_invalid_output_configuration_is_rejected(change: dict[str, object]) -> None:
    source = _source()
    source["log_return"] = np.log(source.close / source.close.shift(1))
    output = {**_outputs()[0], **change}
    with pytest.raises((TypeError, ValueError)):
        PriceStructureCalculator().add_price_structure(source, return_type="log", outputs=[output])


@pytest.mark.parametrize("minimum", [0.0, 1.1, np.nan, True])
def test_invalid_efficiency_threshold_is_rejected(minimum: object) -> None:
    source = _source()
    source["log_return"] = np.log(source.close / source.close.shift(1))
    output = {**_outputs()[2], "min_efficiency": minimum}
    with pytest.raises((TypeError, ValueError)):
        PriceStructureCalculator().add_price_structure(source, return_type="log", outputs=[output])
