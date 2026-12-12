"""Regression tests για multi-timeframe feature orchestration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    FeaturePipeline,
    FeatureTimeframeAdapter,
)


def _build_ohlc_frame(
    *,
    periods: int,
    frequency: str,
) -> pd.DataFrame:
    """Δημιουργεί deterministic timezone-aware OHLC frame."""

    timestamps = pd.date_range(
        "2025-01-01 00:00:00",
        periods=periods,
        freq=frequency,
        tz="UTC",
    )
    base_price = pd.Series(
        np.arange(periods, dtype=float),
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": 100.0 + base_price,
            "high": 101.0 + base_price,
            "low": 99.0 + base_price,
            "close": 100.5 + base_price,
        }
    )


def _moving_average_config(
    *,
    timeframe: int | str | None,
    output_column: str,
) -> dict[str, dict[str, object]]:
    """Επιστρέφει μικρό period-1 SMA configuration για alignment tests."""

    return {
        "moving_average": {
            "instances": [
                {
                    "input": "close",
                    "timeframe": timeframe,
                    "outputs": [
                        {
                            "kind": "sma",
                            "period": 1,
                            "col": output_column,
                        },
                    ],
                },
            ],
        },
    }


def test_instance_timeframe_none_keeps_native_frequency() -> None:
    """Το None υπολογίζει το feature στο native frame."""

    source = _build_ohlc_frame(
        periods=10,
        frequency="1min",
    )
    result = FeaturePipeline(
        features=_moving_average_config(
            timeframe=None,
            output_column="sma_native",
        ),
    ).run_with_context(
        source,
        source_frequency="1min",
    )

    assert set(result.feature_frames) == {"1min"}
    assert len(result.output_frame) == len(source)
    pd.testing.assert_series_equal(
        result.output_frame["sma_native"],
        source["close"],
        check_names=False,
    )


def test_same_feature_can_have_native_thirty_and_sixty_minute_instances() -> None:
    """Η ίδια feature family υποστηρίζει πολλά timeframes."""

    source = _build_ohlc_frame(
        periods=240,
        frequency="1min",
    )
    pipeline = FeaturePipeline(
        features={
            "rolling_volatility": {
                "instances": [
                    {
                        "input": "log_return",
                        "timeframe": None,
                        "outputs": [
                            {
                                "window": 2,
                                "col": "volatility_1m_2",
                            },
                        ],
                    },
                    {
                        "input": "log_return",
                        "timeframe": 30,
                        "outputs": [
                            {
                                "window": 2,
                                "col": "volatility_30m_2",
                            },
                        ],
                    },
                    {
                        "input": "log_return",
                        "timeframe": 60,
                        "outputs": [
                            {
                                "window": 2,
                                "col": "volatility_60m_2",
                            },
                        ],
                    },
                ],
            },
        },
    )

    result = pipeline.run_with_context(
        source,
        source_frequency="1min",
    )

    assert set(result.feature_frames) == {
        "1min",
        "30min",
        "60min",
    }
    assert {
        "volatility_1m_2",
        "volatility_30m_2",
        "volatility_60m_2",
    }.issubset(result.output_frame.columns)
    assert result.output_frame["volatility_1m_2"].notna().any()
    assert result.output_frame["volatility_30m_2"].notna().any()
    assert result.output_frame["volatility_60m_2"].notna().any()


def test_resampled_branch_calculates_returns_after_ohlc_resampling() -> None:
    """Τα target returns υπολογίζονται μετά το OHLC aggregation."""

    source = _build_ohlc_frame(
        periods=90,
        frequency="1min",
    )
    result = FeaturePipeline(
        features={
            "log_return": {
                "instances": [
                    {
                        "input": "close",
                        "timeframe": 30,
                        "outputs": [
                            {
                                "col": "log_return_30m",
                            },
                        ],
                    },
                ],
            },
        },
    ).run_with_context(
        source,
        source_frequency="1min",
    )

    feature_frame = result.feature_frames["30min"]
    expected_second_return = np.log(
        source.iloc[59]["close"]
        / source.iloc[29]["close"]
    )

    assert feature_frame.iloc[0]["close"] == source.iloc[29]["close"]
    assert feature_frame.iloc[1]["close"] == source.iloc[59]["close"]
    assert feature_frame.iloc[1]["log_return_30m"] == pytest.approx(
        expected_second_return
    )


def test_thirty_minute_feature_is_unavailable_before_target_bar_close() -> None:
    """Το 30m feature δεν επιστρέφει στο 1m timeline πριν κλείσει."""

    source = _build_ohlc_frame(
        periods=45,
        frequency="1min",
    )
    result = FeaturePipeline(
        features=_moving_average_config(
            timeframe=30,
            output_column="sma_30m",
        ),
    ).run_with_context(
        source,
        source_frequency="1min",
    )
    output = result.output_frame.set_index("timestamp")

    assert pd.isna(
        output.loc[
            pd.Timestamp("2025-01-01 00:29:00", tz="UTC"),
            "sma_30m",
        ]
    )
    assert output.loc[
        pd.Timestamp("2025-01-01 00:30:00", tz="UTC"),
        "sma_30m",
    ] == source.iloc[29]["close"]


def test_thirty_minute_feature_returns_to_original_one_minute_rows() -> None:
    """Το output frame διατηρεί τα πραγματικά 1m OHLC candles."""

    source = _build_ohlc_frame(
        periods=65,
        frequency="1min",
    )
    result = FeaturePipeline(
        features=_moving_average_config(
            timeframe=30,
            output_column="sma_30m",
        ),
    ).run_with_context(
        source,
        source_frequency="1min",
    )

    assert len(result.output_frame) == 65
    pd.testing.assert_frame_equal(
        result.output_frame[
            ["timestamp", "open", "high", "low", "close"]
        ],
        source,
    )
    assert len(result.feature_frames["30min"]) == 2


def test_multiple_outputs_share_one_timeframe_branch() -> None:
    """Δύο outputs του ίδιου instance μοιράζονται ένα resampled frame."""

    source = _build_ohlc_frame(
        periods=120,
        frequency="1min",
    )
    result = FeaturePipeline(
        features={
            "moving_average": {
                "instances": [
                    {
                        "input": "close",
                        "timeframe": 30,
                        "outputs": [
                            {
                                "kind": "sma",
                                "period": 1,
                                "col": "sma_30m_1",
                            },
                            {
                                "kind": "sma",
                                "period": 2,
                                "col": "sma_30m_2",
                            },
                        ],
                    },
                ],
            },
        },
    ).run_with_context(
        source,
        source_frequency="1min",
    )

    assert set(result.feature_frames) == {"30min"}
    assert result.generated_columns_by_timeframe["30min"] == (
        "sma_30m_1",
        "sma_30m_2",
    )


def test_duplicate_output_columns_across_timeframes_are_rejected() -> None:
    """Δεν επιτρέπεται silent overwrite feature columns."""

    source = _build_ohlc_frame(
        periods=120,
        frequency="1min",
    )
    pipeline = FeaturePipeline(
        features={
            "moving_average": {
                "instances": [
                    {
                        "input": "close",
                        "timeframe": 30,
                        "outputs": [
                            {
                                "kind": "sma",
                                "period": 1,
                                "col": "duplicate_sma",
                            },
                        ],
                    },
                    {
                        "input": "close",
                        "timeframe": 60,
                        "outputs": [
                            {
                                "kind": "sma",
                                "period": 1,
                                "col": "duplicate_sma",
                            },
                        ],
                    },
                ],
            },
        },
    )

    with pytest.raises(
        ValueError,
        match="duplicate_sma",
    ):
        pipeline.run(
            source,
            source_frequency="1min",
        )


def test_explicit_timeframe_requires_source_frequency() -> None:
    """Τα metadata απαιτούνται για πραγματικό resampling."""

    source = _build_ohlc_frame(
        periods=60,
        frequency="1min",
    )

    with pytest.raises(
        ValueError,
        match="source_frequency",
    ):
        FeaturePipeline(
            features=_moving_average_config(
                timeframe=30,
                output_column="sma_30m",
            ),
        ).run(source)


def test_four_minute_source_cannot_produce_fifteen_minute_feature() -> None:
    """Η target/source διαίρεση πρέπει να είναι ακέραια."""

    with pytest.raises(
        ValueError,
        match="ακέραιο πολλαπλάσιο",
    ):
        FeatureTimeframeAdapter(
            source_frequency="4min",
            timeframe=15,
        )


def test_explicit_timeframe_must_be_larger_than_source() -> None:
    """Το None είναι ο μοναδικός τρόπος native calculation."""

    with pytest.raises(
        ValueError,
        match="αυστηρά μεγαλύτερο",
    ):
        FeatureTimeframeAdapter(
            source_frequency="30min",
            timeframe=30,
        )


def test_incomplete_target_tail_does_not_create_feature_observation() -> None:
    """Το incomplete τελευταίο candle απορρίπτεται."""

    source = _build_ohlc_frame(
        periods=65,
        frequency="1min",
    )
    result = FeaturePipeline(
        features=_moving_average_config(
            timeframe=30,
            output_column="sma_30m",
        ),
    ).run_with_context(
        source,
        source_frequency="1min",
    )

    assert result.feature_frames["30min"]["timestamp"].tolist() == [
        pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2025-01-01 00:30:00", tz="UTC"),
    ]


def test_stale_feature_expires_when_expected_update_is_missing() -> None:
    """Η τελευταία feature τιμή δεν συνεχίζει επ' αόριστον."""

    source = _build_ohlc_frame(
        periods=90,
        frequency="1min",
    )
    source = source.loc[
        source["timestamp"]
        != pd.Timestamp("2025-01-01 00:45:00", tz="UTC")
    ].reset_index(drop=True)
    result = FeaturePipeline(
        features=_moving_average_config(
            timeframe=30,
            output_column="sma_30m",
        ),
    ).run_with_context(
        source,
        source_frequency="1min",
    )
    output = result.output_frame.set_index("timestamp")

    assert pd.notna(
        output.loc[
            pd.Timestamp("2025-01-01 00:59:00", tz="UTC"),
            "sma_30m",
        ]
    )
    assert pd.isna(
        output.loc[
            pd.Timestamp("2025-01-01 01:00:00", tz="UTC"),
            "sma_30m",
        ]
    )


def test_bar_open_alignment_requires_explicit_request() -> None:
    """Το bar_open είναι διαθέσιμο μόνο με explicit alignment call."""

    source = _build_ohlc_frame(
        periods=30,
        frequency="1min",
    )
    feature_frame = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2025-01-01 00:00:00", tz="UTC"),
            ],
            "known_factor": [2.0],
        }
    )
    adapter = FeatureTimeframeAdapter(
        source_frequency="1min",
        timeframe=30,
    )

    default_aligned = adapter.align_to_source(
        source,
        feature_frame,
        feature_columns=("known_factor",),
    )
    open_aligned = adapter.align_to_source(
        source,
        feature_frame,
        feature_columns=("known_factor",),
        availability="bar_open",
    )

    assert default_aligned["known_factor"].isna().all()
    assert open_aligned.iloc[0]["known_factor"] == 2.0


def test_source_frame_is_not_modified() -> None:
    """Η multi-timeframe διαδικασία δεν μεταβάλλει το caller frame."""

    source = _build_ohlc_frame(
        periods=65,
        frequency="1min",
    )
    source_snapshot = source.copy(deep=True)

    FeaturePipeline(
        features=_moving_average_config(
            timeframe=30,
            output_column="sma_30m",
        ),
    ).run(
        source,
        source_frequency="1min",
    )

    pd.testing.assert_frame_equal(
        source,
        source_snapshot,
    )
