"""Έλεγχοι quote mapping και backward compatibility του registry."""

import pandas as pd
import pytest

from src.data.quote_ohlc import QuoteOHLCAdapter
from src.data.registry import get_dataset_metadata


def test_bid_mapping_preserves_originals_and_does_not_mutate() -> None:
    source = pd.DataFrame({
        "bid_open": [10.0], "bid_high": [12.0],
        "bid_low": [9.0], "bid_close": [11.0],
        "open": [999.0], "ask_close": [11.2],
    })
    before = source.copy(deep=True)
    result = QuoteOHLCAdapter("bid").transform(source)
    pd.testing.assert_frame_equal(source, before)
    assert result["open"].iloc[0] == 10.0
    assert result["close"].iloc[0] == 11.0
    assert result["ask_close"].iloc[0] == 11.2


def test_missing_quote_columns_and_invalid_basis_fail() -> None:
    with pytest.raises(ValueError, match="Missing quote"):
        QuoteOHLCAdapter("bid").transform(pd.DataFrame({"bid_close": [1.0]}))
    with pytest.raises(ValueError, match="Unsupported"):
        QuoteOHLCAdapter("unknown")


def test_new_registry_entries_do_not_replace_old_timeframes() -> None:
    for dataset in ("eurusd_1h_bid_ask", "xauusd_1h_bid_ask"):
        metadata = get_dataset_metadata(dataset)
        assert metadata.expected_frequency == "1h"
        assert metadata.price_basis == "bid"
    assert get_dataset_metadata("eurusd_30m").expected_frequency == "30min"
    assert get_dataset_metadata("eurusd_30m").price_basis == "native"
