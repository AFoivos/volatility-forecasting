"""Έλεγχοι για τα defaults του feature registry.

Το registry δεν είναι απλώς ένας κατάλογος ονομάτων. Αποτελεί τη
μοναδική πηγή αλήθειας για το configuration που χρησιμοποιείται όταν
ο caller ζητά ένα feature με κενό dictionary:

    features = {
        "log_return": {},
    }

Οι έλεγχοι αυτού του module προστατεύουν τρεις αρχιτεκτονικές εγγυήσεις:

1. κάθε καταχωρισμένο feature έχει πλήρες default configuration,
2. κάθε default instance δηλώνει ρητά ``timeframe=None``,
3. το intraday seasonality δεν επινοεί training boundary που θα
   μπορούσε να προκαλέσει look-ahead bias.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from src.features import FeaturePipeline
from src.features.registry import FEATURE_REGISTRY


def _build_source_frame(rows: int = 100) -> pd.DataFrame:
    """Δημιουργεί μικρό, ταξινομημένο και timezone-aware OHLC dataset.

    Το synthetic frame είναι αρκετά μεγάλο ώστε να εκτελούνται τα
    υπάρχοντα defaults, συμπεριλαμβανομένου του rolling window των
    48 παρατηρήσεων. Δεν προσομοιώνει πραγματική αγορά· χρησιμοποιείται
    αποκλειστικά για contract tests του configuration.
    """

    timestamps = pd.date_range(
        "2024-01-01",
        periods=rows,
        freq="30min",
        tz="UTC",
    )
    base_price = pd.Series(
        100.0 + np.arange(rows, dtype=float) * 0.1,
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": base_price,
            "high": base_price + 0.2,
            "low": base_price - 0.2,
            "close": base_price + 0.1,
            "volume": np.full(rows, 1.0),
        },
    )


def test_every_registered_feature_has_non_empty_default_config() -> None:
    """Κάθε registered feature πρέπει να έχει usable default structure."""

    for feature_name, metadata in FEATURE_REGISTRY.items():
        assert isinstance(metadata.default_config, dict), feature_name
        assert metadata.default_config, feature_name
        assert metadata.default_config.get("instances"), feature_name


def test_every_default_instance_declares_native_timeframe() -> None:
    """Κάθε default instance πρέπει να δηλώνει ``timeframe=None``."""

    for feature_name, metadata in FEATURE_REGISTRY.items():
        assert metadata.default_config is not None
        instances = metadata.default_config["instances"]

        for instance in instances:
            assert "timeframe" in instance, feature_name
            assert instance["timeframe"] is None, feature_name


@pytest.mark.parametrize(
    "feature_name",
    [
        "simple_return",
        "log_return",
        "cumulative_return",
        "moving_average",
        "rolling_volatility",
        "directional_context",
        "signed_efficiency_ratio",
    ],
)
def test_executable_defaults_run_on_native_timeframe(
    feature_name: str,
) -> None:
    """Τα γενικά defaults πρέπει να εκτελούνται χωρίς override."""

    source_frame = _build_source_frame()

    result = FeaturePipeline(
        features={
            feature_name: {},
        },
    ).run_with_context(
        source_frame,
        source_frequency="30min",
    )

    assert len(result.output_frame) == len(source_frame)


def test_intraday_default_is_complete_but_requires_fit_boundary() -> None:
    """Το intraday default πρέπει να απορρίπτει άγνωστο train boundary."""

    metadata = FEATURE_REGISTRY[
        "intraday_volatility_seasonality"
    ]
    assert metadata.default_config is not None

    config = deepcopy(metadata.default_config)
    instance = config["instances"][0]
    output = instance["outputs"][0]

    assert instance["input"] == "log_return"
    assert instance["timestamp"] == "timestamp"
    assert instance["timeframe"] is None
    assert output["col"] == "adjusted_log_return"
    assert output["factor_col"] == "intraday_volatility_factor"
    assert output["slot_minutes"] == 30
    assert output["fit_before"] is None

    with pytest.raises(ValueError, match="fit_before"):
        FeaturePipeline(
            features={
                "intraday_volatility_seasonality": {},
            },
        ).run_with_context(
            _build_source_frame(),
            source_frequency="30min",
        )


def test_signed_efficiency_ratio_default_uses_return_type() -> None:
    """Το SER default πρέπει να επιλέγει logical return type."""

    metadata = FEATURE_REGISTRY["signed_efficiency_ratio"]
    assert metadata.default_config is not None

    instance = metadata.default_config["instances"][0]

    assert instance["return_type"] == "log"
    assert "input" not in instance
    assert instance["timeframe"] is None
    assert instance["outputs"] == [
        {
            "period": 12,
            "col": "signed_efficiency_ratio_12",
        },
    ]
