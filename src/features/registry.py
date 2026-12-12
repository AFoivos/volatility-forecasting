"""List of available features and their dependencies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.features.returns import CANONICAL_RETURN_COLUMNS


@dataclass(frozen=True)
class FeatureMetadata:
    """Description of a feature."""

    family: str
    dependencies: tuple[str, ...] = ()
    default_config: dict[str, Any] | None = None


FEATURE_REGISTRY: dict[str, FeatureMetadata] = {
    "simple_return": FeatureMetadata(
        family="returns",
        default_config={
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [{"col": CANONICAL_RETURN_COLUMNS["simple"]}],
                }
            ]
        },
    ),
    "log_return": FeatureMetadata(
        family="returns",
        default_config={
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [{"col": CANONICAL_RETURN_COLUMNS["log"]}],
                }
            ]
        },
    ),
    "cumulative_return": FeatureMetadata(
        family="returns",
        dependencies=("simple_return",),
        default_config={
            "instances": [
                {
                    "input": "simple_return",
                    "timeframe": None,
                    "outputs": [{"col": "cumulative_return"}],
                }
            ]
        },
    ),
    "moving_average": FeatureMetadata(
        family="trend",
        default_config={
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [{"kind": "sma", "period": 20, "col": "sma_close_20"}],
                }
            ]
        },
    ),
    "rolling_volatility": FeatureMetadata(
        family="volatility",
        dependencies=("log_return",),
        default_config={
            "instances": [
                {
                    "input": "log_return",
                    "timeframe": None,
                    "outputs": [{"window": 48, "col": "rolling_volatility"}],
                }
            ]
        },
    ),
    "intraday_volatility_seasonality": FeatureMetadata(
        family="volatility",
        dependencies=("log_return",),
        default_config={
            "instances": [
                {
                    "input": "log_return",
                    "timestamp": "timestamp",
                    "timeframe": None,
                    "outputs": [
                        {
                            "col": "adjusted_log_return",
                            "factor_col": ("intraday_volatility_factor"),
                            "slot_minutes": 30,
                            "fit_before": None,
                        }
                    ],
                }
            ]
        },
    ),
    "directional_context": FeatureMetadata(
        family="direction",
        dependencies=("log_return",),
        default_config={
            "instances": [
                {
                    "return_input": "log_return",
                    "open": "open",
                    "high": "high",
                    "low": "low",
                    "close": "close",
                    "timeframe": None,
                    "outputs": [
                        {"kind": "rolling_return", "period": 1, "col": "directional_return_1"},
                        {"kind": "rolling_return", "period": 4, "col": "directional_return_4"},
                        {"kind": "candle_body_fraction", "col": "candle_body_fraction"},
                        {"kind": "close_location_value", "col": "close_location_value"},
                        {
                            "kind": "prior_range_position",
                            "period": 12,
                            "col": "prior_range_position_12",
                        },
                    ],
                }
            ]
        },
    ),
    "price_structure": FeatureMetadata(
        family="direction",
        default_config={
            "instances": [
                {
                    "return_type": "log",
                    "timeframe": None,
                    "outputs": [
                        {
                            "kind": "trend_return",
                            "trend_period": 8,
                            "recent_period": 4,
                            "col": "trend_return",
                        },
                        {
                            "kind": "trend_efficiency",
                            "trend_period": 8,
                            "recent_period": 4,
                            "col": "trend_efficiency",
                        },
                        {
                            "kind": "pullback_depth",
                            "trend_period": 8,
                            "recent_period": 4,
                            "min_efficiency": 0.5,
                            "col": "pullback_depth",
                        },
                        {
                            "kind": "range_compression",
                            "trend_period": 8,
                            "recent_period": 4,
                            "col": "range_compression",
                        },
                    ],
                }
            ]
        },
    ),
    "signed_efficiency_ratio": FeatureMetadata(
        family="trend",
        default_config={
            "instances": [
                {
                    "return_type": "log",
                    "timeframe": None,
                    "outputs": [{"period": 12, "col": "signed_efficiency_ratio_12"}],
                }
            ]
        },
    ),
}


def get_feature_metadata(feature_name: str) -> FeatureMetadata:
    """Return the metadata of a feature."""
    if feature_name not in FEATURE_REGISTRY:
        available_features = sorted(FEATURE_REGISTRY.keys())

        raise KeyError(
            f"Unknown feature {feature_name!r}. Available features: {available_features}"
        )

    return FEATURE_REGISTRY[feature_name]


__all__ = ["FEATURE_REGISTRY", "FeatureMetadata", "get_feature_metadata"]
