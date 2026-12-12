"""
Public API του feature-engineering package.

Το package εκθέτει τα βασικά components που χρειάζεται
ο υπόλοιπος κώδικας και τα research notebooks.

Οι callers δεν χρειάζεται να γνωρίζουν την εσωτερική
οργάνωση των feature modules.
"""

from src.features.pipeline import (
    FeaturePipeline,
    FeaturePipelineResult,
)
from src.features.registry import (
    FeatureMetadata,
    get_feature_metadata,
)
from src.features.timeframe import (
    FeatureAvailability,
    FeatureTimeframe,
    FeatureTimeframeAdapter,
)
from src.features.returns import (
    CANONICAL_RETURN_COLUMNS,
    SUPPORTED_RETURN_TYPES,
    ReturnCalculator,
    ReturnType,
    get_canonical_return_column,
)
from src.features.moving_averages import (
    SUPPORTED_MOVING_AVERAGE_KINDS,
    MovingAverageCalculator,
)
from src.features.volatility import VolatilityCalculator
from src.features.intraday_seasonality import (
    IntradaySeasonalityProfile,
    IntradayVolatilitySeasonalityCalculator,
)
from src.features.directional_context import (
    SUPPORTED_DIRECTIONAL_CONTEXT_KINDS,
    DirectionalContextCalculator,
)
from src.features.signed_efficiency_ratio import (
    SignedEfficiencyRatioCalculator,
)
from src.features.price_structure import (
    PriceStructureCalculator,
    SUPPORTED_PRICE_STRUCTURE_KINDS,
)


__all__ = [
    "CANONICAL_RETURN_COLUMNS",
    "FeatureAvailability",
    "FeatureMetadata",
    "FeaturePipeline",
    "FeaturePipelineResult",
    "FeatureTimeframe",
    "FeatureTimeframeAdapter",
    "DirectionalContextCalculator",
    "MovingAverageCalculator",
    "ReturnCalculator",
    "ReturnType",
    "SignedEfficiencyRatioCalculator",
    "PriceStructureCalculator",
    "SUPPORTED_PRICE_STRUCTURE_KINDS",
    "SUPPORTED_MOVING_AVERAGE_KINDS",
    "SUPPORTED_RETURN_TYPES",
    "SUPPORTED_DIRECTIONAL_CONTEXT_KINDS",
    "get_feature_metadata",
    "get_canonical_return_column",
    "VolatilityCalculator",
    "IntradaySeasonalityProfile",
    "IntradayVolatilitySeasonalityCalculator",
]
