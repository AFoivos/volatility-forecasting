"""
Registry των features.

Το module αυτό αποτελεί το κεντρικό registry των διαθέσιμων
feature families του project.

Βασική αρχή
-----------
Το registry περιγράφει:

- ποια feature families υπάρχουν,
- σε ποια οικογένεια ανήκουν,
- από ποια άλλα features εξαρτώνται,
- ποιο είναι το default runtime configuration τους.

Το registry ΔΕΝ:

- υπολογίζει features,
- υλοποιεί μαθηματικούς τύπους,
- εκτελεί transforms,
- αποφασίζει τη σειρά execution.

Αυτές οι ευθύνες παραμένουν χωρισμένες:

FeatureRegistry
    -> metadata / dependencies / defaults

FeatureCalculator
    -> mathematical implementation

FeaturePipeline
    -> orchestration / dependency resolution / runtime configuration


Runtime ρύθμιση
---------------------
Τα feature outputs δεν είναι πλέον απαραίτητα στατικά.

Για παράδειγμα, η υπάρχουσα moving-average family μπορεί να
ζητηθεί περισσότερες από μία φορές και σε διαφορετικά timeframes:

    {
        "moving_average": {
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [
                        {
                            "kind": "ema",
                            "period": 20,
                            "col": "ema_close_20",
                        },
                        {
                            "kind": "ema",
                            "period": 50,
                            "col": "ema_close_50",
                        },
                    ],
                },
                {
                    "input": "close",
                    "timeframe": 30,
                    "outputs": [
                        {
                            "kind": "ema",
                            "period": 20,
                            "col": "ema_close_30m_20",
                        },
                    ],
                },
            ],
        },
    }

Άρα το registry δεν μπορεί να θεωρεί ότι κάθε feature έχει
ένα μοναδικό, στατικό output_column.

Το output naming αποτελεί runtime configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.features.returns import CANONICAL_RETURN_COLUMNS


@dataclass(frozen=True)
class FeatureMetadata:
    """
    Metadata που περιγράφουν μία registered feature family.

    Παράμετροι
    ----------
    family : str
        Η ευρύτερη οικογένεια στην οποία ανήκει το feature.

        Παραδείγματα:

        - "returns"
        - "trend"
        - "volatility"
        - "momentum"

    dependencies : tuple[str, ...]
        Άλλα registered features που πρέπει να υπολογιστούν
        πριν από το συγκεκριμένο feature.

        Παράδειγμα:

            cumulative_return
                ↓
            simple_return

        Default:
        ()

    default_config : dict[str, Any]
        Το default runtime configuration του feature.

        Χρησιμοποιείται κυρίως όταν ένα feature εισάγεται
        αυτόματα ως dependency αλλά ο caller δεν το έχει
        δηλώσει explicit στο configuration.

        Παράδειγμα:

            features = {
                "cumulative_return": {},
            }

        Το dependency resolver προσθέτει:

            simple_return

        και το pipeline μπορεί τότε να χρησιμοποιήσει
        το registered default configuration του simple_return.

    Σημειώσεις
    -----
    Το FeatureMetadata δεν περιέχει mathematical implementation.

    Επίσης δεν θεωρεί ότι υπάρχει μία μοναδική output column.
    Τα outputs καθορίζονται από το runtime configuration.
    """

    family: str
    dependencies: tuple[str, ...] = ()
    default_config: dict[str, Any] | None = None


# ---------------------------------------------------------------------
# Registry features
# ---------------------------------------------------------------------
#
# Το registry είναι η single source of truth για τα logical
# feature names που αναγνωρίζει το framework.
#
# Το configuration ακολουθεί από τώρα το γενικό schema:
#
# feature
#     ↓
# instances
#     ↓
# optional timeframe ανά instance
#     ↓
# input ανά instance
#     ↓
# outputs
#
# Το timeframe ανήκει στο instance και όχι στο feature family ή
# σε κάθε output. Έτσι ένα feature μπορεί να υπολογιστεί στο
# native dataset timeframe και ταυτόχρονα σε ένα ή περισσότερα
# μεγαλύτερα timeframes.
#
#     timeframe=None
#         -> native dataset frequency
#
#     timeframe=30
#         -> resampling του συγκεκριμένου instance σε 30 λεπτά
#
# Αυτό το schema μπορεί αργότερα να επεκταθεί φυσικά με:
#
# outputs
#     ↓
# transforms
#
FEATURE_REGISTRY: dict[str, FeatureMetadata] = {

    "simple_return": FeatureMetadata(
        family="returns",
        default_config={
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [
                        {
                            "col": CANONICAL_RETURN_COLUMNS["simple"],
                        },
                    ],
                },
            ],
        },
    ),

    "log_return": FeatureMetadata(
        family="returns",
        default_config={
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [
                        {
                            "col": CANONICAL_RETURN_COLUMNS["log"],
                        },
                    ],
                },
            ],
        },
    ),

    "cumulative_return": FeatureMetadata(
        family="returns",
        dependencies=(
            "simple_return",
        ),
        default_config={
            "instances": [
                {
                    "input": "simple_return",
                    "timeframe": None,
                    "outputs": [
                        {
                            "col": "cumulative_return",
                        },
                    ],
                },
            ],
        },
    ),

    "moving_average": FeatureMetadata(
        family="trend",
        default_config={
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [
                        {
                            "kind": "sma",
                            "period": 20,
                            "col": "sma_close_20",
                        },
                    ],
                },
            ],
        },
    ),
    "rolling_volatility": FeatureMetadata(
        family="volatility",
        dependencies=(
            "log_return",
        ),
        default_config={
            "instances": [
                {
                    "input": "log_return",
                    "timeframe": None,
                    "outputs": [
                        {
                            "window": 48,
                            "col": "rolling_volatility",
                        },
                    ],
                },
            ],
        },
    ),
    "intraday_volatility_seasonality": FeatureMetadata(
        family="volatility",
        dependencies=(
            "log_return",
        ),
        default_config={
            "instances": [
                {
                    "input": "log_return",
                    "timestamp": "timestamp",
                    "timeframe": None,
                    "outputs": [
                        {
                            "col": "adjusted_log_return",
                            "factor_col": (
                                "intraday_volatility_factor"
                            ),
                            "slot_minutes": 30,
                            # Δεν υπάρχει μία καθολικά ασφαλής
                            # training boundary. Ο caller πρέπει
                            # να δηλώσει το τέλος της training
                            # περιόδου του συγκεκριμένου πειράματος.
                            # Το pipeline απορρίπτει σκόπιμα το None.
                            "fit_before": None,
                        },
                    ],
                },
            ],
        },
    ),
    "directional_context": FeatureMetadata(
        family="direction",
        dependencies=(
            "log_return",
        ),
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
                        {
                            "kind": "rolling_return",
                            "period": 1,
                            "col": "directional_return_1",
                        },
                        {
                            "kind": "rolling_return",
                            "period": 4,
                            "col": "directional_return_4",
                        },
                        {
                            "kind": "candle_body_fraction",
                            "col": "candle_body_fraction",
                        },
                        {
                            "kind": "close_location_value",
                            "col": "close_location_value",
                        },
                        {
                            "kind": "prior_range_position",
                            "period": 12,
                            "col": "prior_range_position_12",
                        },
                    ],
                },
            ],
        },
    ),

    "price_structure": FeatureMetadata(
        family="direction",
        # Η canonical dependency επιλέγεται δυναμικά από το return_type.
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
                },
            ],
        },
    ),

    "signed_efficiency_ratio": FeatureMetadata(
        family="trend",
        # Η return dependency είναι runtime-selected και δεν μπορεί
        # να δηλωθεί στατικά ως ένα μοναδικό registered feature.
        #
        #     return_type="simple"
        #         -> simple_return
        #
        #     return_type="log"
        #         -> log_return
        #
        # Το FeaturePipeline επιλύει και, όταν λείπει, υπολογίζει την
        # canonical dependency μέσα στο σωστό timeframe branch.
        default_config={
            "instances": [
                {
                    "return_type": "log",
                    "timeframe": None,
                    "outputs": [
                        {
                            "period": 12,
                            "col": "signed_efficiency_ratio_12",
                        },
                    ],
                },
            ],
        },
    ),
}



def get_feature_metadata(
    feature_name: str,
) -> FeatureMetadata:
    """
    Επιστρέφει τα metadata ενός registered feature.

    Παράμετροι
    ----------
    feature_name : str
        Το logical feature name.

        Παράδειγμα:

            "simple_return"

            "cumulative_return"

    Επιστρέφει
    -------
    FeatureMetadata
        Τα metadata του registered feature.

    Εξαιρέσεις
    ------
    KeyError
        Αν το feature_name δεν υπάρχει στο FEATURE_REGISTRY.

    Σημειώσεις
    -----
    Οι callers πρέπει να χρησιμοποιούν αυτή τη function
    αντί να κάνουν direct assumptions πάνω στο registry.

    Έτσι το registry παραμένει centralized abstraction.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος συμμετοχής στο registry
    # -------------------------------------------------------------
    #
    # Πριν επιστρέψουμε metadata, ελέγχουμε explicit ότι
    # το logical feature name υπάρχει.
    #
    if feature_name not in FEATURE_REGISTRY:

        available_features = sorted(
            FEATURE_REGISTRY.keys()
        )

        raise KeyError(
            f"Unknown feature {feature_name!r}. "
            f"Available features: {available_features}"
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Επιστροφή metadata
    # -------------------------------------------------------------
    #
    return FEATURE_REGISTRY[
        feature_name
    ]


# ---------------------------------------------------------------------
# Μελλοντικά στάδια
# ---------------------------------------------------------------------
#
# Μελλοντικά μπορούν να προστεθούν:
#
# - rsi
# - momentum
# - rolling quantiles
# - directional market-state features
#
# χωρίς αλλαγή στη βασική registry architecture.
#
# Παράδειγμα:
#
# "rsi": FeatureMetadata(
#     family="momentum",
#     default_config={
#         "instances": [
#             {
#                 "input": "close",
#                 "timeframe": None,
#                 "outputs": [
#                     {
#                         "period": 14,
#                         "col": "rsi_close_14",
#                     },
#                 ],
#             },
#         ],
#     },
# )
#
# Τα transforms:
#
# - slope
# - distance
# - ratio
# - normalization
#
# δεν πρέπει να μπουν ως mathematical implementation εδώ.
#
# Το registry θα περιγράφει μόνο metadata/configuration.
# Η execution logic θα ανήκει σε ξεχωριστά components.


__all__ = [
    "FEATURE_REGISTRY",
    "FeatureMetadata",
    "get_feature_metadata",
]
