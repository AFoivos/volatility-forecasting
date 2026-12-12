"""
Ενορχήστρωση του feature pipeline.

Το module αυτό συντονίζει τον υπολογισμό των requested
features πάνω σε ένα ήδη prepared market dataset.

Βασική αρχή
-----------
Το FeaturePipeline είναι orchestration layer.

Δεν υλοποιεί mathematical feature logic.

Η αρχιτεκτονική είναι:

prepared DataFrame
    ↓
structured feature configuration
    ↓
requested feature families
    ↓
registry lookup
    ↓
dependency resolution
    ↓
runtime configuration resolution
    ↓
calculator dispatch
    ↓
feature-enriched DataFrame


Δομημένη ρύθμιση features
--------------------------------
Το public configuration χρησιμοποιεί nested dictionaries.

Η γενική μορφή είναι:

feature
    ↓
instances
    ↓
optional timeframe ανά instance
    ↓
input ανά instance
    ↓
outputs
    ↓
parameters ανά output
    ↓
optional transforms

Παράδειγμα:

    features = {
        "ema": {
            "instances": [
                {
                    "input": "close",
                    "timeframe": None,
                    "outputs": [
                        {
                            "period": 20,
                            "col": "ema_close_20",
                        },
                        {
                            "period": 50,
                            "col": "ema_close_50",
                        },
                    ],
                },
                {
                    "input": "open",
                    "timeframe": 30,
                    "outputs": [
                        {
                            "period": 20,
                            "col": "ema_open_20",
                        },
                    ],
                },
            ],
        },
    }

Το schema αυτό επιτρέπει:

- πολλαπλά instances του ίδιου feature family,
- διαφορετικά input columns,
- διαφορετικό timeframe ανά instance,
- πολλαπλά outputs ανά instance,
- διαφορετικές parameters ανά output,
- future transforms.


Διαχωρισμός ευθυνών
----------------------
FeatureRegistry:
    metadata / dependencies / default configuration.

Feature calculators:
    mathematical implementation.

FeaturePipeline:
    orchestration / configuration interpretation.

Notebooks:
    research choices.

Το FeaturePipeline δεν αναλαμβάνει:

- data loading,
- data validation,
- cleaning,
- timestamp handling,
- strategy logic,
- backtesting.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, cast

import pandas as pd

from src.data.transition_policy import (
    FixedFrequencyTransitionPolicy,
)
from src.features.registry import get_feature_metadata
from src.features.timeframe import (
    FeatureTimeframe,
    FeatureTimeframeAdapter,
)
from src.features.returns import (
    ReturnCalculator,
    ReturnType,
    get_canonical_return_column,
)
from src.features.moving_averages import MovingAverageCalculator
from src.features.volatility import VolatilityCalculator
from src.features.intraday_seasonality import (
    IntradayVolatilitySeasonalityCalculator,
)
from src.features.directional_context import (
    DirectionalContextCalculator,
)
from src.features.signed_efficiency_ratio import (
    SignedEfficiencyRatioCalculator,
)
from src.features.price_structure import PriceStructureCalculator


@dataclass(frozen=True)
class FeaturePipelineResult:
    """
    Περιγράφει ένα multi-timeframe feature-pipeline αποτέλεσμα.

    Παράμετροι
    ----------
    output_frame : pandas.DataFrame
        Το native source dataset εμπλουτισμένο με όλα τα requested
        feature outputs, ανεξάρτητα από τη συχνότητα υπολογισμού.

    feature_frames : dict[str, pandas.DataFrame]
        Τα πραγματικά enriched frames ανά effective frequency.

        Παράδειγμα:

            {
                "1min": frame_1m,
                "30min": frame_30m,
                "60min": frame_60m,
            }

    generated_columns_by_timeframe : dict[str, tuple[str, ...]]
        Οι requested output columns που δημιουργήθηκαν σε κάθε branch.

    source_frequency : str | None
        Η native metadata frequency που δόθηκε από τον caller.

    Σημειώσεις
    ----------
    Το ``frozen=True`` προστατεύει την αντικατάσταση των fields.
    Τα pandas DataFrames παραμένουν mutable objects από τη φύση τους,
    γι' αυτό το pipeline αποθηκεύει δικά του αντίγραφα.
    """

    output_frame: pd.DataFrame
    feature_frames: dict[str, pd.DataFrame]
    generated_columns_by_timeframe: dict[
        str,
        tuple[str, ...],
    ]
    source_frequency: str | None


@dataclass(frozen=True)
class FeaturePipeline:
    """
    High-level pipeline για runtime-configured feature calculation.

    Παράμετροι
    ----------
    features : dict[str, dict[str, Any]]
        Structured configuration των requested features.

        Παράδειγμα:

            {
                "simple_return": {
                    "instances": [
                        {
                            "input": "close",
                            "outputs": [
                                {
                                    "col": "ret_close",
                                },
                            ],
                        },
                    ],
                },
            }

        Empty configuration επιτρέπεται:

            {
                "simple_return": {},
            }

        Σε αυτή την περίπτωση χρησιμοποιείται το default_config
        από το FEATURE_REGISTRY.

    return_calculator : ReturnCalculator
        Το calculator component για return features.

        Default:
        νέο ReturnCalculator() μέσω default_factory.

    Σημειώσεις
    -----
    Το pipeline υποθέτει ότι έχει ήδη προηγηθεί DataPipeline.

    Canonical flow:

        raw data
            ↓
        DataPipeline
            ↓
        prepared DataFrame
            ↓
        FeaturePipeline
            ↓
        feature-enriched DataFrame

    Dependencies επιλύονται πριν από feature calculation.

    Αν ένα dependency δεν έχει δηλωθεί explicit στο features
    dictionary, χρησιμοποιείται το default configuration του
    από το registry.
    """

    # -----------------------------------------------------------------
    # Runtime ρύθμιση features
    # -----------------------------------------------------------------
    #
    # Το dict είναι intentionally flexible επειδή διαφορετικές
    # feature families θα έχουν διαφορετικά parameters.
    #
    # Για παράδειγμα:
    #
    # return:
    #     input / col
    #
    # EMA:
    #     period
    #
    # volatility:
    #     window / annualization
    #
    # Δεν δημιουργούμε ακόμη περίπλοκο configuration framework.
    #
    features: dict[
        str,
        dict[str, Any],
    ]

    # -----------------------------------------------------------------
    # Components υπολογισμού
    # -----------------------------------------------------------------
    #
    return_calculator: ReturnCalculator = field(
        default_factory=ReturnCalculator
    )
    
    moving_average_calculator: MovingAverageCalculator = field(
        default_factory=MovingAverageCalculator
    )
    
    volatility_calculator: VolatilityCalculator = field(
        default_factory=VolatilityCalculator
    )
    intraday_seasonality_calculator: IntradayVolatilitySeasonalityCalculator = field(
        default_factory=IntradayVolatilitySeasonalityCalculator
    )
    directional_context_calculator: DirectionalContextCalculator = field(
        default_factory=DirectionalContextCalculator
    )
    signed_efficiency_ratio_calculator: (
        SignedEfficiencyRatioCalculator
    ) = field(
        default_factory=SignedEfficiencyRatioCalculator
    )
    price_structure_calculator: PriceStructureCalculator = field(
        default_factory=PriceStructureCalculator
    )

    def run(
        self,
        df: pd.DataFrame,
        valid_transition_mask: pd.Series | None = None,
        *,
        source_frequency: str | None = None,
    ) -> pd.DataFrame:
        """
        Εκτελεί το feature pipeline και επιστρέφει native output frame.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Prepared market dataset.

        valid_transition_mask : pandas.Series | None
            Optional mask για features που υπολογίζονται στη native
            συχνότητα. Τα resampled branches δημιουργούν δικό τους
            mask στην effective frequency.

        source_frequency : str | None
            Η native frequency από το dataset metadata. Απαιτείται όταν
            έστω ένα instance δηλώνει explicit non-None ``timeframe``.

        Επιστρέφει
        -------
        pd.DataFrame
            Το native source dataset εμπλουτισμένο με τα requested
            feature outputs όλων των configured timeframes.

        Σημειώσεις
        ----------
        Η method αποτελεί το απλό public entry point. Για πρόσβαση
        στα πραγματικά feature-timeframe frames χρησιμοποιείται η
        ``run_with_context()``.
        """

        return self.run_with_context(
            df,
            valid_transition_mask=valid_transition_mask,
            source_frequency=source_frequency,
        ).output_frame

    def run_with_context(
        self,
        df: pd.DataFrame,
        valid_transition_mask: pd.Series | None = None,
        *,
        source_frequency: str | None = None,
    ) -> FeaturePipelineResult:
        """
        Εκτελεί multi-timeframe branches και διατηρεί τα branch frames.

        Τα instances ομαδοποιούνται ανά effective frequency. Κάθε frequency
        προετοιμάζεται μία φορά, ακόμη και αν περιέχει πολλά
        feature instances ή outputs.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "Το df πρέπει να είναι pandas DataFrame."
            )

        branch_configs, branch_timeframes = (
            self._build_timeframe_branches(
                source_frequency=source_frequency,
            )
        )
        self._validate_unique_requested_outputs(
            branch_configs
        )

        output_frame = df.copy()
        feature_frames: dict[str, pd.DataFrame] = {}
        generated_columns_by_timeframe: dict[
            str,
            tuple[str, ...],
        ] = {}
        legacy_native_execution = (
            len(branch_configs) == 1
            and all(
                timeframe is None
                for timeframe in branch_timeframes.values()
            )
        )

        for frequency_key, branch_features in branch_configs.items():
            requested_timeframe = branch_timeframes[
                frequency_key
            ]

            if source_frequency is None:
                adapter = None
                branch_input = df.copy()
                branch_transition_mask = valid_transition_mask
            else:
                adapter = FeatureTimeframeAdapter(
                    source_frequency=source_frequency,
                    timeframe=requested_timeframe,
                )
                branch_input = adapter.prepare_feature_frame(df)

                if adapter.resampled:
                    branch_transition_mask = (
                        FixedFrequencyTransitionPolicy(
                            expected_frequency=(
                                adapter.effective_frequency
                            ),
                        ).build_mask(branch_input)
                    )
                else:
                    branch_transition_mask = valid_transition_mask

            branch_result = self._calculate_feature_branch(
                df=branch_input,
                runtime_features=branch_features,
                valid_transition_mask=branch_transition_mask,
            )
            requested_output_columns = (
                self._collect_requested_output_columns(
                    branch_features
                )
            )

            missing_outputs = (
                set(requested_output_columns)
                - set(branch_result.columns)
            )

            if missing_outputs:
                raise ValueError(
                    "Το feature branch δεν δημιούργησε τα "
                    "δηλωμένα outputs: "
                    f"{sorted(missing_outputs)}."
                )

            feature_frames[frequency_key] = (
                branch_result.copy()
            )
            generated_columns_by_timeframe[
                frequency_key
            ] = requested_output_columns

            # Όταν δεν έχει ζητηθεί κανένα explicit timeframe,
            # διατηρούμε ακριβώς το παλαιό public behavior:
            #
            #     source columns
            #         + dependency columns
            #         + requested output columns
            #
            # Στα multi-timeframe branches επιστρέφονται στο native
            # timeline μόνο τα requested outputs, επειδή οι
            # dependency names μπορεί να συγκρούονται μεταξύ
            # διαφορετικών frequencies.
            if legacy_native_execution:
                output_frame = branch_result.copy()
            elif adapter is not None and adapter.resampled:
                output_frame = adapter.align_to_source(
                    output_frame,
                    branch_result,
                    feature_columns=requested_output_columns,
                    availability="bar_close",
                )
            else:
                for output_column in requested_output_columns:
                    output_frame[output_column] = (
                        branch_result[output_column].copy()
                    )

        return FeaturePipelineResult(
            output_frame=output_frame,
            feature_frames=feature_frames,
            generated_columns_by_timeframe=(
                generated_columns_by_timeframe
            ),
            source_frequency=source_frequency,
        )

    def _calculate_feature_branch(
        self,
        *,
        df: pd.DataFrame,
        runtime_features: dict[str, dict[str, Any]],
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        """Υπολογίζει ένα dependency-safe frequency branch."""

        result = df.copy()
        requested_features = tuple(
            runtime_features.keys()
        )
        ordered_features = self._resolve_dependencies(
            requested_features
        )

        for feature_name in ordered_features:
            feature_config = self._get_effective_config(
                feature_name,
                runtime_features=runtime_features,
            )
            result = self._apply_feature(
                df=result,
                feature_name=feature_name,
                feature_config=feature_config,
                valid_transition_mask=valid_transition_mask,
            )

        return result

    def _build_timeframe_branches(
        self,
        *,
        source_frequency: str | None,
    ) -> tuple[
        dict[str, dict[str, dict[str, Any]]],
        dict[str, FeatureTimeframe],
    ]:
        """
        Χωρίζει τα configured instances ανά effective frequency.

        Το ``timeframe`` αφαιρείται πριν από το calculator dispatch,
        επειδή αποτελεί orchestration parameter και όχι mathematical
        parameter του calculator.
        """

        branch_configs: dict[
            str,
            dict[str, dict[str, Any]],
        ] = {}
        branch_timeframes: dict[
            str,
            FeatureTimeframe,
        ] = {}

        for feature_name in self.features:
            effective_config = self._get_effective_config(
                feature_name
            )
            instances = effective_config.get("instances")

            if not isinstance(instances, list) or not instances:
                raise ValueError(
                    f"Feature {feature_name!r} must define "
                    "a non-empty 'instances' list."
                )

            shared_config = {
                key: deepcopy(value)
                for key, value in effective_config.items()
                if key != "instances"
            }

            for instance_index, instance in enumerate(
                instances,
                start=1,
            ):
                if not isinstance(instance, dict):
                    raise ValueError(
                        f"Instance {instance_index} of feature "
                        f"{feature_name!r} must be a dictionary."
                    )

                requested_timeframe = instance.get(
                    "timeframe"
                )

                if (
                    requested_timeframe is not None
                    and source_frequency is None
                ):
                    raise ValueError(
                        "Το source_frequency απαιτείται όταν "
                        f"το feature {feature_name!r}, instance "
                        f"{instance_index}, δηλώνει timeframe."
                    )

                if source_frequency is None:
                    frequency_key = "native"
                else:
                    adapter = FeatureTimeframeAdapter(
                        source_frequency=source_frequency,
                        timeframe=requested_timeframe,
                    )
                    frequency_key = (
                        adapter.effective_frequency
                    )

                branch_timeframes.setdefault(
                    frequency_key,
                    requested_timeframe,
                )

                clean_instance = deepcopy(instance)
                clean_instance.pop("timeframe", None)

                feature_branch_config = (
                    branch_configs
                    .setdefault(frequency_key, {})
                    .setdefault(
                        feature_name,
                        {
                            **deepcopy(shared_config),
                            "instances": [],
                        },
                    )
                )
                feature_branch_config[
                    "instances"
                ].append(clean_instance)

        return (
            branch_configs,
            branch_timeframes,
        )

    @staticmethod
    def _collect_requested_output_columns(
        runtime_features: dict[str, dict[str, Any]],
    ) -> tuple[str, ...]:
        """Συλλέγει τα explicit outputs των requested instances."""

        output_columns: list[str] = []

        for feature_name, feature_config in runtime_features.items():
            instances = feature_config.get("instances", [])

            for instance_index, instance in enumerate(
                instances,
                start=1,
            ):
                outputs = instance.get("outputs")

                if not isinstance(outputs, list) or not outputs:
                    raise ValueError(
                        f"Instance {instance_index} of feature "
                        f"{feature_name!r} must define "
                        "a non-empty 'outputs' list."
                    )

                for output_index, output in enumerate(
                    outputs,
                    start=1,
                ):
                    if not isinstance(output, dict):
                        raise ValueError(
                            f"Output {output_index} of feature "
                            f"{feature_name!r} must be a dictionary."
                        )

                    output_column = output.get("col")

                    if not isinstance(output_column, str):
                        raise ValueError(
                            f"Output {output_index} of feature "
                            f"{feature_name!r} must define string 'col'."
                        )

                    output_columns.append(output_column)

                    factor_column = output.get("factor_col")

                    if factor_column is not None:
                        if not isinstance(factor_column, str):
                            raise ValueError(
                                f"Output {output_index} of feature "
                                f"{feature_name!r} has invalid 'factor_col'."
                            )
                        output_columns.append(factor_column)

        return tuple(output_columns)

    def _validate_unique_requested_outputs(
        self,
        branch_configs: dict[
            str,
            dict[str, dict[str, Any]],
        ],
    ) -> None:
        """Απορρίπτει output-column collisions μεταξύ branches."""

        output_owners: dict[str, str] = {}

        for frequency_key, runtime_features in branch_configs.items():
            output_columns = self._collect_requested_output_columns(
                runtime_features
            )

            for output_column in output_columns:
                existing_owner = output_owners.get(
                    output_column
                )

                if existing_owner is not None:
                    raise ValueError(
                        f"Η output column {output_column!r} "
                        "δηλώνεται σε περισσότερα από ένα "
                        "feature branches: "
                        f"{existing_owner!r} και {frequency_key!r}."
                    )

                output_owners[
                    output_column
                ] = frequency_key

    def _get_effective_config(
        self,
        feature_name: str,
        *,
        runtime_features: (
            dict[str, dict[str, Any]]
            | None
        ) = None,
    ) -> dict[str, Any]:
        """
        Επιστρέφει το runtime configuration ενός feature.

        Παράμετροι
        ----------
        feature_name : str
            Το registered feature name.

        Επιστρέφει
        -------
        dict[str, Any]
            Το configuration που πρέπει να χρησιμοποιηθεί.

        Σημειώσεις
        -----
        Αν ο caller έχει δώσει non-empty explicit config,
        χρησιμοποιούμε αυτό.

        Αν:

            feature_name δεν υπάρχει στο self.features

        ή:

            self.features[feature_name] == {}

        χρησιμοποιούμε το registry default.

        Η deepcopy() είναι σκόπιμη επειδή τα nested dictionaries
        και lists είναι mutable.

        Δεν θέλουμε runtime code να μεταβάλει το configuration
        που βρίσκεται μέσα στο global FEATURE_REGISTRY.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ρητή αναζήτηση configuration
        # -------------------------------------------------------------
        #
        configuration_source = (
            self.features
            if runtime_features is None
            else runtime_features
        )

        explicit_config = configuration_source.get(
            feature_name
        )

        if explicit_config:

            return deepcopy(
                explicit_config
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Προεπιλεγμένο configuration του registry
        # -------------------------------------------------------------
        #
        metadata = get_feature_metadata(
            feature_name
        )

        if metadata.default_config is None:

            raise ValueError(
                "No runtime configuration provided for "
                f"feature {feature_name!r}, and the registry "
                "does not define a default_config."
            )

        return deepcopy(
            metadata.default_config
        )

    def _resolve_dependencies(
        self,
        feature_names: tuple[str, ...],
    ) -> tuple[str, ...]:
        """
        Επιστρέφει dependency-safe execution order.

        Παράμετροι
        ----------
        feature_names : tuple[str, ...]
            Τα feature names που ζητήθηκαν explicit.

        Επιστρέφει
        -------
        tuple[str, ...]
            Ordered feature names μαζί με dependencies.

        Εξαιρέσεις
        ------
        KeyError
            Αν κάποιο feature δεν είναι registered.

        ValueError
            Αν υπάρχει circular dependency.

        Σημειώσεις
        -----
        Χρησιμοποιείται depth-first dependency traversal.

        Για:

            cumulative_return
                ↓
            simple_return

        request:

            ("cumulative_return",)

        παράγεται:

            (
                "simple_return",
                "cumulative_return",
            )
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Κατάσταση επίλυσης εξαρτήσεων
        # -------------------------------------------------------------
        #
        resolved: list[str] = []

        visiting: set[str] = set()

        visited: set[str] = set()

        def visit(
            feature_name: str,
        ) -> None:
            """
            Επιλύει αναδρομικά ένα feature dependency branch.
            """

            # ---------------------------------------------------------
            # 1. Already fully resolved
            # ---------------------------------------------------------
            #
            if feature_name in visited:
                return

            # ---------------------------------------------------------
            # 2. Circular dependency detection
            # ---------------------------------------------------------
            #
            if feature_name in visiting:

                raise ValueError(
                    "Circular feature dependency detected "
                    f"at {feature_name!r}."
                )

            # ---------------------------------------------------------
            # 3. Registry lookup
            # ---------------------------------------------------------
            #
            metadata = get_feature_metadata(
                feature_name
            )

            # ---------------------------------------------------------
            # 4. Mark current recursion path
            # ---------------------------------------------------------
            #
            visiting.add(
                feature_name
            )

            # ---------------------------------------------------------
            # 5. Resolve dependencies before parent
            # ---------------------------------------------------------
            #
            for dependency in metadata.dependencies:

                visit(
                    dependency
                )

            # ---------------------------------------------------------
            # 6. Mark as fully resolved
            # ---------------------------------------------------------
            #
            visiting.remove(
                feature_name
            )

            visited.add(
                feature_name
            )

            resolved.append(
                feature_name
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Επίλυση ζητούμενων ριζών
        # -------------------------------------------------------------
        #
        for feature_name in feature_names:

            visit(
                feature_name
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Πάγωμα σειράς εκτέλεσης
        # -------------------------------------------------------------
        #
        return tuple(
            resolved
        )

    def _apply_feature(
        self,
        df: pd.DataFrame,
        feature_name: str,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Dispatches ένα feature στο κατάλληλο calculator.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το current feature-enriched DataFrame.

        feature_name : str
            Το registered logical feature name.

        feature_config : dict[str, Any]
            Το resolved runtime configuration.

        Επιστρέφει
        -------
        pd.DataFrame
            DataFrame μετά τον feature calculation.

        Εξαιρέσεις
        ------
        NotImplementedError
            Αν δεν υπάρχει execution implementation.

        Σημειώσεις
        -----
        Το registry δεν αποθηκεύει callables.

        Το pipeline παραμένει το orchestration layer
        που συνδέει feature names με calculators.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Δρομολόγηση feature απόδοσης
        # -------------------------------------------------------------
        #
        # Προς το παρόν έχουμε μία πραγματική feature family.
        #
        # Δεν δημιουργούμε generic plugin/factory abstraction
        # πριν εμφανιστεί δεύτερο πραγματικό calculator family.
        #
        return_features = {
            "simple_return",
            "log_return",
            "cumulative_return",
        }

        if feature_name in return_features:

            return self._apply_return_feature(
                df=df,
                feature_name=feature_name,
                feature_config=feature_config,
                valid_transition_mask=valid_transition_mask,
            )
        # -------------------------------------------------------------
        # Στάδιο 2: Δρομολόγηση feature κινητού μέσου
        # -------------------------------------------------------------
        #
        # Το logical feature είναι ένα:
        #
        #     moving_average
        #
        # Το συγκεκριμένο algorithm:
        #
        #     sma
        #     ema
        #     hma
        #     ...
        #
        # βρίσκεται στο runtime output configuration ως:
        #
        #     kind
        #
        if feature_name == "moving_average":

            return self._apply_moving_average_feature(
                df=df,
                feature_config=feature_config,
            )
         # -------------------------------------------------------------
        # Στάδιο 3: Δρομολόγηση feature κυλιόμενης μεταβλητότητας
        # -------------------------------------------------------------
        #
        # Το logical feature name:
        #
        #     rolling_volatility
        #
        # αντιστοιχεί στον VolatilityCalculator.
        #
        # Το pipeline δεν υπολογίζει εδώ standard deviation.
        # Απλώς προωθεί το runtime configuration στην κατάλληλη
        # μέθοδο ενορχήστρωσης.
        #
        if feature_name == "rolling_volatility":

            return self._apply_rolling_volatility_feature(
                df=df,
                feature_config=feature_config,
                    )
            
        # -------------------------------------------------------------
        # Στάδιο 4: Δρομολόγηση intraday εποχικότητας μεταβλητότητας
        # -------------------------------------------------------------
        #
        # Το logical feature:
        #
        #     intraday_volatility_seasonality
        #
        # παίρνει μία ήδη calculated return Series και αφαιρεί
        # deterministic time-of-day volatility structure.
        #
        # Το FeaturePipeline δεν εκτιμά:
        #
        #     slot volatility
        #     seasonality factors
        #
        # και δεν εφαρμόζει mathematical normalization.
        #
        # Αυτές είναι responsibilities του:
        #
        #     IntradayVolatilitySeasonalityCalculator
        #
        if feature_name == "intraday_volatility_seasonality":

            return (
                self._apply_intraday_volatility_seasonality_feature(
                    df=df,
                    feature_config=feature_config,
                )
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Δρομολόγηση directional price context
        # -------------------------------------------------------------
        if feature_name == "directional_context":

            return self._apply_directional_context_feature(
                df=df,
                feature_config=feature_config,
            )

        # -------------------------------------------------------------
        # Στάδιο 6: Δρομολόγηση signed efficiency ratio
        # -------------------------------------------------------------
        #
        # Το period δεν αποτελεί ιδιότητα του calculator.
        # Δηλώνεται σε κάθε runtime output, ώστε το ίδιο instance
        # να μπορεί να δημιουργήσει περισσότερες χρονικές κλίμακες.
        #
        if feature_name == "signed_efficiency_ratio":

            return self._apply_signed_efficiency_ratio_feature(
                df=df,
                feature_config=feature_config,
                valid_transition_mask=valid_transition_mask,
            )
      
        if feature_name == "price_structure":
            return self._apply_price_structure_feature(
                df=df,
                feature_config=feature_config,
                valid_transition_mask=valid_transition_mask,
            )

        raise NotImplementedError(
            "No calculator implementation registered "
            f"for feature {feature_name!r}."
        )
       

    def _apply_return_feature(
        self,
        df: pd.DataFrame,
        feature_name: str,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Εφαρμόζει configured instances ενός return feature.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Current DataFrame.

        feature_name : str
            Ένα από:

            - simple_return
            - log_return
            - cumulative_return

        feature_config : dict[str, Any]
            Configuration με schema:

                {
                    "instances": [
                        {
                            "input": "...",
                            "outputs": [
                                {
                                    "col": "...",
                                },
                            ],
                        },
                    ],
                }

        Επιστρέφει
        -------
        pd.DataFrame
            DataFrame μετά από όλα τα configured instances.

        Εξαιρέσεις
        ------
        ValueError
            Αν το configuration structure είναι invalid.

        NotImplementedError
            Αν ζητηθούν transforms.

        Σημειώσεις
        -----
        Παρότι τα current returns συνήθως έχουν ένα output
        ανά instance, χρησιμοποιούμε το ίδιο general schema
        που θα χρησιμοποιήσουν αργότερα indicators όπως EMA.

        Αυτό κρατά ενιαίο public configuration format.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ανάγνωση instances
        # -------------------------------------------------------------
        #
        instances = feature_config.get(
            "instances"
        )

        if not isinstance(instances, list) or not instances:

            raise ValueError(
                f"Feature {feature_name!r} must define "
                "a non-empty 'instances' list."
            )

        result = df

        # -------------------------------------------------------------
        # Στάδιο 2: Επεξεργασία κάθε ρυθμισμένου instance
        # -------------------------------------------------------------
        #
        for instance_index, instance in enumerate(
            instances,
            start=1,
        ):

            if not isinstance(instance, dict):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    f"{feature_name!r} must be a dictionary."
                )

            input_column = instance.get(
                "input"
            )

            if not isinstance(input_column, str):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    f"{feature_name!r} must define string 'input'."
                )

            outputs = instance.get(
                "outputs"
            )

            if not isinstance(outputs, list) or not outputs:

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    f"{feature_name!r} must define "
                    "a non-empty 'outputs' list."
                )

            # ---------------------------------------------------------
            # Στάδιο 3: Επεξεργασία εξόδων του τρέχοντος instance
            # ---------------------------------------------------------
            #
            for output_index, output in enumerate(
                outputs,
                start=1,
            ):

                if not isinstance(output, dict):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        f"{feature_name!r} must be a dictionary."
                    )

                output_column = output.get(
                    "col"
                )

                if not isinstance(output_column, str):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        f"{feature_name!r} must define string 'col'."
                    )

                # -----------------------------------------------------
                # Στάδιο 4: Προστασία από transform με μελλοντική πληροφορία
                # -----------------------------------------------------
                #
                # Το schema επιτρέπει να σχεδιάσουμε από τώρα:
                #
                # "transforms": [...]
                #
                # αλλά δεν θέλουμε να αγνοήσουμε silently
                # configuration που δεν έχουμε υλοποιήσει.
                #
                transforms = output.get(
                    "transforms",
                    [],
                )

                if transforms:

                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        f"Feature: {feature_name!r}, "
                        f"output: {output_column!r}."
                    )

                # -----------------------------------------------------
                # Στάδιο 5: Δρομολόγηση μαθηματικού calculator
                # -----------------------------------------------------
                #
                if feature_name == "simple_return":

                    result = (
                        self.return_calculator
                        .add_simple_returns(
                            result,
                            price_column=input_column,
                            output_column=output_column,
                            valid_transition_mask=valid_transition_mask,
                        )
                    )

                elif feature_name == "log_return":

                    result = (
                        self.return_calculator
                        .add_log_returns(
                            result,
                            price_column=input_column,
                            output_column=output_column,
                            valid_transition_mask=valid_transition_mask,
                        )
                    )

                elif feature_name == "cumulative_return":

                    result = (
                        self.return_calculator
                        .add_cumulative_returns(
                            result,
                            return_column=input_column,
                            output_column=output_column,
                        )
                    )

        return result
    
    def _apply_moving_average_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
    ) -> pd.DataFrame:
        """
        Εφαρμόζει configured moving-average instances.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το current feature-enriched DataFrame.

        feature_config : dict[str, Any]
            Runtime configuration με γενική μορφή:

                {
                    "instances": [
                        {
                            "input": "close",
                            "outputs": [
                                {
                                    "kind": "sma",
                                    "period": 20,
                                    "col": "sma_close_20",
                                },
                                {
                                    "kind": "ema",
                                    "period": 50,
                                    "col": "ema_close_50",
                                },
                            ],
                        },
                    ],
                }

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame μετά την εφαρμογή όλων των
            configured moving-average outputs.

        Εξαιρέσεις
        ------
        ValueError
            Αν το configuration structure είναι invalid.

        NotImplementedError
            Αν ζητηθούν feature transforms πριν
            υλοποιηθεί το transform layer.

        Σημειώσεις
        -----
        Το FeaturePipeline είναι υπεύθυνο για την ερμηνεία
        της γενικής configuration structure:

            instances
                ↓
            input
                ↓
            outputs

        Δεν είναι όμως υπεύθυνο για την ερμηνεία των
        mathematical parameters κάθε moving-average kind.

        Για παράδειγμα το pipeline δεν πρέπει να γνωρίζει ότι:

            KAMA
                -> fast_period
                -> slow_period

        ή ότι:

            ALMA
                -> offset
                -> sigma

        Αντίθετα, όλα τα output-specific parameters
        προωθούνται generic στον MovingAverageCalculator.

        Έτσι διατηρείται ο διαχωρισμός:

            FeaturePipeline
                -> configuration orchestration

            MovingAverageCalculator
                -> algorithm semantics / validation / mathematics
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ανάγνωση ρυθμισμένων instances
        # -------------------------------------------------------------
        #
        # Ένα instance αντιπροσωπεύει μία εφαρμογή της
        # moving-average family πάνω σε συγκεκριμένο input.
        #
        # Παράδειγμα:
        #
        #     input = "close"
        #
        # και μέσα στο ίδιο instance μπορούν να υπάρχουν:
        #
        #     SMA(close, 20)
        #     EMA(close, 20)
        #     EMA(close, 50)
        #     HMA(close, 20)
        #
        instances = feature_config.get(
            "instances"
        )

        if not isinstance(instances, list) or not instances:

            raise ValueError(
                "Feature 'moving_average' must define "
                "a non-empty 'instances' list."
            )

        result = df

        # -------------------------------------------------------------
        # Στάδιο 2: Επεξεργασία κάθε instance κινητού μέσου
        # -------------------------------------------------------------
        #
        for instance_index, instance in enumerate(
            instances,
            start=1,
        ):

            if not isinstance(instance, dict):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'moving_average' must be a dictionary."
                )

            # ---------------------------------------------------------
            # Στάδιο 3: Προσδιορισμός εισόδου instance
            # ---------------------------------------------------------
            #
            input_column = instance.get(
                "input"
            )

            if not isinstance(input_column, str):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'moving_average' must define string 'input'."
                )

            # ---------------------------------------------------------
            # Στάδιο 4: Ανάγνωση ρυθμισμένων εξόδων
            # ---------------------------------------------------------
            #
            outputs = instance.get(
                "outputs"
            )

            if not isinstance(outputs, list) or not outputs:

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'moving_average' must define "
                    "a non-empty 'outputs' list."
                )

            # ---------------------------------------------------------
            # Στάδιο 5: Επεξεργασία κάθε εξόδου
            # ---------------------------------------------------------
            #
            for output_index, output in enumerate(
                outputs,
                start=1,
            ):

                if not isinstance(output, dict):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'moving_average' must be a dictionary."
                    )

                # -----------------------------------------------------
                # Στάδιο 6: Απαιτούμενο γενικό configuration εξόδου
                # -----------------------------------------------------
                #
                # Κάθε moving-average output χρειάζεται:
                #
                #     kind
                #     period
                #     col
                #
                # Ελέγχουμε εδώ την παρουσία τους επειδή αποτελούν
                # μέρος του public FeaturePipeline schema.
                #
                # Δεν ελέγχουμε όμως τις mathematical semantics.
                #
                if "kind" not in output:

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'moving_average' must define 'kind'."
                    )

                if "period" not in output:

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'moving_average' must define 'period'."
                    )

                output_column = output.get(
                    "col"
                )

                if not isinstance(output_column, str):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'moving_average' must define string 'col'."
                    )

                kind = output[
                    "kind"
                ]

                period = output[
                    "period"
                ]

                # -----------------------------------------------------
                # Στάδιο 7: Προστασία από transform με μελλοντική πληροφορία
                # -----------------------------------------------------
                #
                # Τα transforms αποτελούν διαφορετική responsibility.
                #
                # Δεν επιτρέπουμε configuration όπως:
                #
                #     "transforms": [...]
                #
                # να αγνοηθεί silently.
                #
                transforms = output.get(
                    "transforms",
                    [],
                )

                if transforms:

                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        "Feature: 'moving_average', "
                        f"output: {output_column!r}."
                    )

                # -----------------------------------------------------
                # Στάδιο 8: Εξαγωγή παραμέτρων συγκεκριμένου αλγορίθμου
                # -----------------------------------------------------
                #
                # Το output dictionary περιέχει δύο διαφορετικά
                # είδη information:
                #
                # Pipeline-level configuration:
                #
                #     kind
                #     period
                #     col
                #     transforms
                #
                # Algorithm-specific configuration:
                #
                #     fast_period
                #     slow_period
                #     offset
                #     sigma
                #     ...
                #
                # Το pipeline αφαιρεί μόνο τα keys που ανήκουν
                # στο generic feature schema.
                #
                # Όλα τα υπόλοιπα προωθούνται στον calculator.
                #
                reserved_keys = {
                    "kind",
                    "period",
                    "col",
                    "transforms",
                }

                algorithm_parameters = {
                    key: value
                    for key, value in output.items()
                    if key not in reserved_keys
                }

                # -----------------------------------------------------
                # Στάδιο 9: Δρομολόγηση μαθηματικού calculator
                # -----------------------------------------------------
                #
                # Το pipeline δεν κάνει:
                #
                #     if kind == "kama":
                #         ...
                #
                #     if kind == "alma":
                #         ...
                #
                # επειδή αυτό θα μετέφερε mathematical knowledge
                # από τον calculator στο orchestration layer.
                #
                result = (
                    self.moving_average_calculator
                    .add_moving_average(
                        result,
                        input_column=input_column,
                        output_column=output_column,
                        kind=kind,
                        period=period,
                        **algorithm_parameters,
                    )
                )

        # -------------------------------------------------------------
        # Στάδιο 10: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result
    def _apply_rolling_volatility_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
    ) -> pd.DataFrame:
        """
        Εφαρμόζει configured rolling-volatility instances.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το current feature-enriched DataFrame.

            Σε dependency-safe execution αναμένεται να περιέχει
            ήδη το configured return input, για παράδειγμα:

                "log_return"

        feature_config : dict[str, Any]
            Runtime configuration με schema:

                {
                    "instances": [
                        {
                            "input": "log_return",
                            "outputs": [
                                {
                                    "window": 48,
                                    "col": "volatility_48",
                                },
                                {
                                    "window": 960,
                                    "col": "volatility_960",
                                },
                            ],
                        },
                    ],
                }

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame μετά την εφαρμογή όλων των configured
            rolling-volatility outputs.

        Εξαιρέσεις
        ------
        ValueError
            Αν το runtime configuration έχει invalid structure.

        NotImplementedError
            Αν ζητηθούν transforms πριν υλοποιηθεί το
            transform layer.

        Σημειώσεις
        -----
        Το FeaturePipeline χειρίζεται μόνο:

            instances
                ↓
            input
                ↓
            outputs
                ↓
            window / col

        Δεν υλοποιεί:

            dropna()
            rolling()
            std()
            reindex()

        Αυτές είναι mathematical / alignment responsibilities
        του VolatilityCalculator.

        Ο διαχωρισμός παραμένει:

            FeatureRegistry
                -> metadata / dependencies / defaults

            FeaturePipeline
                -> orchestration / configuration

            VolatilityCalculator
                -> mathematical implementation
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ανάγνωση ρυθμισμένων instances
        # -------------------------------------------------------------
        #
        # Κάθε instance αντιπροσωπεύει volatility calculations
        # πάνω σε μία συγκεκριμένη return column.
        #
        # Παράδειγμα:
        #
        #     input = "log_return"
        #
        # μπορεί να παράγει:
        #
        #     volatility_48
        #     volatility_960
        #
        instances = feature_config.get(
            "instances"
        )

        if not isinstance(instances, list) or not instances:

            raise ValueError(
                "Feature 'rolling_volatility' must define "
                "a non-empty 'instances' list."
            )

        result = df

        # -------------------------------------------------------------
        # Στάδιο 2: Επεξεργασία κάθε ρυθμισμένου instance
        # -------------------------------------------------------------
        #
        for instance_index, instance in enumerate(
            instances,
            start=1,
        ):

            if not isinstance(instance, dict):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'rolling_volatility' must be a dictionary."
                )

            # ---------------------------------------------------------
            # Στάδιο 3: Προσδιορισμός στήλης εισόδου returns
            # ---------------------------------------------------------
            #
            # Το pipeline ελέγχει ότι το configuration δηλώνει
            # string αναγνωριστικό στήλης.
            #
            # Το αν η column υπάρχει πραγματικά και αν είναι numeric
            # ελέγχεται από τον VolatilityCalculator.
            #
            input_column = instance.get(
                "input"
            )

            if not isinstance(input_column, str):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'rolling_volatility' must define string 'input'."
                )

            # ---------------------------------------------------------
            # Στάδιο 4: Ανάγνωση ρυθμισμένων εξόδων
            # ---------------------------------------------------------
            #
            outputs = instance.get(
                "outputs"
            )

            if not isinstance(outputs, list) or not outputs:

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'rolling_volatility' must define "
                    "a non-empty 'outputs' list."
                )

            # ---------------------------------------------------------
            # Στάδιο 5: Επεξεργασία κάθε ρυθμισμένης εξόδου
            # ---------------------------------------------------------
            #
            for output_index, output in enumerate(
                outputs,
                start=1,
            ):

                if not isinstance(output, dict):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'rolling_volatility' must be a dictionary."
                    )

                # -----------------------------------------------------
                # Στάδιο 6: Προσδιορισμός απαιτούμενου configuration εξόδου
                # -----------------------------------------------------
                #
                # Κάθε rolling-volatility output χρειάζεται:
                #
                #     window
                #     col
                #
                # Το pipeline ελέγχει την παρουσία αυτών των
                # πεδία configuration.
                #
                # Το calculator θα ελέγξει αν:
                #
                #     window είναι int
                #     window > 0
                #
                if "window" not in output:

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'rolling_volatility' must define 'window'."
                    )

                window = output[
                    "window"
                ]

                output_column = output.get(
                    "col"
                )

                if not isinstance(output_column, str):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'rolling_volatility' must define string 'col'."
                    )

                # -----------------------------------------------------
                # Στάδιο 7: Προστασία από transform με μελλοντική πληροφορία
                # -----------------------------------------------------
                #
                # Όπως και στα υπόλοιπα feature families, δεν
                # αγνοούμε silently transforms που δεν έχουν
                # υλοποιηθεί.
                #
                transforms = output.get(
                    "transforms",
                    [],
                )

                if transforms:

                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        "Feature: 'rolling_volatility', "
                        f"output: {output_column!r}."
                    )

                # -----------------------------------------------------
                # Στάδιο 8: Δρομολόγηση μαθηματικού calculator
                # -----------------------------------------------------
                #
                # Εδώ ολοκληρώνεται η responsibility του pipeline.
                #
                # Προωθούμε:
                #
                #     input column
                #     output column
                #     rolling window
                #
                # στον mathematical calculator.
                #
                result = (
                    self.volatility_calculator
                    .add_rolling_volatility(
                        result,
                        return_column=input_column,
                        output_column=output_column,
                        window=window,
                    )
                )

        # -------------------------------------------------------------
        # Στάδιο 9: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result
    
    def _apply_directional_context_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
    ) -> pd.DataFrame:
        """
        Εφαρμόζει configured directional-context instances.

        Το pipeline ελέγχει τη runtime δομή και δρομολογεί κάθε
        instance στον ``DirectionalContextCalculator``. Οι μαθηματικοί
        τύποι δεν υλοποιούνται στο orchestration layer.
        """

        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Το feature 'directional_context' πρέπει να δηλώνει "
                "μη κενή λίστα 'instances'."
            )

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Το instance {instance_index} του feature "
                    "'directional_context' πρέπει να είναι dictionary."
                )

            configured_columns = {
                "return_input": instance.get("return_input"),
                "open": instance.get("open"),
                "high": instance.get("high"),
                "low": instance.get("low"),
                "close": instance.get("close"),
            }

            for key, column_name in configured_columns.items():
                if not isinstance(column_name, str) or not column_name.strip():
                    raise ValueError(
                        f"Το instance {instance_index} του feature "
                        "'directional_context' πρέπει να δηλώνει μη κενό "
                        f"string {key!r}."
                    )

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Το instance {instance_index} του feature "
                    "'directional_context' πρέπει να δηλώνει "
                    "μη κενή λίστα 'outputs'."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Το output {output_index} του feature "
                        "'directional_context' πρέπει να είναι dictionary."
                    )

                if output.get("transforms"):
                    raise NotImplementedError(
                        "Τα feature transforms δεν έχουν υλοποιηθεί ακόμη. "
                        "Feature 'directional_context', output "
                        f"{output.get('col')!r}."
                    )

            result = (
                self.directional_context_calculator
                .add_directional_context(
                    result,
                    return_column=configured_columns["return_input"],
                    open_column=configured_columns["open"],
                    high_column=configured_columns["high"],
                    low_column=configured_columns["low"],
                    close_column=configured_columns["close"],
                    outputs=outputs,
                )
            )

        return result

    def _apply_signed_efficiency_ratio_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        """
        Εφαρμόζει configured signed-efficiency-ratio instances.

        Το pipeline ερμηνεύει μόνο τη γενική runtime δομή:

            instances
                ↓
            return_type
                ↓
            outputs
                ↓
            period / col

        Ο μαθηματικός υπολογισμός και η validation των output-specific
        παραμέτρων παραμένουν στον
        ``SignedEfficiencyRatioCalculator``.
        """

        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Το feature 'signed_efficiency_ratio' πρέπει να "
                "δηλώνει μη κενή λίστα 'instances'."
            )

        result = df

        for instance_index, instance in enumerate(
            instances,
            start=1,
        ):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Το instance {instance_index} του feature "
                    "'signed_efficiency_ratio' πρέπει να είναι dictionary."
                )

            raw_return_type = instance.get("return_type")
            get_canonical_return_column(raw_return_type)
            return_type = cast(ReturnType, raw_return_type)

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Το instance {instance_index} του feature "
                    "'signed_efficiency_ratio' πρέπει να δηλώνει "
                    "μη κενή λίστα 'outputs'."
                )

            for output_index, output in enumerate(
                outputs,
                start=1,
            ):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Το output {output_index} του feature "
                        "'signed_efficiency_ratio' πρέπει να είναι "
                        "dictionary."
                    )

                if output.get("transforms"):
                    raise NotImplementedError(
                        "Τα feature transforms δεν έχουν υλοποιηθεί "
                        "ακόμη. Feature 'signed_efficiency_ratio', "
                        f"output {output.get('col')!r}."
                    )

            result = self._ensure_canonical_return_dependency(
                result,
                return_type=return_type,
                valid_transition_mask=valid_transition_mask,
            )

            result = (
                self.signed_efficiency_ratio_calculator
                .add_signed_efficiency_ratio(
                    result,
                    return_type=return_type,
                    outputs=outputs,
                )
            )

        return result

    def _apply_price_structure_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        """Επιλύει την return dependency και δρομολογεί τα structure outputs."""
        instances = feature_config.get("instances")
        if not isinstance(instances, list) or not instances:
            raise ValueError("Το price_structure απαιτεί μη κενή λίστα instances.")

        result = df
        for instance in instances:
            if not isinstance(instance, dict):
                raise TypeError("Κάθε price_structure instance πρέπει να είναι dictionary.")
            if set(instance) != {"return_type", "outputs"}:
                raise ValueError(
                    "Μετά την επίλυση του timeframe, κάθε price_structure "
                    "instance απαιτεί μόνο return_type και outputs."
                )

            raw_return_type = instance["return_type"]
            get_canonical_return_column(raw_return_type)
            return_type = cast(ReturnType, raw_return_type)
            outputs = instance["outputs"]
            if not isinstance(outputs, list) or not outputs:
                raise ValueError("Το price_structure απαιτεί μη κενή λίστα outputs.")

            result = self._ensure_canonical_return_dependency(
                result,
                return_type=return_type,
                valid_transition_mask=valid_transition_mask,
            )
            result = self.price_structure_calculator.add_price_structure(
                result,
                return_type=return_type,
                outputs=outputs,
                valid_transition_mask=valid_transition_mask,
            )

        return result

    def _ensure_canonical_return_dependency(
        self,
        df: pd.DataFrame,
        *,
        return_type: ReturnType,
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        """
        Υπολογίζει την επιλεγμένη canonical return μόνο όταν λείπει.

        Η runtime επιλογή ``return_type`` καθορίζει δυναμικά την
        πραγματική dependency:

            "simple"
                -> simple_return

            "log"
                -> log_return

        Αν η canonical column υπάρχει ήδη, επιστρέφεται το ίδιο frame
        χωρίς επανυπολογισμό. Έτσι ένα upstream, ήδη validated return
        feature δεν αντικαθίσταται σιωπηρά.

        Αν λείπει, το pipeline τη δημιουργεί από το ``close`` μέσω του
        υπάρχοντος ``ReturnCalculator`` και εφαρμόζει το ίδιο
        fixed-frequency transition mask του τρέχοντος timeframe branch.
        """

        return_column = get_canonical_return_column(return_type)

        if return_column in df.columns:
            return df

        if return_type == "simple":
            return self.return_calculator.add_simple_returns(
                df,
                price_column="close",
                output_column=return_column,
                valid_transition_mask=valid_transition_mask,
            )

        if return_type == "log":
            return self.return_calculator.add_log_returns(
                df,
                price_column="close",
                output_column=return_column,
                valid_transition_mask=valid_transition_mask,
            )

        raise RuntimeError(
            "Μη προσβάσιμο branch μετά από return-type validation."
        )

    def _apply_intraday_volatility_seasonality_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
    ) -> pd.DataFrame:
        """
        Εφαρμόζει configured intraday-volatility seasonality instances.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το current feature-enriched DataFrame.

            Σε dependency-safe execution αναμένεται να περιέχει
            ήδη το configured return input, συνήθως:

                "log_return"

            επειδή το registry δηλώνει dependency:

                intraday_volatility_seasonality
                    ↓
                log_return

        feature_config : dict[str, Any]
            Runtime configuration με schema:

                {
                    "instances": [
                        {
                            "input": "log_return",
                            "timestamp": "timestamp",
                            "outputs": [
                                {
                                    "col": "adjusted_log_return",
                                    "slot_minutes": 30,
                                    "fit_before": test_start,
                                },
                            ],
                        },
                    ],
                }

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame με τα configured
            seasonality-adjusted return outputs.

        Εξαιρέσεις
        ------
        ValueError
            Αν το runtime configuration έχει invalid structure.

        NotImplementedError
            Αν ζητηθούν transforms πριν υλοποιηθεί το
            generic transform layer.

        Σημειώσεις
        -----
        Το FeaturePipeline αναλαμβάνει μόνο την orchestration:

            instances
                ↓
            return input
                ↓
            timestamp input
                ↓
            outputs
                ↓
            runtime parameters
                ↓
            calculator dispatch

        Δεν υλοποιεί τον seasonality calculation.

        Για κάθε output, ο calculator εκτελεί conceptually:

            training observations
                ↓
            slot volatility estimation
                ↓
            fixed seasonality factors
                ↓
            full-series transformation

        με:

                             r_t
            r_adjusted,t = ----------------
                            factor_{slot(t)}

        Το ``fit_before`` είναι explicit runtime configuration
        επειδή το fitting boundary αποτελεί research / leakage
        policy και δεν πρέπει να επιλέγεται κρυφά από το calculator
        ή από το registry.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ανάγνωση ρυθμισμένων instances
        # -------------------------------------------------------------
        #
        # Κάθε instance αντιπροσωπεύει seasonality adjustment
        # πάνω σε μία συγκεκριμένη return input Series.
        #
        # Παράδειγμα:
        #
        #     input = "log_return"
        #     timestamp = "timestamp"
        #
        instances = feature_config.get(
            "instances"
        )

        if not isinstance(
            instances,
            list,
        ) or not instances:

            raise ValueError(
                "Feature 'intraday_volatility_seasonality' must "
                "define a non-empty 'instances' list."
            )

        result = df

        # -------------------------------------------------------------
        # Στάδιο 2: Επεξεργασία κάθε ρυθμισμένου instance
        # -------------------------------------------------------------
        #
        for instance_index, instance in enumerate(
            instances,
            start=1,
        ):

            if not isinstance(
                instance,
                dict,
            ):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must be "
                    "a dictionary."
                )

            # ---------------------------------------------------------
            # Στάδιο 3: Προσδιορισμός εισόδου returns
            # ---------------------------------------------------------
            #
            # Το primary feature input είναι ήδη calculated
            # στήλη returns.
            #
            return_column = instance.get(
                "input"
            )

            if not isinstance(
                return_column,
                str,
            ):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must "
                    "define string 'input'."
                )

            # ---------------------------------------------------------
            # Στάδιο 4: Προσδιορισμός εισόδου timestamp
            # ---------------------------------------------------------
            #
            # Η timestamp column αποτελεί auxiliary input του
            # υπολογισμό εποχικότητας.
            #
            # Δεν είναι mathematical return input, αλλά απαιτείται
            # ώστε κάθε observation να αντιστοιχιστεί σε
            # deterministic time-of-day slot.
            #
            timestamp_column = instance.get(
                "timestamp"
            )

            if not isinstance(
                timestamp_column,
                str,
            ):

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must "
                    "define string 'timestamp'."
                )

            # ---------------------------------------------------------
            # Στάδιο 5: Ανάγνωση ρυθμισμένων εξόδων
            # ---------------------------------------------------------
            #
            outputs = instance.get(
                "outputs"
            )

            if not isinstance(
                outputs,
                list,
            ) or not outputs:

                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must "
                    "define a non-empty 'outputs' list."
                )

            # ---------------------------------------------------------
            # Στάδιο 6: Επεξεργασία κάθε ρυθμισμένης εξόδου
            # ---------------------------------------------------------
            #
            for output_index, output in enumerate(
                outputs,
                start=1,
            ):

                if not isinstance(
                    output,
                    dict,
                ):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "be a dictionary."
                    )

                # -----------------------------------------------------
                # Στάδιο 7: Προσδιορισμός στήλης εξόδου
                # -----------------------------------------------------
                #
                output_column = output.get(
                    "col"
                )

                if not isinstance(
                    output_column,
                    str,
                ):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "define string 'col'."
                    )
                # -----------------------------------------------------
                # Στάδιο 8: Προσδιορισμός στήλης εξόδου factor
                # -----------------------------------------------------
                #
                # Το adjusted return δεν είναι το μοναδικό reusable output
                # της seasonality transformation.
                #
                # Χρειαζόμαστε επίσης τον fitted factor που εφαρμόστηκε
                # σε κάθε observation, ώστε downstream volatility models
                # να μπορούν να επιστρέψουν από adjusted variance στα
                # αρχικές μονάδες returns.
                #
                # Αν:
                #
                #     r_adjusted,t
                #     =
                #     r_t / factor_t
                #
                # τότε:
                #
                #     Var(r_t)
                #     =
                #     factor_t²
                #     *
                #     Var(r_adjusted,t)
                #
                factor_column = output.get(
                    "factor_col"
                )

                if not isinstance(
                    factor_column,
                    str,
                ):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "define string 'factor_col'."
                    )

                # -----------------------------------------------------
                # Στάδιο 9: Απαίτηση ρητής ρύθμισης slot
                # -----------------------------------------------------
                #
                # Δεν θέλουμε το pipeline να υποθέτει ότι όλα τα
                # datasets είναι 30-minute data.
                #
                # Το slot_minutes αποτελεί experiment configuration.
                #
                if "slot_minutes" not in output:

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "define 'slot_minutes'."
                    )

                slot_minutes = output[
                    "slot_minutes"
                ]

                # -----------------------------------------------------
                # Στάδιο 10: Απαίτηση ρητού μη κενού fitting boundary
                # -----------------------------------------------------
                #
                # Το seasonality profile πρέπει να εκτιμάται μόνο από
                # observations πριν από ένα explicit training boundary.
                #
                # Δεν αρκεί απλώς να υπάρχει το key:
                #
                #     "fit_before": None
                #
                # γιατί το None θα έκανε τον calculator να χρησιμοποιήσει
                # ολόκληρο το dataset για profile estimation και συνεπώς
                # θα μπορούσε να εισαγάγει look-ahead leakage.
                #
                if (
                    "fit_before" not in output
                    or output["fit_before"] is None
                ):

                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must define "
                        "a non-None 'fit_before' boundary."
                    )

                fit_before = output[
                    "fit_before"
                ]
                # -----------------------------------------------------
                # Στάδιο 11: Προστασία από transform με μελλοντική πληροφορία
                # -----------------------------------------------------
                #
                transforms = output.get(
                    "transforms",
                    [],
                )

                if transforms:

                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        "Feature: "
                        "'intraday_volatility_seasonality', "
                        f"output: {output_column!r}."
                    )

                # -----------------------------------------------------
                # Στάδιο 12: Δρομολόγηση μαθηματικού calculator
                # -----------------------------------------------------
                #
                # Το pipeline ολοκληρώνει εδώ τη responsibility του.
                #
                # Δεν γνωρίζει:
                #
                # - πώς δημιουργούνται τα intraday slots,
                # - πώς υπολογίζεται sample volatility,
                # - πώς γίνεται normalization των factors,
                # - πώς εφαρμόζεται η adjusted-return equation.
                #
                result = (
                    self.intraday_seasonality_calculator
                    .add_adjusted_returns(
                        result,
                        return_column=return_column,
                        timestamp_column=timestamp_column,
                        output_column=output_column,
                        factor_output_column=factor_column,
                        slot_minutes=slot_minutes,
                        fit_before=fit_before,
                    )
                )

        # -------------------------------------------------------------
        # Στάδιο 13: Επιστροφή εμπλουτισμένου DataFrame
        # -------------------------------------------------------------
        #
        return result

    # -----------------------------------------------------------------
    # Μελλοντικά στάδια
    # -----------------------------------------------------------------
    #
    # 1. Additional calculators
    #
    #    EMA / SMA / RSI / volatility / momentum.
    #
    #
    # 2. Generic transform layer
    #
    #    output column
    #        ↓
    #    transforms
    #        ├── slope
    #        ├── distance
    #        ├── ratio
    #        ├── normalization
    #        └── z-score
    #
    #
    # 3. Multiple feature instances
    #
    #    Το current schema ήδη υποστηρίζει:
    #
    #    feature
    #        ↓
    #    instances
    #        ↓
    #    διαφορετικό input ανά instance
    #
    #
    # 4. Experiment configuration
    #
    #    Το ίδιο nested dictionary schema μπορεί αργότερα
    #    να μεταφερθεί σχεδόν αυτούσιο σε YAML experiment files.
    #
    # Δεν υλοποιούμε ακόμη configuration engine.
    # Τα notebooks παραμένουν ο primary research interface.


__all__ = [
    "FeaturePipeline",
    "FeaturePipelineResult",
]
