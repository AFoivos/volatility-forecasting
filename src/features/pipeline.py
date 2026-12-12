"""Calculate the requested features."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, cast

import pandas as pd

from src.data.transition_policy import FixedFrequencyTransitionPolicy
from src.features.registry import get_feature_metadata
from src.features.timeframe import FeatureTimeframe, FeatureTimeframeAdapter
from src.features.returns import ReturnCalculator, ReturnType, get_canonical_return_column
from src.features.moving_averages import MovingAverageCalculator
from src.features.volatility import VolatilityCalculator
from src.features.intraday_seasonality import IntradayVolatilitySeasonalityCalculator
from src.features.directional_context import DirectionalContextCalculator
from src.features.signed_efficiency_ratio import SignedEfficiencyRatioCalculator
from src.features.price_structure import PriceStructureCalculator


@dataclass(frozen=True)
class FeaturePipelineResult:
    """Output frame plus the frame of each timeframe."""

    output_frame: pd.DataFrame
    feature_frames: dict[str, pd.DataFrame]
    generated_columns_by_timeframe: dict[str, tuple[str, ...]]
    source_frequency: str | None


@dataclass(frozen=True)
class FeaturePipeline:
    """Run the configured features and the ones they depend on."""

    features: dict[str, dict[str, Any]]
    return_calculator: ReturnCalculator = field(default_factory=ReturnCalculator)
    moving_average_calculator: MovingAverageCalculator = field(
        default_factory=MovingAverageCalculator
    )

    volatility_calculator: VolatilityCalculator = field(default_factory=VolatilityCalculator)
    intraday_seasonality_calculator: IntradayVolatilitySeasonalityCalculator = field(
        default_factory=IntradayVolatilitySeasonalityCalculator
    )
    directional_context_calculator: DirectionalContextCalculator = field(
        default_factory=DirectionalContextCalculator
    )
    signed_efficiency_ratio_calculator: SignedEfficiencyRatioCalculator = field(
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
        """Return the input with the feature columns added."""
        return self.run_with_context(
            df, valid_transition_mask=valid_transition_mask, source_frequency=source_frequency
        ).output_frame

    def run_with_context(
        self,
        df: pd.DataFrame,
        valid_transition_mask: pd.Series | None = None,
        *,
        source_frequency: str | None = None,
    ) -> FeaturePipelineResult:
        """Same as run, but also return the frame of each timeframe."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a pandas DataFrame.")

        branch_configs, branch_timeframes = self._build_timeframe_branches(
            source_frequency=source_frequency
        )
        self._validate_unique_requested_outputs(branch_configs)
        output_frame = df.copy()
        feature_frames: dict[str, pd.DataFrame] = {}
        generated_columns_by_timeframe: dict[str, tuple[str, ...]] = {}
        legacy_native_execution = len(branch_configs) == 1 and all(
            timeframe is None for timeframe in branch_timeframes.values()
        )

        for frequency_key, branch_features in branch_configs.items():
            requested_timeframe = branch_timeframes[frequency_key]

            if source_frequency is None:
                adapter = None
                branch_input = df.copy()
                branch_transition_mask = valid_transition_mask
            else:
                adapter = FeatureTimeframeAdapter(
                    source_frequency=source_frequency, timeframe=requested_timeframe
                )
                branch_input = adapter.prepare_feature_frame(df)

                if adapter.resampled:
                    branch_transition_mask = FixedFrequencyTransitionPolicy(
                        expected_frequency=(adapter.effective_frequency)
                    ).build_mask(branch_input)
                else:
                    branch_transition_mask = valid_transition_mask

            branch_result = self._calculate_feature_branch(
                df=branch_input,
                runtime_features=branch_features,
                valid_transition_mask=branch_transition_mask,
            )
            requested_output_columns = self._collect_requested_output_columns(branch_features)
            missing_outputs = set(requested_output_columns) - set(branch_result.columns)

            if missing_outputs:
                raise ValueError(
                    f"The feature branch did not create the declared outputs: {sorted(missing_outputs)}."
                )

            feature_frames[frequency_key] = branch_result.copy()
            generated_columns_by_timeframe[frequency_key] = requested_output_columns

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
                    output_frame[output_column] = branch_result[output_column].copy()

        return FeaturePipelineResult(
            output_frame=output_frame,
            feature_frames=feature_frames,
            generated_columns_by_timeframe=(generated_columns_by_timeframe),
            source_frequency=source_frequency,
        )

    def _calculate_feature_branch(
        self,
        *,
        df: pd.DataFrame,
        runtime_features: dict[str, dict[str, Any]],
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        result = df.copy()
        requested_features = tuple(runtime_features.keys())
        ordered_features = self._resolve_dependencies(requested_features)

        for feature_name in ordered_features:
            feature_config = self._get_effective_config(
                feature_name, runtime_features=runtime_features
            )
            result = self._apply_feature(
                df=result,
                feature_name=feature_name,
                feature_config=feature_config,
                valid_transition_mask=valid_transition_mask,
            )

        return result

    def _build_timeframe_branches(
        self, *, source_frequency: str | None
    ) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, FeatureTimeframe]]:
        branch_configs: dict[str, dict[str, dict[str, Any]]] = {}
        branch_timeframes: dict[str, FeatureTimeframe] = {}

        for feature_name in self.features:
            effective_config = self._get_effective_config(feature_name)
            instances = effective_config.get("instances")

            if not isinstance(instances, list) or not instances:
                raise ValueError(
                    f"Feature {feature_name!r} must define a non-empty 'instances' list."
                )

            shared_config = {
                key: deepcopy(value)
                for key, value in effective_config.items()
                if key != "instances"
            }

            for instance_index, instance in enumerate(instances, start=1):
                if not isinstance(instance, dict):
                    raise ValueError(
                        f"Instance {instance_index} of feature "
                        f"{feature_name!r} must be a dictionary."
                    )

                requested_timeframe = instance.get("timeframe")

                if requested_timeframe is not None and source_frequency is None:
                    raise ValueError(
                        f"source_frequency is required when feature {feature_name!r}, instance {instance_index}, declares a timeframe."
                    )

                if source_frequency is None:
                    frequency_key = "native"
                else:
                    adapter = FeatureTimeframeAdapter(
                        source_frequency=source_frequency, timeframe=requested_timeframe
                    )
                    frequency_key = adapter.effective_frequency

                branch_timeframes.setdefault(frequency_key, requested_timeframe)
                clean_instance = deepcopy(instance)
                clean_instance.pop("timeframe", None)
                feature_branch_config = branch_configs.setdefault(frequency_key, {}).setdefault(
                    feature_name, {**deepcopy(shared_config), "instances": []}
                )
                feature_branch_config["instances"].append(clean_instance)

        return (branch_configs, branch_timeframes)

    @staticmethod
    def _collect_requested_output_columns(
        runtime_features: dict[str, dict[str, Any]],
    ) -> tuple[str, ...]:
        output_columns: list[str] = []

        for feature_name, feature_config in runtime_features.items():
            instances = feature_config.get("instances", [])

            for instance_index, instance in enumerate(instances, start=1):
                outputs = instance.get("outputs")

                if not isinstance(outputs, list) or not outputs:
                    raise ValueError(
                        f"Instance {instance_index} of feature "
                        f"{feature_name!r} must define "
                        "a non-empty 'outputs' list."
                    )

                for output_index, output in enumerate(outputs, start=1):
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
        self, branch_configs: dict[str, dict[str, dict[str, Any]]]
    ) -> None:
        output_owners: dict[str, str] = {}

        for frequency_key, runtime_features in branch_configs.items():
            output_columns = self._collect_requested_output_columns(runtime_features)

            for output_column in output_columns:
                existing_owner = output_owners.get(output_column)

                if existing_owner is not None:
                    raise ValueError(
                        f"Output column {output_column!r}  is declared in more than one feature branch: {existing_owner!r}  and {frequency_key!r}."
                    )

                output_owners[output_column] = frequency_key

    def _get_effective_config(
        self, feature_name: str, *, runtime_features: (dict[str, dict[str, Any]] | None) = None
    ) -> dict[str, Any]:
        configuration_source = self.features if runtime_features is None else runtime_features
        explicit_config = configuration_source.get(feature_name)

        if explicit_config:
            return deepcopy(explicit_config)

        metadata = get_feature_metadata(feature_name)

        if metadata.default_config is None:
            raise ValueError(
                "No runtime configuration provided for "
                f"feature {feature_name!r}, and the registry "
                "does not define a default_config."
            )

        return deepcopy(metadata.default_config)

    def _resolve_dependencies(self, feature_names: tuple[str, ...]) -> tuple[str, ...]:
        resolved: list[str] = []
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(feature_name: str) -> None:
            if feature_name in visited:
                return

            if feature_name in visiting:
                raise ValueError(f"Circular feature dependency detected at {feature_name!r}.")

            metadata = get_feature_metadata(feature_name)
            visiting.add(feature_name)

            for dependency in metadata.dependencies:
                visit(dependency)

            visiting.remove(feature_name)
            visited.add(feature_name)
            resolved.append(feature_name)

        for feature_name in feature_names:
            visit(feature_name)

        return tuple(resolved)

    def _apply_feature(
        self,
        df: pd.DataFrame,
        feature_name: str,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        return_features = {"simple_return", "log_return", "cumulative_return"}

        if feature_name in return_features:
            return self._apply_return_feature(
                df=df,
                feature_name=feature_name,
                feature_config=feature_config,
                valid_transition_mask=valid_transition_mask,
            )
        if feature_name == "moving_average":
            return self._apply_moving_average_feature(df=df, feature_config=feature_config)
        if feature_name == "rolling_volatility":
            return self._apply_rolling_volatility_feature(df=df, feature_config=feature_config)

        if feature_name == "intraday_volatility_seasonality":
            return self._apply_intraday_volatility_seasonality_feature(
                df=df, feature_config=feature_config
            )

        if feature_name == "directional_context":
            return self._apply_directional_context_feature(df=df, feature_config=feature_config)

        if feature_name == "signed_efficiency_ratio":
            return self._apply_signed_efficiency_ratio_feature(
                df=df, feature_config=feature_config, valid_transition_mask=valid_transition_mask
            )

        if feature_name == "price_structure":
            return self._apply_price_structure_feature(
                df=df, feature_config=feature_config, valid_transition_mask=valid_transition_mask
            )

        raise NotImplementedError(
            f"No calculator implementation registered for feature {feature_name!r}."
        )

    def _apply_return_feature(
        self,
        df: pd.DataFrame,
        feature_name: str,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(f"Feature {feature_name!r} must define a non-empty 'instances' list.")

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Instance {instance_index} of feature {feature_name!r} must be a dictionary."
                )

            input_column = instance.get("input")

            if not isinstance(input_column, str):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    f"{feature_name!r} must define string 'input'."
                )

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    f"{feature_name!r} must define "
                    "a non-empty 'outputs' list."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Output {output_index} of feature {feature_name!r} must be a dictionary."
                    )

                output_column = output.get("col")

                if not isinstance(output_column, str):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        f"{feature_name!r} must define string 'col'."
                    )

                transforms = output.get("transforms", [])

                if transforms:
                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        f"Feature: {feature_name!r}, "
                        f"output: {output_column!r}."
                    )

                if feature_name == "simple_return":
                    result = self.return_calculator.add_simple_returns(
                        result,
                        price_column=input_column,
                        output_column=output_column,
                        valid_transition_mask=valid_transition_mask,
                    )
                elif feature_name == "log_return":
                    result = self.return_calculator.add_log_returns(
                        result,
                        price_column=input_column,
                        output_column=output_column,
                        valid_transition_mask=valid_transition_mask,
                    )
                elif feature_name == "cumulative_return":
                    result = self.return_calculator.add_cumulative_returns(
                        result, return_column=input_column, output_column=output_column
                    )

        return result

    def _apply_moving_average_feature(
        self, df: pd.DataFrame, feature_config: dict[str, Any]
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError("Feature 'moving_average' must define a non-empty 'instances' list.")

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Instance {instance_index} of feature 'moving_average' must be a dictionary."
                )

            input_column = instance.get("input")

            if not isinstance(input_column, str):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'moving_average' must define string 'input'."
                )

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'moving_average' must define "
                    "a non-empty 'outputs' list."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Output {output_index} of feature 'moving_average' must be a dictionary."
                    )

                if "kind" not in output:
                    raise ValueError(
                        f"Output {output_index} of feature 'moving_average' must define 'kind'."
                    )

                if "period" not in output:
                    raise ValueError(
                        f"Output {output_index} of feature 'moving_average' must define 'period'."
                    )

                output_column = output.get("col")

                if not isinstance(output_column, str):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'moving_average' must define string 'col'."
                    )

                kind = output["kind"]
                period = output["period"]
                transforms = output.get("transforms", [])

                if transforms:
                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        "Feature: 'moving_average', "
                        f"output: {output_column!r}."
                    )

                reserved_keys = {"kind", "period", "col", "transforms"}
                algorithm_parameters = {
                    key: value for key, value in output.items() if key not in reserved_keys
                }

                result = self.moving_average_calculator.add_moving_average(
                    result,
                    input_column=input_column,
                    output_column=output_column,
                    kind=kind,
                    period=period,
                    **algorithm_parameters,
                )

        return result

    def _apply_rolling_volatility_feature(
        self, df: pd.DataFrame, feature_config: dict[str, Any]
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Feature 'rolling_volatility' must define a non-empty 'instances' list."
            )

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'rolling_volatility' must be a dictionary."
                )

            input_column = instance.get("input")

            if not isinstance(input_column, str):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'rolling_volatility' must define string 'input'."
                )

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'rolling_volatility' must define "
                    "a non-empty 'outputs' list."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'rolling_volatility' must be a dictionary."
                    )

                if "window" not in output:
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'rolling_volatility' must define 'window'."
                    )

                window = output["window"]
                output_column = output.get("col")

                if not isinstance(output_column, str):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'rolling_volatility' must define string 'col'."
                    )

                transforms = output.get("transforms", [])

                if transforms:
                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        "Feature: 'rolling_volatility', "
                        f"output: {output_column!r}."
                    )

                result = self.volatility_calculator.add_rolling_volatility(
                    result, return_column=input_column, output_column=output_column, window=window
                )

        return result

    def _apply_directional_context_feature(
        self, df: pd.DataFrame, feature_config: dict[str, Any]
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Feature 'directional_context' must declare a non-empty 'instances' list."
            )

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Instance {instance_index}  of feature 'directional_context' must be a dictionary."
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
                        f"Instance {instance_index}  of feature 'directional_context' must declare a non-empty string {key!r}."
                    )

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Instance {instance_index}  of feature 'directional_context' must declare a non-empty 'outputs' list."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Output {output_index}  of feature 'directional_context' must be a dictionary."
                    )

                if output.get("transforms"):
                    raise NotImplementedError(
                        f"Feature transforms are not implemented yet. Feature 'directional_context', output {output.get('col')!r}."
                    )

            result = self.directional_context_calculator.add_directional_context(
                result,
                return_column=configured_columns["return_input"],
                open_column=configured_columns["open"],
                high_column=configured_columns["high"],
                low_column=configured_columns["low"],
                close_column=configured_columns["close"],
                outputs=outputs,
            )

        return result

    def _apply_signed_efficiency_ratio_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Feature 'signed_efficiency_ratio' must declare a non-empty 'instances' list."
            )

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Instance {instance_index}  of feature 'signed_efficiency_ratio' must be a dictionary."
                )

            raw_return_type = instance.get("return_type")
            get_canonical_return_column(raw_return_type)
            return_type = cast(ReturnType, raw_return_type)
            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Instance {instance_index}  of feature 'signed_efficiency_ratio' must declare a non-empty 'outputs' list."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Output {output_index}  of feature 'signed_efficiency_ratio' must be a dictionary."
                    )

                if output.get("transforms"):
                    raise NotImplementedError(
                        f"Feature transforms are not implemented yet. Feature 'signed_efficiency_ratio', output {output.get('col')!r}."
                    )

            result = self._ensure_canonical_return_dependency(
                result, return_type=return_type, valid_transition_mask=valid_transition_mask
            )

            result = self.signed_efficiency_ratio_calculator.add_signed_efficiency_ratio(
                result, return_type=return_type, outputs=outputs
            )

        return result

    def _apply_price_structure_feature(
        self,
        df: pd.DataFrame,
        feature_config: dict[str, Any],
        valid_transition_mask: pd.Series | None,
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")
        if not isinstance(instances, list) or not instances:
            raise ValueError("price_structure requires a non-empty instances list.")

        result = df
        for instance in instances:
            if not isinstance(instance, dict):
                raise TypeError("Every price_structure instance must be a dictionary.")
            if set(instance) != {"return_type", "outputs"}:
                raise ValueError(
                    "After the timeframe is resolved, a price_structure instance accepts only return_type and outputs."
                )

            raw_return_type = instance["return_type"]
            get_canonical_return_column(raw_return_type)
            return_type = cast(ReturnType, raw_return_type)
            outputs = instance["outputs"]
            if not isinstance(outputs, list) or not outputs:
                raise ValueError("price_structure requires a non-empty outputs list.")

            result = self._ensure_canonical_return_dependency(
                result, return_type=return_type, valid_transition_mask=valid_transition_mask
            )
            result = self.price_structure_calculator.add_price_structure(
                result,
                return_type=return_type,
                outputs=outputs,
                valid_transition_mask=valid_transition_mask,
            )

        return result

    def _ensure_canonical_return_dependency(
        self, df: pd.DataFrame, *, return_type: ReturnType, valid_transition_mask: pd.Series | None
    ) -> pd.DataFrame:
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

        raise RuntimeError("Unreachable branch after return-type validation.")

    def _apply_intraday_volatility_seasonality_feature(
        self, df: pd.DataFrame, feature_config: dict[str, Any]
    ) -> pd.DataFrame:
        instances = feature_config.get("instances")

        if not isinstance(instances, list) or not instances:
            raise ValueError(
                "Feature 'intraday_volatility_seasonality' must "
                "define a non-empty 'instances' list."
            )

        result = df

        for instance_index, instance in enumerate(instances, start=1):
            if not isinstance(instance, dict):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must be "
                    "a dictionary."
                )

            return_column = instance.get("input")

            if not isinstance(return_column, str):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must "
                    "define string 'input'."
                )

            timestamp_column = instance.get("timestamp")

            if not isinstance(timestamp_column, str):
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must "
                    "define string 'timestamp'."
                )

            outputs = instance.get("outputs")

            if not isinstance(outputs, list) or not outputs:
                raise ValueError(
                    f"Instance {instance_index} of feature "
                    "'intraday_volatility_seasonality' must "
                    "define a non-empty 'outputs' list."
                )

            for output_index, output in enumerate(outputs, start=1):
                if not isinstance(output, dict):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "be a dictionary."
                    )

                output_column = output.get("col")

                if not isinstance(output_column, str):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "define string 'col'."
                    )
                factor_column = output.get("factor_col")

                if not isinstance(factor_column, str):
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "define string 'factor_col'."
                    )

                if "slot_minutes" not in output:
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must "
                        "define 'slot_minutes'."
                    )

                slot_minutes = output["slot_minutes"]

                if "fit_before" not in output or output["fit_before"] is None:
                    raise ValueError(
                        f"Output {output_index} of feature "
                        "'intraday_volatility_seasonality' must define "
                        "a non-None 'fit_before' boundary."
                    )

                fit_before = output["fit_before"]
                transforms = output.get("transforms", [])

                if transforms:
                    raise NotImplementedError(
                        "Feature transforms are not implemented yet. "
                        "Feature: "
                        "'intraday_volatility_seasonality', "
                        f"output: {output_column!r}."
                    )

                result = self.intraday_seasonality_calculator.add_adjusted_returns(
                    result,
                    return_column=return_column,
                    timestamp_column=timestamp_column,
                    output_column=output_column,
                    factor_output_column=factor_column,
                    slot_minutes=slot_minutes,
                    fit_before=fit_before,
                )

        return result


__all__ = ["FeaturePipeline", "FeaturePipelineResult"]
