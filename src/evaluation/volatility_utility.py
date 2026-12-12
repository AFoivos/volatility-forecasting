"""Are the forecasts useful for controlling risk?"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.evaluation.forecast_ledger import validate_forecast_ledger
from src.evaluation.statistics import compare_paired_losses_hac


def _validate_positive_integer(value: int, *, parameter_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{parameter_name}  must be an integer.")

    if value <= 0:
        raise ValueError(f"{parameter_name}  must be positive.")


def _validate_ratio_threshold(value: float, *, parameter_name: str, lower_bound: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{parameter_name}  must be a number.")

    if not np.isfinite(float(value)):
        raise ValueError(f"{parameter_name}  must be finite.")

    if float(value) <= lower_bound:
        raise ValueError(f"{parameter_name}  must be greater than {lower_bound}.")


def summarize_calibration_by_quantile(ledger: pd.DataFrame, *, n_bins: int = 5) -> pd.DataFrame:
    """Compare forecast and realized volatility in forecast quantiles."""
    validate_forecast_ledger(ledger)
    _validate_positive_integer(n_bins, parameter_name="n_bins")

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    group_columns = ["asset", "specification_id", "model"]
    summary_parts: list[pd.DataFrame] = []

    for group_key, group in ledger.groupby(group_columns, sort=True):
        ordered_group = group.sort_values("forecast_origin").copy()

        if len(ordered_group) < n_bins:
            raise ValueError(
                f"Not enough observations for {n_bins}  calibration bins in group {group_key}."
            )

        forecast_ranks = ordered_group["forecast_volatility"].rank(method="first")
        ordered_group["forecast_bin"] = (
            pd.qcut(forecast_ranks, q=n_bins, labels=False).astype(int) + 1
        )

        group_summary = (
            ordered_group.groupby("forecast_bin", sort=True, observed=True)
            .agg(
                observations=("forecast_origin", "size"),
                minimum_forecast=("forecast_volatility", "min"),
                mean_forecast=("forecast_volatility", "mean"),
                maximum_forecast=("forecast_volatility", "max"),
                mean_realized=("realized_volatility", "mean"),
                median_realized=("realized_volatility", "median"),
            )
            .reset_index()
        )

        group_summary["realized_to_forecast"] = (
            group_summary["mean_realized"] / group_summary["mean_forecast"]
        )

        asset, specification_id, model = group_key
        group_summary.insert(0, "model", model)
        group_summary.insert(0, "specification_id", specification_id)
        group_summary.insert(0, "asset", asset)
        summary_parts.append(group_summary)

    return (
        pd.concat(summary_parts, axis=0, ignore_index=True)
        .sort_values(["asset", "specification_id", "model", "forecast_bin"], kind="mergesort")
        .reset_index(drop=True)
    )


def assess_calibration_monotonicity(calibration_summary: pd.DataFrame) -> pd.DataFrame:
    """Check that higher forecast bins have higher realized volatility."""
    if not isinstance(calibration_summary, pd.DataFrame):
        raise TypeError("calibration_summary must be a pandas DataFrame.")

    required_columns = {
        "asset",
        "specification_id",
        "model",
        "forecast_bin",
        "mean_realized",
        "median_realized",
    }

    missing_columns = required_columns.difference(calibration_summary.columns)

    if missing_columns:
        raise ValueError(f"Missing columns in calibration_summary: {sorted(missing_columns)}.")

    if calibration_summary.empty:
        raise ValueError("calibration_summary must not be empty.")

    result_rows: list[dict[str, object]] = []

    for group_key, group in calibration_summary.groupby(
        ["asset", "specification_id", "model"], sort=True
    ):
        ordered_group = group.sort_values("forecast_bin")

        if ordered_group["forecast_bin"].duplicated().any():
            raise ValueError(f"Duplicate forecast bins in group {group_key}.")

        mean_realized = ordered_group["mean_realized"]
        median_realized = ordered_group["median_realized"]
        asset, specification_id, model = group_key
        result_rows.append(
            {
                "asset": asset,
                "specification_id": specification_id,
                "model": model,
                "bins": len(ordered_group),
                "mean_realized_monotonic": bool(mean_realized.is_monotonic_increasing),
                "median_realized_monotonic": bool(median_realized.is_monotonic_increasing),
                "mean_bin_spearman": float(
                    ordered_group["forecast_bin"].corr(mean_realized, method="spearman")
                ),
                "median_bin_spearman": float(
                    ordered_group["forecast_bin"].corr(median_realized, method="spearman")
                ),
            }
        )

    return pd.DataFrame(result_rows)


def evaluate_non_overlapping_risk_targeting(
    ledger: pd.DataFrame,
    *,
    decision_stride: int,
    breach_ratio: float = 1.25,
    severe_breach_ratio: float = 1.50,
) -> pd.DataFrame:
    """Measure risk targeting on non-overlapping windows, for every start offset."""
    validate_forecast_ledger(ledger)
    _validate_positive_integer(decision_stride, parameter_name="decision_stride")
    _validate_ratio_threshold(breach_ratio, parameter_name="breach_ratio", lower_bound=1.0)
    _validate_ratio_threshold(
        severe_breach_ratio, parameter_name="severe_breach_ratio", lower_bound=float(breach_ratio)
    )

    ledger_horizons = set(ledger["horizon"].astype(int))

    if ledger_horizons != {decision_stride}:
        raise ValueError(
            f"decision_stride must equal the single forecast horizon of the ledger. Found horizons {sorted(ledger_horizons)}  and stride {decision_stride}."
        )

    result_rows: list[dict[str, object]] = []

    for group_key, group in ledger.groupby(["asset", "specification_id", "model"], sort=True):
        ordered_group = group.sort_values("forecast_origin").reset_index(drop=True)

        if len(ordered_group) < 2 * decision_stride:
            raise ValueError(
                f"Every phase needs at least two decisions. Group {group_key}  has {len(ordered_group)}  rows for stride {decision_stride}."
            )

        asset, specification_id, model = group_key

        for phase in range(decision_stride):
            phase_sample = ordered_group.iloc[phase::decision_stride].copy()
            normalized_realized_risk = phase_sample["realized_volatility"].to_numpy(
                dtype=float
            ) / phase_sample["forecast_volatility"].to_numpy(dtype=float)

            target_error = normalized_realized_risk - 1.0
            log_forecast = np.log(phase_sample["forecast_volatility"].to_numpy(dtype=float))
            result_rows.append(
                {
                    "asset": asset,
                    "specification_id": specification_id,
                    "model": model,
                    "phase": phase,
                    "observations": len(phase_sample),
                    "mean_realized_to_forecast": float(normalized_realized_risk.mean()),
                    "median_realized_to_forecast": float(np.median(normalized_realized_risk)),
                    "mean_absolute_target_error": float(np.abs(target_error).mean()),
                    "root_mean_squared_target_error": float(np.sqrt(np.mean(target_error**2))),
                    "breach_rate": float(np.mean(normalized_realized_risk > breach_ratio)),
                    "severe_breach_rate": float(
                        np.mean(normalized_realized_risk > severe_breach_ratio)
                    ),
                    "mean_absolute_log_forecast_change": float(
                        np.abs(np.diff(log_forecast)).mean()
                    ),
                }
            )

    return pd.DataFrame(result_rows)


def compare_normalized_risk_targeting_hac(
    ledger: pd.DataFrame, *, benchmark_model: str, candidate_models: Sequence[str], maxlags: int
) -> pd.DataFrame:
    """Test each model against the benchmark with Newey-West errors."""
    validate_forecast_ledger(ledger)

    if not isinstance(benchmark_model, str) or not benchmark_model.strip():
        raise ValueError("benchmark_model must be a non-empty string.")

    if isinstance(candidate_models, (str, bytes)):
        raise TypeError("candidate_models must be a sequence of models.")

    normalized_candidates = tuple(candidate_models)

    if not normalized_candidates:
        raise ValueError("At least one candidate model is required.")

    if len(set(normalized_candidates)) != len(normalized_candidates):
        raise ValueError("candidate_models contains duplicates.")

    if benchmark_model in normalized_candidates:
        raise ValueError("benchmark_model cannot also be a candidate.")

    for candidate_model in normalized_candidates:
        if not isinstance(candidate_model, str) or not candidate_model.strip():
            raise ValueError("Every candidate model must be a non-empty string.")

    if isinstance(maxlags, bool) or not isinstance(maxlags, int):
        raise TypeError("maxlags must be an integer.")

    if maxlags < 0:
        raise ValueError("maxlags must not be negative.")

    result_rows: list[dict[str, object]] = []

    for group_key, experiment_group in ledger.groupby(["asset", "specification_id"], sort=True):
        asset, specification_id = group_key
        forecast_matrix = experiment_group.pivot(
            index="forecast_origin", columns="model", values="forecast_volatility"
        ).sort_index()

        required_models = {benchmark_model, *normalized_candidates}
        missing_models = required_models.difference(forecast_matrix.columns)

        if missing_models:
            raise ValueError(f"Missing models in {asset}: {sorted(missing_models)}.")

        realized = (
            experiment_group.drop_duplicates(subset="forecast_origin")
            .set_index("forecast_origin")["realized_volatility"]
            .sort_index()
        )

        benchmark_loss = (realized / forecast_matrix[benchmark_model] - 1.0).abs()
        benchmark_loss.name = f"{benchmark_model}_normalized_risk_loss"

        for candidate_model in normalized_candidates:
            candidate_loss = (realized / forecast_matrix[candidate_model] - 1.0).abs()
            candidate_loss.name = f"{candidate_model}_normalized_risk_loss"
            comparison = compare_paired_losses_hac(
                loss_a=candidate_loss, loss_b=benchmark_loss, maxlags=maxlags
            )

            result_rows.append(
                {
                    "asset": asset,
                    "specification_id": specification_id,
                    "candidate_model": candidate_model,
                    "benchmark_model": benchmark_model,
                    "mean_risk_loss_difference": comparison["mean_loss_difference"],
                    "hac_standard_error": comparison["hac_standard_error"],
                    "t_statistic": comparison["t_statistic"],
                    "p_value": comparison["p_value"],
                    "candidate_lower_loss_rate": comparison["model_a_lower_loss_rate"],
                    "n_observations": comparison["n_observations"],
                }
            )

    return pd.DataFrame(result_rows)


__all__ = [
    "assess_calibration_monotonicity",
    "compare_normalized_risk_targeting_hac",
    "evaluate_non_overlapping_risk_targeting",
    "summarize_calibration_by_quantile",
]
