"""Store forecasts as one row per origin and model."""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import qlike_loss


FORECAST_LEDGER_COLUMNS: tuple[str, ...] = (
    "asset",
    "specification_id",
    "model",
    "forecast_origin",
    "evaluation_month",
    "refit_cutoff",
    "target_end",
    "horizon",
    "forecast_volatility",
    "realized_volatility",
    "qlike_loss",
)


DEFAULT_VOLATILITY_MODEL_COLUMNS: tuple[str, ...] = (
    "HAR",
    "GARCH_student_t",
    "rolling_48",
    "rolling_240",
    "rolling_960",
)


_WIDE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "evaluation_month",
    "fold_start",
    "target_end_timestamp",
    "realized_raw_volatility",
)


_LEDGER_TIMESTAMP_COLUMNS: tuple[str, ...] = ("forecast_origin", "refit_cutoff", "target_end")


def _require_non_empty_string(value: str, *, parameter_name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{parameter_name}  must be a string.")

    if not value.strip():
        raise ValueError(f"{parameter_name}  must not be empty.")


def _is_timezone_aware_datetime_series(series: pd.Series) -> bool:
    return isinstance(series.dtype, pd.DatetimeTZDtype)


def _sorted_ledger(ledger: pd.DataFrame) -> pd.DataFrame:
    return ledger.sort_values(
        ["asset", "specification_id", "forecast_origin", "model"], kind="mergesort"
    ).reset_index(drop=True)


def build_forecast_ledger(
    forecast_frame: pd.DataFrame,
    *,
    asset: str,
    forecast_horizon: int,
    specification_id: str,
    model_columns: Sequence[str] = DEFAULT_VOLATILITY_MODEL_COLUMNS,
) -> pd.DataFrame:
    """Turn a wide table of forecasts into the ledger format."""
    _require_non_empty_string(asset, parameter_name="asset")
    _require_non_empty_string(specification_id, parameter_name="specification_id")

    if isinstance(forecast_horizon, bool) or not isinstance(forecast_horizon, int):
        raise TypeError("forecast_horizon must be an integer.")

    if forecast_horizon <= 0:
        raise ValueError("forecast_horizon must be positive.")

    if not isinstance(forecast_frame, pd.DataFrame):
        raise TypeError("forecast_frame must be a pandas DataFrame.")

    if forecast_frame.empty:
        raise ValueError("forecast_frame must not be empty.")

    if not isinstance(forecast_frame.index, pd.DatetimeIndex):
        raise TypeError("forecast_frame must have a DatetimeIndex.")

    if forecast_frame.index.tz is None:
        raise ValueError("The forecast_frame index must be timezone-aware.")

    if not forecast_frame.index.is_unique:
        raise ValueError("forecast_frame contains duplicate forecast origins.")

    if not forecast_frame.index.is_monotonic_increasing:
        raise ValueError("forecast_frame must be in time order.")

    if isinstance(model_columns, (str, bytes)):
        raise TypeError("model_columns must be a sequence of column names.")

    normalized_model_columns = tuple(model_columns)

    if not normalized_model_columns:
        raise ValueError("model_columns must contain at least one model.")

    if len(set(normalized_model_columns)) != len(normalized_model_columns):
        raise ValueError("model_columns contains duplicate model names.")

    for model_name in normalized_model_columns:
        _require_non_empty_string(model_name, parameter_name="model name")

    required_columns = (*_WIDE_REQUIRED_COLUMNS, *normalized_model_columns)
    missing_columns = [
        column for column in required_columns if column not in forecast_frame.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns in forecast_frame: {missing_columns}.")

    working_frame = forecast_frame.loc[:, list(required_columns)].copy()
    working_frame.index = working_frame.index.tz_convert("UTC")
    working_frame.index.name = "forecast_origin"

    for timestamp_column in ("fold_start", "target_end_timestamp"):
        try:
            working_frame[timestamp_column] = pd.to_datetime(
                working_frame[timestamp_column], utc=True, errors="raise"
            )
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Column {timestamp_column!r}  does not contain valid timestamps."
            ) from exc

    if (
        working_frame[
            [
                "evaluation_month",
                "fold_start",
                "target_end_timestamp",
                "realized_raw_volatility",
                *normalized_model_columns,
            ]
        ]
        .isna()
        .any()
        .any()
    ):
        raise ValueError("forecast_frame contains missing metadata or forecasts.")

    forecast_origins = pd.Series(working_frame.index, index=working_frame.index)

    if (working_frame["fold_start"] > forecast_origins).any():
        raise ValueError("Found a forecast origin before its fold_start.")

    if (working_frame["target_end_timestamp"] <= forecast_origins).any():
        raise ValueError("Every target_end_timestamp must be after its forecast origin.")

    realized_volatility = working_frame["realized_raw_volatility"].astype(float)
    ledger_parts: list[pd.DataFrame] = []

    for model_name in normalized_model_columns:
        forecast_volatility = working_frame[model_name].astype(float)
        observation_losses = qlike_loss(
            realized_volatility=realized_volatility, forecast_volatility=forecast_volatility
        )

        model_ledger = pd.DataFrame(
            {
                "asset": asset,
                "specification_id": specification_id,
                "model": model_name,
                "forecast_origin": working_frame.index,
                "evaluation_month": (working_frame["evaluation_month"].astype(str).to_numpy()),
                "refit_cutoff": working_frame["fold_start"].to_numpy(),
                "target_end": (working_frame["target_end_timestamp"].to_numpy()),
                "horizon": forecast_horizon,
                "forecast_volatility": forecast_volatility.to_numpy(),
                "realized_volatility": realized_volatility.to_numpy(),
                "qlike_loss": observation_losses.to_numpy(),
            }
        )

        model_ledger["refit_cutoff"] = pd.to_datetime(model_ledger["refit_cutoff"], utc=True)
        model_ledger["target_end"] = pd.to_datetime(model_ledger["target_end"], utc=True)
        ledger_parts.append(model_ledger)

    ledger = _sorted_ledger(pd.concat(ledger_parts, axis=0, ignore_index=True))
    validate_forecast_ledger(ledger)

    return ledger


def validate_forecast_ledger(ledger: pd.DataFrame) -> None:
    """Check columns, dates, duplicates and the stored QLIKE."""
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError("ledger must be a pandas DataFrame.")

    if ledger.empty:
        raise ValueError("ledger must not be empty.")

    if tuple(ledger.columns) != FORECAST_LEDGER_COLUMNS:
        raise ValueError(f"ledger must have exactly these columns: {FORECAST_LEDGER_COLUMNS}.")

    if ledger.isna().any().any():
        raise ValueError("ledger must not contain missing values.")

    for identifier_column in ("asset", "specification_id", "model", "evaluation_month"):
        if not pd.api.types.is_string_dtype(ledger[identifier_column]):
            raise TypeError(f"Column {identifier_column!r}  must contain strings.")

        if ledger[identifier_column].str.strip().eq("").any():
            raise ValueError(f"Column {identifier_column!r}  contains an empty identifier.")

    for timestamp_column in _LEDGER_TIMESTAMP_COLUMNS:
        if not _is_timezone_aware_datetime_series(ledger[timestamp_column]):
            raise TypeError(
                f"Column {timestamp_column!r}  must be a timezone-aware datetime Series."
            )

    if (ledger["refit_cutoff"] > ledger["forecast_origin"]).any():
        raise ValueError("refit_cutoff must not be after forecast_origin.")

    if (ledger["target_end"] <= ledger["forecast_origin"]).any():
        raise ValueError("target_end must be after forecast_origin.")

    horizon_values = ledger["horizon"].to_numpy()

    if not np.issubdtype(horizon_values.dtype, np.integer):
        raise TypeError("Column 'horizon' must contain integers.")

    if (horizon_values <= 0).any():
        raise ValueError("All horizon values must be positive.")

    numeric_columns = ("forecast_volatility", "realized_volatility", "qlike_loss")

    for numeric_column in numeric_columns:
        try:
            numeric_values = ledger[numeric_column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Column {numeric_column!r}  must be numeric.") from exc

        if not np.isfinite(numeric_values).all():
            raise ValueError(f"Column {numeric_column!r}  contains non-finite values.")

    if (ledger["forecast_volatility"].to_numpy(dtype=float) <= 0).any():
        raise ValueError("forecast_volatility must be strictly positive.")

    if (ledger["realized_volatility"].to_numpy(dtype=float) < 0).any():
        raise ValueError("realized_volatility must not be negative.")

    key_columns = ["asset", "specification_id", "model", "forecast_origin"]

    if ledger.duplicated(subset=key_columns, keep=False).any():
        raise ValueError("ledger contains a duplicate asset/specification/model/origin.")

    origin_group_columns = ["asset", "specification_id", "forecast_origin"]
    shared_origin_columns = [
        "evaluation_month",
        "refit_cutoff",
        "target_end",
        "horizon",
        "realized_volatility",
    ]

    origin_uniqueness = ledger.groupby(origin_group_columns, sort=False)[
        shared_origin_columns
    ].nunique(dropna=False)

    if (origin_uniqueness > 1).any().any():
        raise ValueError(
            "Models with the same forecast origin do not share the same realized values."
        )

    model_coverage = (
        ledger.groupby(origin_group_columns, sort=False)["model"]
        .agg(lambda values: tuple(sorted(values)))
        .reset_index(name="model_set")
    )

    coverage_variants = model_coverage.groupby(["asset", "specification_id"], sort=False)[
        "model_set"
    ].nunique()

    if (coverage_variants != 1).any():
        raise ValueError("Models do not cover the same forecast origins.")

    for _, model_group in ledger.groupby(["asset", "specification_id", "model"], sort=False):
        if not model_group["forecast_origin"].is_monotonic_increasing:
            raise ValueError(
                "Forecast origins must be in time order within each asset/specification/model."
            )

    forecast_variance = ledger["forecast_volatility"].to_numpy(dtype=float) ** 2
    realized_variance = ledger["realized_volatility"].to_numpy(dtype=float) ** 2
    expected_qlike = np.log(forecast_variance) + realized_variance / forecast_variance

    if not np.allclose(
        ledger["qlike_loss"].to_numpy(dtype=float), expected_qlike, rtol=1e-12, atol=1e-12
    ):
        raise ValueError(
            "The stored qlike_loss does not match the realized and forecast volatility."
        )


def write_forecast_ledger(
    ledger: pd.DataFrame, path: str | Path, *, allow_overwrite: bool = False
) -> Path:
    """Save a ledger as CSV. A different existing file is not replaced."""
    validate_forecast_ledger(ledger)

    if not isinstance(allow_overwrite, bool):
        raise TypeError("allow_overwrite must be a boolean.")

    output_path = Path(path)

    if output_path.suffix.lower() != ".csv":
        raise ValueError("The forecast ledger must be saved as a .csv file.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized_ledger = _sorted_ledger(ledger)
    csv_content = normalized_ledger.to_csv(
        index=False, lineterminator="\n", float_format="%.17g", date_format="%Y-%m-%dT%H:%M:%S%z"
    )

    if output_path.exists():
        existing_content = output_path.read_text(encoding="utf-8")

        if existing_content == csv_content:
            return output_path

        if not allow_overwrite:
            raise FileExistsError(
                f"A different forecast ledger already exists at {output_path}. Pass allow_overwrite=True to replace it."
            )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(csv_content)
            temporary_path = Path(temporary_file.name)

        temporary_path.replace(output_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return output_path


def read_forecast_ledger(path: str | Path) -> pd.DataFrame:
    """Load and check a ledger."""
    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(f"Forecast ledger not found: {input_path}")

    if input_path.suffix.lower() != ".csv":
        raise ValueError("The forecast ledger must be a .csv file.")

    ledger = pd.read_csv(
        input_path,
        float_precision="round_trip",
        dtype={
            "asset": "string",
            "specification_id": "string",
            "model": "string",
            "evaluation_month": "string",
        },
    )

    for timestamp_column in _LEDGER_TIMESTAMP_COLUMNS:
        ledger[timestamp_column] = pd.to_datetime(
            ledger[timestamp_column], utc=True, errors="raise"
        )

    ledger["horizon"] = ledger["horizon"].astype(int)

    for identifier_column in ("asset", "specification_id", "model", "evaluation_month"):
        ledger[identifier_column] = ledger[identifier_column].astype(str)

    ledger = _sorted_ledger(ledger)
    validate_forecast_ledger(ledger)

    return ledger


def combine_forecast_ledgers(ledgers: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Join several ledgers and check the result."""
    if isinstance(ledgers, (str, bytes)):
        raise TypeError("ledgers must be a sequence of DataFrames.")

    ledger_list = list(ledgers)

    if not ledger_list:
        raise ValueError("At least one forecast ledger is required.")

    for ledger in ledger_list:
        validate_forecast_ledger(ledger)

    combined = _sorted_ledger(pd.concat(ledger_list, axis=0, ignore_index=True))
    validate_forecast_ledger(combined)

    return combined


def compute_forecast_ledger_sha256(path: str | Path) -> str:
    """Return the SHA-256 of a ledger file."""
    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(f"Forecast ledger not found: {input_path}")

    digest = hashlib.sha256()

    with input_path.open("rb") as ledger_file:
        for block in iter(lambda: ledger_file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


__all__ = [
    "DEFAULT_VOLATILITY_MODEL_COLUMNS",
    "FORECAST_LEDGER_COLUMNS",
    "build_forecast_ledger",
    "combine_forecast_ledgers",
    "compute_forecast_ledger_sha256",
    "read_forecast_ledger",
    "validate_forecast_ledger",
    "write_forecast_ledger",
]
