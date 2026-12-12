"""Παγωμένη, leakage-aware H1 αξιολόγηση προβλέψεων μεταβλητότητας.

Το module ενορχηστρώνει υπάρχοντα data, feature και model components.
Δεν επιλέγει μοντέλο ανά asset, δεν αποθηκεύει αρχεία και δεν υπολογίζει
trading αποφάσεις. Το Notebook 20 ορίζει το ερευνητικό σύμπαν, γράφει
forecast ledgers και παρουσιάζει τις συγκρίσεις.

Το H1 contract είναι διακριτό από το παλιό 30-minute experiment:

* HAR predictors: trailing volatility train-only seasonality-adjusted
  returns στα 24/120/480 valid H1 observations.
* HAR target: raw realized volatility των επόμενων 24 valid returns.
* GARCH και rolling baselines: raw returns στην ίδια target κλίμακα.

Η raw HAR target αποτρέπει τη χρήση των πραγματικών μελλοντικών
intraday factors για επαναφορά ενός adjusted forecast σε raw units.
Τα predictors σε κάθε origin είναι διαθέσιμα μέχρι και το origin,
ενώ κάθε training target πρέπει να έχει ολοκληρωθεί πριν από το refit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.data import DataPipeline, FixedFrequencyTransitionPolicy
from src.data.mid_ohlc import select_mid_ohlc
from src.data.registry import get_dataset_metadata
from src.data.validation import BidAskMidValidator, DatasetValidator
from src.features import FeaturePipeline
from src.models import GARCHModel, HARModel


@dataclass(frozen=True)
class VolatilityForecastSpec:
    """Αμετάβλητη προδιαγραφή του H1 walk-forward experiment.

    Τα windows και ο horizon μετρούν έγκυρες ωριαίες αποδόσεις,
    όχι συνεχή ημερολογιακό χρόνο. Δεν προσαρμόζονται ανά asset.
    """

    specification_id: str
    short_window: int
    medium_window: int
    long_window: int
    forecast_horizon: int
    initial_train_fraction: float
    garch_return_scale: float

    def __post_init__(self) -> None:
        """Απορρίπτει ασυνεπή ή μη αναπαραγώγιμη ρύθμιση."""

        if not isinstance(self.specification_id, str) or not self.specification_id.strip():
            raise ValueError("specification_id must be a non-empty string.")

        windows = (
            self.short_window,
            self.medium_window,
            self.long_window,
        )
        if any(isinstance(value, bool) or not isinstance(value, int) for value in windows):
            raise TypeError("HAR windows must be integers.")
        if not (2 <= self.short_window < self.medium_window < self.long_window):
            raise ValueError("HAR windows must satisfy 2 <= short < medium < long.")

        if isinstance(self.forecast_horizon, bool) or not isinstance(self.forecast_horizon, int):
            raise TypeError("forecast_horizon must be an integer.")
        if self.forecast_horizon < 2:
            raise ValueError("forecast_horizon must be at least 2 for sample volatility.")

        if isinstance(self.initial_train_fraction, bool) or not isinstance(
            self.initial_train_fraction, (int, float)
        ):
            raise TypeError("initial_train_fraction must be numeric.")
        if not 0 < self.initial_train_fraction < 1:
            raise ValueError("initial_train_fraction must lie strictly between 0 and 1.")

        if isinstance(self.garch_return_scale, bool) or not isinstance(
            self.garch_return_scale, (int, float)
        ):
            raise TypeError("garch_return_scale must be numeric.")
        if not np.isfinite(self.garch_return_scale) or self.garch_return_scale <= 0:
            raise ValueError("garch_return_scale must be finite and positive.")

    @property
    def windows(self) -> tuple[int, int, int]:
        """Επιστρέφει τα τρία παγωμένα HAR windows."""

        return (self.short_window, self.medium_window, self.long_window)


@dataclass(frozen=True)
class VolatilityWalkForwardResult:
    """Observation-level forecasts και διαγνωστικά μηνιαίων folds."""

    forecasts: pd.DataFrame
    fold_summary: pd.DataFrame


def _build_evaluation_calendar(
    valid_timestamps: pd.Series,
    specification: VolatilityForecastSpec,
) -> pd.DataFrame:
    """Ορίζει origin/target-end ζεύγη πριν από οποιοδήποτε model fit.

    Η θέση ``t + H`` είναι το τέλος του H-step στόχου της origin ``t``.
    Οι πραγματικές τιμές του στόχου δεν χρησιμοποιούνται για να
    επιλεγεί ή να μετακινηθεί το 80/20 boundary.
    """

    valid_timestamps = valid_timestamps.reset_index(drop=True)
    n_returns = len(valid_timestamps)
    split_position = int(n_returns * specification.initial_train_fraction)

    if split_position <= specification.long_window + specification.forecast_horizon:
        raise ValueError("Insufficient completed training targets before the OOS boundary.")
    if split_position >= n_returns - specification.forecast_horizon:
        raise ValueError("No OOS origin has a complete future target.")

    origin_positions = np.arange(
        split_position,
        n_returns - specification.forecast_horizon,
        dtype=int,
    )
    calendar = pd.DataFrame(
        {
            "timestamp": valid_timestamps.iloc[origin_positions].reset_index(drop=True),
            "target_end_timestamp": valid_timestamps.iloc[
                origin_positions + specification.forecast_horizon
            ].reset_index(drop=True),
        }
    )
    calendar["evaluation_month"] = calendar["timestamp"].dt.strftime("%Y-%m")

    if calendar.empty or not (calendar["target_end_timestamp"] > calendar["timestamp"]).all():
        raise ValueError("The OOS evaluation calendar is empty or temporally invalid.")

    return calendar


def _add_volatility_columns(
    valid_returns: pd.DataFrame,
    specification: VolatilityForecastSpec,
) -> pd.DataFrame:
    """Κατασκευάζει trailing HAR/rolling features και future raw target.

    Προϋπόθεση: κάθε row αντιστοιχεί σε μία έγκυρη H1 μετάβαση.
    Το ``shift(-H)`` μεταφέρει το realized target στο origin, ενώ τα
    trailing predictors δεν χρησιμοποιούν μελλοντικές αποδόσεις.
    """

    model_data = valid_returns.copy().reset_index(drop=True)
    raw_returns = model_data["log_return"]
    adjusted_returns = model_data["adjusted_log_return"]

    for label, window in zip(("short", "medium", "long"), specification.windows):
        model_data[f"vol_{label}_{window}"] = adjusted_returns.rolling(
            window=window,
            min_periods=window,
        ).std(ddof=1)
        model_data[f"rolling_raw_{window}"] = raw_returns.rolling(
            window=window,
            min_periods=window,
        ).std(ddof=1)

    horizon = specification.forecast_horizon
    model_data["target_raw_future_volatility"] = raw_returns.rolling(
        window=horizon,
        min_periods=horizon,
    ).std(ddof=1).shift(-horizon)
    model_data["target_end_timestamp"] = model_data["timestamp"].shift(-horizon)

    return model_data


def _select_training_rows(
    model_data: pd.DataFrame,
    *,
    fold_start: pd.Timestamp,
    feature_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Επιλέγει μόνο rows με πλήρη στόχο πριν από το refit cutoff."""

    required = list(feature_columns) + [
        "target_raw_future_volatility",
        "target_end_timestamp",
    ]
    training = model_data.loc[
        model_data["target_end_timestamp"].lt(fold_start)
        & model_data[required].notna().all(axis=1)
    ].copy()

    if training.empty or not (training["target_end_timestamp"] < fold_start).all():
        raise ValueError("No leakage-safe completed targets exist for this fold.")

    return training


def _validate_forecast_frame(
    forecasts: pd.DataFrame,
    *,
    model_columns: tuple[str, ...],
) -> None:
    """Απορρίπτει ελλιπή, μη ευθυγραμμισμένα ή μη θετικά forecasts."""

    if forecasts.empty:
        raise ValueError("No forecasts were produced.")
    if not isinstance(forecasts.index, pd.DatetimeIndex):
        raise TypeError("Forecast origins must use a DatetimeIndex.")
    if forecasts.index.tz is None or not forecasts.index.is_unique:
        raise ValueError("Forecast origins must be timezone-aware and unique.")
    if not forecasts.index.is_monotonic_increasing:
        raise ValueError("Forecast origins must be chronologically ordered.")

    required = (
        "evaluation_month",
        "fold_start",
        "target_end_timestamp",
        "realized_raw_volatility",
    ) + model_columns
    missing = sorted(set(required) - set(forecasts.columns))
    if missing:
        raise ValueError(f"Forecast frame is missing columns: {missing}.")

    numeric = forecasts[["realized_raw_volatility", *model_columns]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Forecast frame contains missing or nonfinite values.")
    if (forecasts["realized_raw_volatility"] < 0).any():
        raise ValueError("Realized volatility must be non-negative.")
    if (forecasts[list(model_columns)] <= 0).any().any():
        raise ValueError("All forecast volatility values must be positive.")
    if not (forecasts["fold_start"] <= forecasts.index).all():
        raise ValueError("A forecast origin precedes its refit cutoff.")
    if not (forecasts["target_end_timestamp"] > forecasts.index).all():
        raise ValueError("A future target does not end after its origin.")


def run_volatility_walk_forward(
    *,
    dataset_name: str,
    specification: VolatilityForecastSpec,
) -> VolatilityWalkForwardResult:
    """Εκτελεί το παγωμένο H1 experiment για ένα registered dataset.

    Parameters
    ----------
    dataset_name : str
        Logical H1 name του κεντρικού data registry.
    specification : VolatilityForecastSpec
        Ίδια, προδηλωμένη ρύθμιση για όλα τα assets.

    Returns
    -------
    VolatilityWalkForwardResult
        Wide forecasts συμβατά με ``build_forecast_ledger`` και
        διαγνωστικά ανά ημερολογιακό μήνα.

    Raises
    ------
    ValueError
        Αν αποτύχει data, temporal, model ή forecast integrity gate.

    Notes
    -----
    Δεν γράφει files. Το caller αποφασίζει αν θα διατηρήσει ledgers.
    Η monthly GARCH εκτίμηση μπορεί να είναι υπολογιστικά ακριβή.
    """

    if not isinstance(specification, VolatilityForecastSpec):
        raise TypeError("specification must be VolatilityForecastSpec.")

    metadata = get_dataset_metadata(dataset_name)
    if pd.Timedelta(metadata.expected_frequency) != pd.Timedelta("1h"):
        raise ValueError(f"Dataset {dataset_name!r} is not H1.")
    if not metadata.filename.startswith("h1/"):
        raise ValueError(f"Dataset {dataset_name!r} is outside the registered H1 source set.")

    # Δεν ενεργοποιούμε cleaning: διπλότυπα ή κακή σειρά δεν αφαιρούνται σιωπηρά.
    raw_data = DataPipeline(clean=False).run(dataset_name)
    timestamps = raw_data["timestamp"]
    if timestamps.isna().any() or not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError("H1 timestamps must be complete, unique, and ordered.")

    quote_report = BidAskMidValidator().validate(raw_data)
    if quote_report.nonfinite_close_quotes:
        raise ValueError("H1 close quotes contain missing or nonfinite values.")

    data = select_mid_ohlc(raw_data)
    DatasetValidator().validate(data)
    transition_mask = FixedFrequencyTransitionPolicy(
        expected_frequency=metadata.expected_frequency,
    ).build_mask(data)
    valid_timestamps = data.loc[transition_mask, "timestamp"].reset_index(drop=True)
    calendar = _build_evaluation_calendar(valid_timestamps, specification)

    feature_columns = tuple(
        f"vol_{label}_{window}"
        for label, window in zip(("short", "medium", "long"), specification.windows)
    )
    model_columns = (
        "HAR",
        "GARCH_student_t",
        *(f"rolling_{window}" for window in specification.windows),
    )
    forecast_parts: list[pd.DataFrame] = []
    fold_rows: list[dict[str, object]] = []

    for evaluation_month, origins in calendar.groupby("evaluation_month", sort=True):
        fold_start = origins["timestamp"].iloc[0]
        expected_timestamps = pd.DatetimeIndex(origins["timestamp"], name="timestamp")

        # Ο factor profile εκτιμάται εκ νέου μόνο από timestamps πριν από
        # το fold_start. Ο ίδιος profile εφαρμόζεται σε όλο το OOS fold.
        feature_pipeline = FeaturePipeline(
            features={
                "intraday_volatility_seasonality": {
                    "instances": [
                        {
                            "input": "log_return",
                            "timestamp": "timestamp",
                            "timeframe": None,
                            "outputs": [
                                {
                                    "col": "adjusted_log_return",
                                    "factor_col": "intraday_seasonality_factor",
                                    "slot_minutes": 60,
                                    "fit_before": fold_start,
                                }
                            ],
                        }
                    ]
                }
            }
        )
        feature_data = feature_pipeline.run(
            data,
            valid_transition_mask=transition_mask,
        )
        valid_returns = feature_data.loc[
            transition_mask,
            ["timestamp", "log_return", "adjusted_log_return"],
        ].copy()

        if len(valid_returns) != len(valid_timestamps):
            raise ValueError("Feature and calendar valid-return counts differ.")
        if not valid_returns["timestamp"].reset_index(drop=True).equals(valid_timestamps):
            raise ValueError("Feature and calendar timestamps are misaligned.")
        if not np.isfinite(
            valid_returns[["log_return", "adjusted_log_return"]].to_numpy(dtype=float)
        ).all():
            raise ValueError("Valid H1 transitions contain nonfinite returns.")

        model_data = _add_volatility_columns(valid_returns, specification)
        training = _select_training_rows(
            model_data,
            fold_start=fold_start,
            feature_columns=feature_columns,
        )
        evaluation = model_data.loc[
            model_data["timestamp"].isin(expected_timestamps)
        ].copy()

        if len(evaluation) != len(expected_timestamps):
            raise ValueError("A monthly fold lost eligible evaluation origins.")
        if not pd.DatetimeIndex(evaluation["timestamp"]).equals(expected_timestamps):
            raise ValueError("Monthly evaluation origin ordering changed.")

        required_evaluation = [
            *feature_columns,
            *(f"rolling_raw_{window}" for window in specification.windows),
            "target_raw_future_volatility",
            "target_end_timestamp",
        ]
        if evaluation[required_evaluation].isna().any().any():
            raise ValueError("A monthly fold contains incomplete evaluation data.")
        if not evaluation["target_end_timestamp"].reset_index(drop=True).equals(
            origins["target_end_timestamp"].reset_index(drop=True)
        ):
            raise ValueError("Future target endpoints differ from the frozen calendar.")

        # Το HAR μαθαίνει απευθείας raw future volatility. Έτσι δεν
        # χρησιμοποιεί πραγματικούς μελλοντικούς seasonal factors.
        har_model = HARModel(include_intercept=True)
        har_result = har_model.fit(
            features=training[list(feature_columns)],
            target=training["target_raw_future_volatility"],
            cov_type="HAC",
            hac_maxlags=specification.forecast_horizon - 1,
        )
        har_forecast = har_model.predict(
            fitted_result=har_result,
            features=evaluation[list(feature_columns)],
        )

        # GARCH parameters παγώνουν στο fold_start. Το πλήρες raw-return
        # container επιτρέπει μόνο sequential OOS filtering μετά το cutoff.
        raw_return_series = model_data.set_index("timestamp")["log_return"]
        garch_model = GARCHModel(
            p=1,
            q=1,
            mean="constant",
            distribution="t",
            return_scale=specification.garch_return_scale,
        )
        garch_result = garch_model.fit(raw_return_series, last_obs=fold_start)
        convergence_flag = getattr(garch_result, "convergence_flag", None)
        if convergence_flag is not None and convergence_flag != 0:
            raise ValueError(
                f"GARCH did not converge for {dataset_name} in {evaluation_month}."
            )
        garch_variance = garch_result.forecast(
            horizon=specification.forecast_horizon,
            start=fold_start,
            align="origin",
            reindex=False,
        ).variance.loc[expected_timestamps]
        garch_variance_values = (
            garch_variance.to_numpy(dtype=float)
            / (specification.garch_return_scale ** 2)
        )
        if garch_variance_values.shape != (
            len(expected_timestamps),
            specification.forecast_horizon,
        ):
            raise ValueError("GARCH forecast horizon or origin count changed.")
        if not np.isfinite(garch_variance_values).all() or (garch_variance_values <= 0).any():
            raise ValueError("GARCH produced nonfinite or nonpositive variances.")

        forecast_frame = pd.DataFrame(index=expected_timestamps)
        forecast_frame["evaluation_month"] = evaluation_month
        forecast_frame["fold_start"] = fold_start
        forecast_frame["target_end_timestamp"] = evaluation["target_end_timestamp"].array
        forecast_frame["realized_raw_volatility"] = evaluation[
            "target_raw_future_volatility"
        ].to_numpy(dtype=float)
        forecast_frame["HAR"] = har_forecast.to_numpy(dtype=float)
        forecast_frame["GARCH_student_t"] = np.sqrt(garch_variance_values.mean(axis=1))
        for window in specification.windows:
            forecast_frame[f"rolling_{window}"] = evaluation[
                f"rolling_raw_{window}"
            ].to_numpy(dtype=float)

        _validate_forecast_frame(forecast_frame, model_columns=model_columns)
        forecast_parts.append(forecast_frame)
        fold_rows.append(
            {
                "evaluation_month": evaluation_month,
                "fold_start": fold_start,
                "fold_end": expected_timestamps[-1],
                "training_targets": len(training),
                "last_training_target_end": training["target_end_timestamp"].max(),
                "evaluation_origins": len(expected_timestamps),
                "garch_convergence_flag": convergence_flag,
            }
        )

    forecasts = pd.concat(forecast_parts).sort_index()
    expected_index = pd.DatetimeIndex(calendar["timestamp"], name="timestamp")
    if not forecasts.index.equals(expected_index):
        raise ValueError("Final forecasts do not match the frozen OOS calendar.")
    _validate_forecast_frame(forecasts, model_columns=model_columns)

    return VolatilityWalkForwardResult(
        forecasts=forecasts,
        fold_summary=pd.DataFrame(fold_rows),
    )


__all__ = [
    "VolatilityForecastSpec",
    "VolatilityWalkForwardResult",
    "run_volatility_walk_forward",
]
