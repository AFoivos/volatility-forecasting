"""Προετοιμασία features και targets για reusable volatility forecasting.

Οι χρόνοι στη modeling sequence είναι availability times: για κερί που
σημειώνεται στο άνοιγμα, η close τιμή γίνεται γνωστή ένα interval αργότερα.
Τα παράθυρα μετρούν έγκυρα returns, όχι συνεχόμενες ημερολογιακές ώρες.
Οι future targets χρησιμοποιούνται αποκλειστικά σε training/evaluation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import FixedFrequencyTransitionPolicy
from src.features import FeaturePipeline
from src.features.intraday_seasonality import (
    IntradaySeasonalityProfile,
    IntradayVolatilitySeasonalityCalculator,
)


def prepare_forecast_returns(
    data: pd.DataFrame,
    *,
    frequency: str,
    timestamp_semantics: str = "bar_open",
) -> pd.DataFrame:
    """Υπολογίζει masked log returns και availability timestamps.

    Parameters
    ----------
    data : pd.DataFrame
        Canonical OHLC από DataPipeline, σε chronological UTC σειρά.
    frequency : str
        Αναμενόμενο interval από το dataset registry.
    timestamp_semantics : {"bar_open", "bar_close"}
        Ρητή υπόθεση για τη σημασία της χρονικής ετικέτας της πηγής.

    Returns
    -------
    pd.DataFrame
        timestamp/log_return, μόνο στις έγκυρες μεταβάσεις. Δεν γεμίζονται
        gaps και δεν παράγονται αποδόσεις πάνω από market closures.
    """
    if timestamp_semantics not in {"bar_open", "bar_close"}:
        raise ValueError("timestamp_semantics must be bar_open or bar_close.")
    timestamps = pd.DatetimeIndex(data.timestamp)
    if timestamps.tz is None or not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError("Forecast returns require unique, ordered, timezone-aware timestamps.")
    mask = FixedFrequencyTransitionPolicy(frequency).build_mask(data)
    features = FeaturePipeline(features={"log_return": {}}).run(
        data, valid_transition_mask=mask,
    )
    result = features.loc[features.log_return.notna(), ["timestamp", "log_return"]].copy()
    if timestamp_semantics == "bar_open":
        result["timestamp"] = result.timestamp + pd.Timedelta(frequency)
    if not np.isfinite(result.log_return.to_numpy()).all():
        raise ValueError("Non-finite log returns.")
    return result.reset_index(drop=True)


def build_volatility_targets(returns: pd.Series, horizon: int) -> pd.DataFrame:
    """Ευθυγραμμίζει std(r[t+1:t+h+1]) στο forecast origin t.

    Τα τελευταία horizon origins έχουν NaN targets και παραμένουν
    διαθέσιμα για inference. Το target_end αφορά πραγματικό observation
    time και δεν υποτίθεται ότι είναι origin + horizon * frequency.
    """
    if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 2:
        raise ValueError("horizon must be an integer >= 2.")
    return pd.DataFrame({
        "realized_raw_volatility": returns.rolling(horizon, min_periods=horizon)
        .std(ddof=1).shift(-horizon),
        "target_end_timestamp": pd.Series(returns.index, index=returns.index)
        .shift(-horizon),
    })


def prepare_volatility_fold(
    returns: pd.DataFrame,
    *,
    cutoff: pd.Timestamp,
    frequency: str,
    windows: tuple[int, ...],
    horizon: int,
) -> tuple[pd.DataFrame, pd.DataFrame, IntradaySeasonalityProfile]:
    """Fit train-only seasonality, rolling features και purged HAR train.

    Returns
    -------
    tuple
        Modeling frame με UTC DatetimeIndex, training subset του οποίου
        όλοι οι στόχοι τελειώνουν πριν το cutoff, και fitted profile.

    Raises
    ------
    ValueError
        Για ελλιπές preprocessing/training history. Δεν γίνεται clipping
        ή απόκρυψη invalid forecasts/targets.
    """
    slot_minutes = int(pd.Timedelta(frequency).total_seconds() / 60)
    calculator = IntradayVolatilitySeasonalityCalculator()
    profile = calculator.fit_profile(
        returns, slot_minutes=slot_minutes, fit_before=cutoff,
    )
    adjusted = calculator.apply_profile(
        returns, profile=profile, output_column="adjusted_log_return",
    ).set_index("timestamp")
    for window in windows:
        adjusted[f"vol_{window}"] = adjusted.adjusted_log_return.rolling(
            window, min_periods=window,
        ).std(ddof=1)
        adjusted[f"rolling_{window}"] = adjusted.log_return.rolling(
            window, min_periods=window,
        ).std(ddof=1)
    adjusted_targets = build_volatility_targets(adjusted.adjusted_log_return, horizon)
    adjusted["adjusted_target"] = adjusted_targets.realized_raw_volatility
    adjusted["training_target_end"] = adjusted_targets.target_end_timestamp
    predictors = [f"vol_{window}" for window in windows]
    train = adjusted.loc[adjusted.training_target_end < cutoff].dropna(
        subset=[*predictors, "adjusted_target"],
    ).copy()
    if len(train) <= horizon + len(windows) + 2:
        raise ValueError(f"Insufficient purged HAR training history before {cutoff}.")
    # Flat historical windows legitimately have sigma=0. OLS can learn
    # from those observations; QLIKE's strictly-positive forecast rule
    # must not be confused with the training target's nonnegative domain.
    # Preserve them rather than silently dropping rows or adding epsilon.
    if (train.adjusted_target < 0).any():
        raise ValueError("Negative HAR training target.")
    return adjusted, train, profile


def projected_intraday_factors(
    origins: pd.DatetimeIndex,
    profile: IntradaySeasonalityProfile,
    *,
    frequency: str,
    horizon: int,
) -> np.ndarray:
    """Προβάλλει factors με origin + k*frequency, χωρίς future timestamps.

    Notes
    -----
    Αυτό είναι ρητή calendar-grid προσέγγιση για re-seasonalization. Δεν
    προβλέπει holidays, closures ή missing bars της observation-time
    sequence. Σε σχέση με τα retrospective notebooks 09/10 δεν διαβάζει
    τις πραγματικές μελλοντικές θέσεις των observations. Απαιτεί νέα
    specification και νέα αξιολόγηση, ιδίως σε αγορές που κλείνουν.
    """
    columns = []
    for step in range(1, horizon + 1):
        future_grid = origins + step * pd.Timedelta(frequency)
        slots = (future_grid.hour * 60 + future_grid.minute) // profile.slot_minutes
        factors = profile.factors.reindex(slots).to_numpy(dtype=float)
        if not np.isfinite(factors).all() or (factors <= 0).any():
            raise ValueError("Training profile does not cover projected intraday slots.")
        columns.append(factors)
    return np.column_stack(columns)


__all__ = [
    "prepare_forecast_returns", "build_volatility_targets",
    "prepare_volatility_fold", "projected_intraday_factors",
]
