"""Reusable diagnostics for the volatility predictability research workflow.

These functions do not load data, fit forecasting models, select winning
hyperparameters or place trades. Notebook 20 supplies explicitly selected
training/evaluation inputs and interprets the returned evidence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.stattools import acf, adfuller, kpss
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

from src.evaluation.metrics import evaluate_volatility_forecast
from src.features.volatility_forecast import build_volatility_targets


def diagnose_returns(
    returns: pd.Series,
    *,
    lags: tuple[int, ...] = (1, 6, 24, 48),
    arch_lags: int = 24,
    stationarity_maxlag: int = 24,
    stationarity_max_observations: int = 12000,
    dependence_max_observations: int = 12000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Describe a caller-selected training series and test its dependence.

    Returns
    -------
    tuple
        Distribution/stationarity summary, ACF table, Ljung-Box/ARCH table.
        ADF/KPSS use the last explicitly limited training observations;
        dependence tests use a separately limited tail. Distribution
        statistics use the full supplied series. These tests on a
        compressed valid-return sequence have observation-time semantics.

    Notes
    -----
    Tests on squared/absolute returns concern volatility dependence, not
    price direction or proof of useful out-of-sample forecast skill.
    KPSS boundary warnings remain visible; its reported p-value is bounded.
    """
    values = returns.dropna().astype(float)
    if not np.isfinite(values).all() or values.std() <= 0:
        raise ValueError("Diagnostics require finite, nonconstant returns.")
    if not lags or any(isinstance(lag, bool) or not isinstance(lag, int) or lag < 1 for lag in lags):
        raise ValueError("lags must contain positive integers.")
    for name, value in (("arch_lags", arch_lags), ("stationarity_maxlag", stationarity_maxlag),
                        ("stationarity_max_observations", stationarity_max_observations),
                        ("dependence_max_observations", dependence_max_observations)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    sample = values.tail(stationarity_max_observations)
    dependence = values.tail(dependence_max_observations)
    if len(dependence) <= max(max(lags), arch_lags) * 2 + 5 or len(sample) <= 2 * stationarity_maxlag + 5:
        raise ValueError("Insufficient observations for the requested diagnostic lags.")
    adf = adfuller(sample, maxlag=stationarity_maxlag, regression="c", autolag="AIC")
    kpss_result = kpss(sample, regression="c", nlags="auto")
    summary = pd.DataFrame([{
        "observations": len(values), "mean": values.mean(), "std": values.std(ddof=1),
        "skewness": values.skew(), "excess_kurtosis": values.kurt(),
        "zero_returns": int((values == 0).sum()), "stationarity_observations": len(sample),
        "stationarity_start": sample.index.min(), "stationarity_end": sample.index.max(),
        "ADF_statistic": adf[0], "ADF_p_value": adf[1], "ADF_used_lags": adf[2],
        "KPSS_statistic": kpss_result[0], "KPSS_p_value": kpss_result[1],
        "KPSS_used_lags": kpss_result[2],
        "dependence_observations": len(dependence),
        "dependence_start": dependence.index.min(), "dependence_end": dependence.index.max(),
    }])
    acf_rows, tests = [], []
    for name, series in (("returns", dependence), ("absolute_returns", dependence.abs()),
                         ("squared_returns", dependence**2)):
        coefficients = acf(series, nlags=max(lags), fft=True)
        acf_rows.extend({"series": name, "lag": lag, "acf": coefficients[lag]} for lag in lags)
        ljung = acorr_ljungbox(series, lags=list(lags), return_df=True)
        tests.extend({"test": "Ljung_Box", "series": name, "lags": lag,
                      "statistic": row.lb_stat, "p_value": row.lb_pvalue}
                     for lag, row in ljung.iterrows())
    arch = het_arch(dependence - dependence.mean(), nlags=arch_lags)
    tests.append({"test": "ARCH_LM", "series": "demeaned_returns", "lags": arch_lags,
                  "statistic": arch[0], "p_value": arch[1]})
    return summary, pd.DataFrame(acf_rows), pd.DataFrame(tests)


def study_current_future_volatility(
    returns: pd.Series,
    *,
    windows: tuple[int, int, int],
    horizon: int,
    cutoff: pd.Timestamp,
    n_bins: int = 5,
    elevated_state_threshold: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Study current/future volatility using train-fitted relative-state bins.

    Training labels must end strictly before cutoff; boundary-straddling
    labels are excluded. Evaluation origins start at cutoff. Report every
    non-overlapping phase, not a conveniently chosen sampling offset.
    Correlations and phase summaries are descriptive, not independent tests.
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("n_bins must be an integer >= 2.")
    if not np.isfinite(elevated_state_threshold) or elevated_state_threshold <= 0:
        raise ValueError("elevated_state_threshold must be positive and finite.")
    frame = build_volatility_targets(returns, horizon)
    for window in windows:
        frame[f"rolling_{window}"] = returns.rolling(window, min_periods=window).std(ddof=1)
    frame["relative_state"] = frame[f"rolling_{windows[0]}"] / frame[f"rolling_{windows[-1]}"]
    elevated = frame.relative_state >= elevated_state_threshold
    runs = (~elevated).cumsum()
    frame["elevated_persistence"] = elevated.astype(int).groupby(runs).cumsum()
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    train = frame.loc[frame.target_end_timestamp < cutoff].copy()
    evaluation = frame.loc[frame.index >= cutoff].copy()
    if len(train) < n_bins or evaluation.empty:
        raise ValueError("Insufficient purged training/evaluation coverage for state study.")
    internal = np.unique(np.quantile(train.relative_state, np.linspace(0, 1, n_bins+1)[1:-1]))
    edges = np.r_[-np.inf, internal, np.inf]
    conditional, correlation, phases = [], [], []
    for period, sample in (("training", train), ("evaluation", evaluation)):
        sample["state_bin"] = pd.cut(sample.relative_state, bins=edges, labels=False, include_lowest=True)
        table = sample.groupby("state_bin", observed=True).agg(
            observations=("relative_state", "size"), mean_state=("relative_state", "mean"),
            mean_elevated_persistence=("elevated_persistence", "mean"),
            mean_future_volatility=("realized_raw_volatility", "mean"),
            median_future_volatility=("realized_raw_volatility", "median"),
        ).reset_index().assign(period=period, actual_bins=len(edges)-1)
        conditional.append(table)
        for predictor in ("relative_state", "elevated_persistence", *[f"rolling_{w}" for w in windows]):
            correlation.append({"period": period, "predictor": predictor, "observations": len(sample),
                                "pearson": sample[predictor].corr(sample.realized_raw_volatility),
                                "spearman": sample[predictor].corr(sample.realized_raw_volatility, method="spearman")})
        for phase in range(horizon):
            subset = sample.iloc[phase::horizon]
            phases.append({"period": period, "phase": phase, "observations": len(subset),
                           "absolute_volatility_spearman": subset[f"rolling_{windows[0]}"].corr(
                               subset.realized_raw_volatility, method="spearman"),
                           "relative_state_spearman": subset.relative_state.corr(
                               subset.realized_raw_volatility, method="spearman")})
    return pd.concat(conditional, ignore_index=True), pd.DataFrame(correlation), pd.DataFrame(phases)


def summarize_har_design(features: pd.DataFrame) -> pd.DataFrame:
    """Training-only VIF including an intercept; no automatic feature removal."""
    design = sm.add_constant(features.astype(float), has_constant="add")
    return pd.DataFrame({"predictor": features.columns,
                         "VIF": [variance_inflation_factor(design.to_numpy(), i+1)
                                 for i in range(len(features.columns))]})


def diagnose_model_residuals(
    residuals: pd.Series,
    *,
    lags: tuple[int, ...] = (24, 48),
    max_observations: int = 12000,
) -> dict[str, float]:
    """Training residual whiteness diagnostics on an explicitly limited tail.

    For GARCH supply standardized residuals, for HAR regression residuals.
    HAR residual dependence is expected under overlapping labels; these
    numbers are diagnostics and do not automatically discard the model.
    """
    values = residuals.dropna().tail(max_observations)
    if not lags or len(values) <= 2*max(lags)+5:
        raise ValueError("Insufficient residual history for requested diagnostic lags.")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite model residuals.")
    audit = {"residual_diagnostic_observations": float(len(values))}
    for name, series in (("residual", values), ("squared_residual", values**2)):
        table = acorr_ljungbox(series, lags=list(lags), return_df=True)
        audit.update({f"{name}_Ljung_Box_p_{lag}": float(row.lb_pvalue)
                      for lag, row in table.iterrows()})
    audit["residual_ARCH_LM_p"] = float(het_arch(values, nlags=max(lags))[1])
    return audit


def summarize_forecast_periods(ledger: pd.DataFrame) -> pd.DataFrame:
    """Return per-month/model metrics without choosing models from them."""
    rows = []
    for (asset, specification, month, model), group in ledger.groupby(
        ["asset", "specification_id", "evaluation_month", "model"], sort=True,
    ):
        rows.append({"asset": asset, "specification_id": specification, "month": month,
                     "model": model, "observations": len(group),
                     **evaluate_volatility_forecast(group.realized_volatility, group.forecast_volatility)})
    return pd.DataFrame(rows)


__all__ = ["diagnose_returns", "study_current_future_volatility", "summarize_forecast_periods",
           "summarize_har_design", "diagnose_model_residuals"]
