"""Parameterized expanding volatility research pipeline.

Το Notebook 20 δηλώνει configuration και παρουσιάζει results. Η reusable
ροή εδώ συνδέει DataPipeline, return/seasonality preparation, HARModel,
Student-t GARCH και υπάρχοντα metrics/ledger APIs. Δεν απαιτεί παλιά CSV
ledgers ούτε κρυφές functions από προηγούμενα notebook kernels.

H1 inputs αποτελούν νέο transfer experiment: ίδια observation-count
windows με τα 30m experiments, διαφορετική χρονική έννοια και νέο ID.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.data import DataPipeline, get_dataset_metadata
from src.evaluation import build_forecast_ledger, evaluate_volatility_forecast
from src.evaluation.forecast_ledger import FORECAST_LEDGER_COLUMNS
from src.evaluation.volatility_research import diagnose_model_residuals
from src.features.volatility_forecast import (
    build_volatility_targets, prepare_forecast_returns,
    prepare_volatility_fold, projected_intraday_factors,
)
from src.features.intraday_seasonality import IntradaySeasonalityProfile
from src.models.garch_estimation import fit_research_garch
from src.models.har import HARModel
from src.utils import PathManager


@dataclass(frozen=True)
class VolatilityForecastConfig:
    """Explicit research assumptions, independent of physical filenames.

    Parameters
    ----------
    evaluation_start : str
        Πρώτο UTC forecast origin προς αξιολόγηση. Monthly parameters
        fitted πριν από την αρχή του αντίστοιχου calendar month.
    windows : tuple[int, int, int]
        HAR/rolling observation-count windows. Defaults: 48/240/960.
    horizon : int
        Επόμενα valid returns, default 48. Δεν είναι annualized sigma.
    timestamp_semantics : {"bar_open", "bar_close"}
        Υπόθεση source candle labels, default bar_open.
    garch_return_scale : float
        Αριθμητική κλίμακα GARCH fit, default 1000.
    garch_optimizer_maxiter : int
        SLSQP iteration limit, default 1000.
    garch_optimizer_ftol : float
        SLSQP convergence tolerance, default 0.001. Failed default fits
        use fixed training-only initializations; no test-metric selection.
    training_start, evaluation_end : str | None
        Inclusive history start / exclusive selected-sample end, or None.
    refit_months : int
        Calendar block length, anchored at evaluation-start month.
    enabled_models : tuple[str, ...]
        HAR, GARCH_raw_normal, GARCH_adjusted_normal, GARCH_student_t.
        Rolling baselines always use the three configured windows.
    garch_p, garch_q : int
        Positive GARCH orders; distribution follows the selected variant.
    garch_mean : {"constant", "zero"}
        Mean equation used consistently across GARCH variants.
    model_diagnostic_lags : tuple[int, ...]
        Training residual Ljung-Box lags; ARCH LM uses the largest lag.
    model_diagnostic_max_observations : int
        Training residual tail limit, default 12000.
    """

    evaluation_start: str = "2026-01-01T00:00:00Z"
    windows: tuple[int, int, int] = (48, 240, 960)
    horizon: int = 48
    timestamp_semantics: str = "bar_open"
    garch_return_scale: float = 1000.0
    garch_optimizer_maxiter: int = 1000
    garch_optimizer_ftol: float = 0.001
    training_start: str | None = None
    evaluation_end: str | None = None
    refit_months: int = 1
    garch_p: int = 1
    garch_q: int = 1
    garch_mean: str = "constant"
    enabled_models: tuple[str, ...] = (
        "HAR", "GARCH_raw_normal", "GARCH_adjusted_normal", "GARCH_student_t",
    )
    model_diagnostic_lags: tuple[int, ...] = (24, 48)
    model_diagnostic_max_observations: int = 12000

    def __post_init__(self) -> None:
        if len(self.windows) != 3 or any(
            isinstance(w, bool) or not isinstance(w, int) or w < 2
            for w in self.windows
        ) or tuple(sorted(set(self.windows))) != self.windows:
            raise ValueError("windows must contain three increasing integers >= 2.")
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon < 2:
            raise ValueError("horizon must be an integer >= 2.")
        start = pd.Timestamp(self.evaluation_start)
        if start.tz is None:
            raise ValueError("evaluation_start must specify a timezone.")
        if self.timestamp_semantics not in {"bar_open", "bar_close"}:
            raise ValueError("timestamp_semantics must be bar_open or bar_close.")
        if not np.isfinite(self.garch_return_scale) or self.garch_return_scale <= 0:
            raise ValueError("garch_return_scale must be positive and finite.")
        if isinstance(self.garch_optimizer_maxiter, bool) or not isinstance(self.garch_optimizer_maxiter, int) or self.garch_optimizer_maxiter < 1:
            raise ValueError("garch_optimizer_maxiter must be a positive integer.")
        if isinstance(self.garch_optimizer_ftol, bool) or not np.isfinite(self.garch_optimizer_ftol) or self.garch_optimizer_ftol <= 0:
            raise ValueError("garch_optimizer_ftol must be positive and finite.")
        for name in ("refit_months", "garch_p", "garch_q"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.garch_mean not in {"constant", "zero"}:
            raise ValueError("garch_mean must be constant or zero.")
        allowed = {"HAR", "GARCH_raw_normal", "GARCH_adjusted_normal", "GARCH_student_t"}
        if len(set(self.enabled_models)) != len(self.enabled_models) or not set(self.enabled_models) <= allowed:
            raise ValueError(f"enabled_models must be unique choices from {sorted(allowed)}.")
        for name in ("training_start", "evaluation_end"):
            value = getattr(self, name)
            if value is not None and pd.Timestamp(value).tz is None:
                raise ValueError(f"{name} must specify a timezone.")
        if self.training_start is not None and pd.Timestamp(self.training_start) >= start:
            raise ValueError("training_start must precede evaluation_start.")
        if self.evaluation_end is not None and pd.Timestamp(self.evaluation_end) <= start:
            raise ValueError("evaluation_end must follow evaluation_start.")
        if not self.model_diagnostic_lags or any(isinstance(lag, bool) or not isinstance(lag, int) or lag < 1
                                                for lag in self.model_diagnostic_lags):
            raise ValueError("model_diagnostic_lags must be positive integers.")
        if not isinstance(self.model_diagnostic_max_observations, int) or isinstance(self.model_diagnostic_max_observations, bool) or self.model_diagnostic_max_observations <= 2 * max(self.model_diagnostic_lags) + 5:
            raise ValueError("model_diagnostic_max_observations is too small for requested lags.")


@dataclass(frozen=True)
class VolatilityForecastResult:
    """Explicit outputs: scored ledger και χωριστά unscored/latest forecasts."""

    ledger: pd.DataFrame
    latest_forecasts: pd.DataFrame
    unscored_forecasts: pd.DataFrame
    metrics: pd.DataFrame
    fold_audit: pd.DataFrame
    manifest: dict


def _file_sha256(path: Path) -> str:
    """Fingerprint input/code bytes χωρίς να φορτώνεται όλο το αρχείο στη RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class VolatilityForecastPipeline:
    """Public entry point: pipeline.run(logical_dataset_name).

    Κάθε fit περιορίζεται σε information πριν από το refit cutoff. Το
    filtering εντός μήνα ενημερώνεται με νέα observed returns. Το newest
    forecast παράγεται ακόμη και όταν λείπει ο μελλοντικός target.
    """

    config: VolatilityForecastConfig = VolatilityForecastConfig()

    def run(
        self,
        dataset_name: str,
        *,
        progress: Callable[[str], None] | None = None,
    ) -> VolatilityForecastResult:
        """Loads, forecasts, scores και επιστρέφει αποτελέσματα χωρίς writes.

        Raises
        ------
        ValueError
            Για ασύμβατη συχνότητα, ελλιπές history, failed convergence ή
            μη θετικά forecasts. Δεν γίνεται σιωπηλό clipping/skipping.
        """
        metadata = get_dataset_metadata(dataset_name)
        interval = pd.Timedelta(metadata.expected_frequency)
        minutes = interval.total_seconds() / 60
        if minutes < 1 or minutes != int(minutes) or 1440 % int(minutes):
            raise ValueError("Frequency must be a whole-minute divisor of one day.")
        paths = PathManager()
        input_path = paths.get_data_path(metadata.filename)
        input_digest = _file_sha256(input_path)

        # Stage 1: validated raw data -> valid returns known at bar close.
        data = DataPipeline(clean=False).run(dataset_name)
        returns = prepare_forecast_returns(
            data, frequency=metadata.expected_frequency,
            timestamp_semantics=self.config.timestamp_semantics,
        )
        if self.config.training_start is not None:
            returns = returns.loc[returns.timestamp >= pd.Timestamp(self.config.training_start)].copy()
        if self.config.evaluation_end is not None:
            returns = returns.loc[returns.timestamp < pd.Timestamp(self.config.evaluation_end)].copy()
        raw = returns.set_index("timestamp").log_return
        targets = build_volatility_targets(raw, self.config.horizon)
        start = pd.Timestamp(self.config.evaluation_start).tz_convert("UTC")
        eligible_times = raw.index[raw.index >= start]
        if eligible_times.empty:
            raise ValueError("No observations at/after evaluation_start.")
        first_cutoff = start.normalize().replace(day=1)
        cutoffs = pd.date_range(first_cutoff, eligible_times.max(), freq=pd.offsets.MonthBegin(self.config.refit_months))
        specification = (
            f"volatility_{int(minutes)}min_{metadata.price_basis}_h{self.config.horizon}"
            f"_har{'_'.join(map(str, self.config.windows))}_garch{self.config.garch_p}{self.config.garch_q}"
            f"_refit{self.config.refit_months}months"
            f"_calendar_{self.config.timestamp_semantics}_v1"
        )
        # Different parameterizations must not share a specification ID.
        config_id = hashlib.sha256(json.dumps(asdict(self.config), sort_keys=True).encode()).hexdigest()[:12]
        specification += f"_{config_id}"
        model_names = [*self.config.enabled_models, *[
            f"rolling_{w}" for w in self.config.windows
        ]]
        predictions, audit_rows = [], []
        for cutoff in cutoffs:
            month = cutoff.strftime("%Y-%m")
            next_cutoff = cutoff + pd.offsets.MonthBegin(self.config.refit_months)
            if progress:
                progress(f"{metadata.symbol}: {self.config.refit_months}-month refit {month}")
            # A fold receives no prices from later months. Its forecasts
            # do not require future realized values or future timestamps.
            context = returns.loc[returns.timestamp < next_cutoff].copy()
            modeled, train, profile = prepare_volatility_fold(
                context, cutoff=cutoff, frequency=metadata.expected_frequency,
                windows=self.config.windows, horizon=self.config.horizon,
            )
            origins = modeled.index[
                (modeled.index >= max(start, cutoff)) & (modeled.index < next_cutoff)
            ]
            if origins.empty:
                continue
            forecast = self._predict_fold(modeled, train, profile, origins, cutoff, metadata.expected_frequency)
            forecast["evaluation_month"] = forecast.index.strftime("%Y-%m")
            forecast["fold_start"] = cutoff
            predictions.append(forecast)
            audit_rows.append({
                "evaluation_month": month, "refit_cutoff": cutoff,
                "training_rows": len(train), "forecast_origins": len(origins),
                "zero_training_targets": int((train.adjusted_target == 0).sum()),
                "last_training_origin": train.index.max(),
                "last_training_target_end": train.training_target_end.max(),
                "seasonality_fit_before": profile.fit_before,
                **forecast.attrs,
            })

        # Stage 2: scoring reads future targets only after forecasts exist.
        if not predictions:
            raise ValueError("No forecast origins in the selected refit windows.")
        forecast_frame = pd.concat(predictions).sort_index()
        scored = forecast_frame.join(targets).dropna(subset=list(targets.columns))
        ledger = build_forecast_ledger(
            scored, asset=metadata.symbol, forecast_horizon=self.config.horizon,
            specification_id=specification, model_columns=model_names,
        ) if not scored.empty else pd.DataFrame(columns=FORECAST_LEDGER_COLUMNS)
        unscored = forecast_frame.loc[~forecast_frame.index.isin(scored.index)].copy()
        last_origin = forecast_frame.index.max()
        latest = pd.DataFrame({
            "asset": metadata.symbol, "dataset": dataset_name,
            "specification_id": specification, "model": model_names,
            "forecast_origin": last_origin,
            "refit_cutoff": forecast_frame.loc[last_origin, "fold_start"],
            "horizon_valid_returns": self.config.horizon,
            "forecast_volatility": forecast_frame.loc[last_origin, model_names].to_numpy(dtype=float),
            "status": "UNSCORED_FUTURE_TARGET_NOT_AVAILABLE",
        })
        metric_rows = []
        for model in model_names:
            if not scored.empty:
                metrics = evaluate_volatility_forecast(scored.realized_raw_volatility, scored[model])
                metric_rows.append({
                    "asset": metadata.symbol, "model": model, "observations": len(scored),
                    "forecast_to_realized": scored[model].mean() / scored.realized_raw_volatility.mean(),
                    **metrics,
                })

        if _file_sha256(input_path) != input_digest:
            raise ValueError("Raw source changed during execution.")
        # Configuration, sources and code jointly identify this run.
        code_paths = [
            "src/data/registry.py", "src/data/pipeline.py", "src/data/quote_ohlc.py",
            "src/data/validation.py", "src/data/timestamps.py", "src/data/temporal_validation.py",
            "src/data/transition_policy.py", "src/features/returns.py", "src/features/pipeline.py",
            "src/features/intraday_seasonality.py", "src/features/volatility_forecast.py",
            "src/models/har.py", "src/models/garch.py", "src/models/volatility_pipeline.py",
            "src/models/garch_estimation.py", "src/evaluation/volatility_run.py",
            "src/evaluation/volatility_research.py",
            "src/evaluation/metrics.py", "src/evaluation/forecast_ledger.py",
        ]
        manifest = {
            "dataset": dataset_name, "metadata": asdict(metadata),
            "config": asdict(self.config), "specification_id": specification,
            "source_sha256": input_digest, "source_rows": len(data),
            "source_start": str(data.timestamp.min()), "source_end": str(data.timestamp.max()),
            "valid_returns": len(returns),
            "return_window_start": str(returns.timestamp.min()),
            "return_window_end": str(returns.timestamp.max()),
            "last_available_origin": str(last_origin), "scored_origins": len(scored),
            "unscored_origins": len(unscored),
            "units": "sample std of log returns; not annualized; not cumulative horizon return",
            "future_factor_policy": "calendar_grid_projection_from_training_profile",
            "research_status": "RETROSPECTIVE_TRANSFER_EXPERIMENT_NOT_UNTOUCHED_PROSPECTIVE",
            "code_sha256": {p: _file_sha256(paths.project_root / p) for p in code_paths},
        }
        import importlib.metadata
        manifest["runtime_versions"] = {
            package: importlib.metadata.version(package)
            for package in ("numpy", "pandas", "statsmodels", "arch")
        }
        import platform
        manifest["python_version"] = platform.python_version()
        manifest["runtime_versions"]["scipy"] = importlib.metadata.version("scipy")
        run_id = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        manifest["run_id"] = run_id
        return VolatilityForecastResult(
            ledger, latest, unscored, pd.DataFrame(metric_rows), pd.DataFrame(audit_rows), manifest,
        )

    def _predict_fold(
        self,
        modeled: pd.DataFrame,
        train: pd.DataFrame,
        profile: IntradaySeasonalityProfile,
        origins: pd.DatetimeIndex,
        cutoff: pd.Timestamp,
        frequency: str,
    ) -> pd.DataFrame:
        """Fit models και causal filtering, ανεξάρτητα από evaluation targets."""
        columns = [f"vol_{w}" for w in self.config.windows]
        features = modeled.loc[origins, columns]
        if features.isna().any().any():
            raise ValueError("Missing predictors at a requested origin.")
        factor_matrix = projected_intraday_factors(
            origins, profile, frequency=frequency, horizon=self.config.horizon,
        )
        forecast = pd.DataFrame(index=origins)
        optimizer_audit = {}
        if "HAR" in self.config.enabled_models:
            har = HARModel()
            fitted = har.fit(
                features=train[columns], target=train.adjusted_target,
                cov_type="HAC", hac_maxlags=self.config.horizon - 1,
            )
            forecast["HAR"] = har.predict(fitted_result=fitted, features=features) * np.sqrt(np.mean(factor_matrix**2, axis=1))
            optimizer_audit.update({f"HAR_coefficient_{name}": float(value) for name, value in fitted.params.items()})
            optimizer_audit["HAR_training_r_squared"] = float(fitted.rsquared)
            optimizer_audit.update({f"HAR_{name}": value for name, value in diagnose_model_residuals(
                fitted.resid, lags=self.config.model_diagnostic_lags,
                max_observations=self.config.model_diagnostic_max_observations,
            ).items()})
        for model_name in self.config.enabled_models:
            if not model_name.startswith("GARCH"):
                continue
            raw_model = model_name == "GARCH_raw_normal"
            distribution = "t" if model_name == "GARCH_student_t" else "normal"
            model_returns = modeled.log_return if raw_model else modeled.adjusted_log_return
            garch, garch_fit, fit_audit = fit_research_garch(
                model_returns, cutoff=cutoff,
                return_scale=self.config.garch_return_scale,
                optimizer_maxiter=self.config.garch_optimizer_maxiter,
                optimizer_ftol=self.config.garch_optimizer_ftol,
                p=self.config.garch_p, q=self.config.garch_q,
                mean=self.config.garch_mean, distribution=distribution,
            )
            variances = garch_fit.forecast(
                horizon=self.config.horizon, start=origins[0], align="origin", reindex=False,
            ).variance.loc[origins].to_numpy() / garch.return_scale**2
            factors = np.ones_like(factor_matrix) if raw_model else factor_matrix
            forecast[model_name] = np.sqrt(np.mean(variances * factors**2, axis=1))
            optimizer_audit.update({f"{model_name}_{name}": value for name, value in fit_audit.items()})
            optimizer_audit.update({f"{model_name}_parameter_{name}": float(value) for name, value in garch_fit.params.items()})
            training_residuals = garch_fit.std_resid.loc[garch_fit.std_resid.index < cutoff]
            optimizer_audit.update({f"{model_name}_{name}": value for name, value in diagnose_model_residuals(
                training_residuals, lags=self.config.model_diagnostic_lags,
                max_observations=self.config.model_diagnostic_max_observations,
            ).items()})
        for window in self.config.windows:
            forecast[f"rolling_{window}"] = modeled.loc[origins, f"rolling_{window}"]
        values = forecast.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid/non-positive volatility forecasts; no silent clipping.")
        forecast.attrs.update(optimizer_audit)
        return forecast


__all__ = ["VolatilityForecastConfig", "VolatilityForecastPipeline", "VolatilityForecastResult"]
