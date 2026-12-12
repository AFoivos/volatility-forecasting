"""GARCH(p, q) model."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Literal

import numpy as np
import pandas as pd

from arch.univariate import arch_model
from arch.univariate.base import ARCHModelResult


MeanModel = Literal["constant", "zero"]

InnovationDistribution = Literal["normal", "t"]

CovarianceType = Literal["robust", "classic"]

DisplayMode = Literal["off", "final"]


@dataclass(frozen=True)
class GARCHModel:
    """Settings for a GARCH model from the arch package."""

    p: int = 1
    q: int = 1
    mean: MeanModel = "constant"
    distribution: InnovationDistribution = "normal"
    return_scale: float = 100.0

    def __post_init__(self) -> None:
        self._validate_positive_integer(self.p, parameter_name="p")
        self._validate_positive_integer(self.q, parameter_name="q")
        supported_mean_models = {"constant", "zero"}

        if self.mean not in supported_mean_models:
            raise ValueError(
                f"Unsupported mean model {self.mean!r}. "
                f"Supported values: {sorted(supported_mean_models)}."
            )

        supported_distributions = {"normal", "t"}

        if self.distribution not in supported_distributions:
            raise ValueError(
                f"Unsupported innovation distribution "
                f"{self.distribution!r}. "
                "Supported values: "
                f"{sorted(supported_distributions)}."
            )

        if not isinstance(self.return_scale, Real) or isinstance(self.return_scale, bool):
            raise TypeError("return_scale must be a real number.")

        if not np.isfinite(self.return_scale):
            raise ValueError("return_scale must be finite.")

        if self.return_scale <= 0:
            raise ValueError("return_scale must be greater than zero.")

    def fit(
        self,
        returns: pd.Series,
        *,
        last_obs: int | str | pd.Timestamp | None = None,
        update_freq: int = 0,
        disp: DisplayMode = "off",
        cov_type: CovarianceType = "robust",
        optimizer_maxiter: int | None = None,
        optimizer_ftol: float | None = None,
        starting_values: np.ndarray | None = None,
    ) -> ARCHModelResult:
        """Fit the model. Returns are scaled first to help the optimizer."""
        self._validate_fit_configuration(update_freq=update_freq, disp=disp, cov_type=cov_type)
        optimizer_options = {}
        if optimizer_maxiter is not None:
            self._validate_positive_integer(optimizer_maxiter, parameter_name="optimizer_maxiter")
            optimizer_options["maxiter"] = optimizer_maxiter
        if optimizer_ftol is not None:
            if isinstance(optimizer_ftol, bool) or not isinstance(optimizer_ftol, Real):
                raise TypeError("optimizer_ftol must be a real number.")
            if not np.isfinite(optimizer_ftol) or optimizer_ftol <= 0:
                raise ValueError("optimizer_ftol must be positive and finite.")
            optimizer_options["ftol"] = float(optimizer_ftol)

        if not isinstance(returns, pd.Series):
            raise TypeError("returns must be a pandas Series.")

        if returns.empty:
            raise ValueError("returns must not be empty.")

        if not pd.api.types.is_numeric_dtype(returns):
            raise TypeError("returns must contain numeric values.")

        if returns.isna().any():
            raise ValueError(
                "returns contain missing values. "
                "Resolve the modeling-sample / gap policy before "
                "fitting the GARCH model."
            )

        return_values = returns.to_numpy(dtype=float, copy=False)

        if not np.isfinite(return_values).all():
            raise ValueError("returns must contain only finite values.")

        scaled_returns = returns.astype(float) * float(self.return_scale)
        model = arch_model(
            scaled_returns,
            mean=self.mean,
            vol="GARCH",
            p=self.p,
            o=0,
            q=self.q,
            power=2.0,
            dist=self.distribution,
            rescale=False,
        )

        fitted_result = model.fit(
            update_freq=update_freq,
            disp=disp,
            cov_type=cov_type,
            show_warning=True,
            last_obs=last_obs,
            options=optimizer_options or None,
            starting_values=starting_values,
        )

        return fitted_result

    @staticmethod
    def _validate_positive_integer(value: int, *, parameter_name: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{parameter_name} must be an integer.")

        if value <= 0:
            raise ValueError(f"{parameter_name} must be greater than zero.")

    @staticmethod
    def _validate_fit_configuration(*, update_freq: int, disp: str, cov_type: str) -> None:
        if not isinstance(update_freq, int) or isinstance(update_freq, bool):
            raise TypeError("update_freq must be an integer.")

        if update_freq < 0:
            raise ValueError("update_freq must be greater than or equal to zero.")

        supported_display_modes = {"off", "final"}

        if disp not in supported_display_modes:
            raise ValueError(
                f"Unsupported disp value {disp!r}. "
                f"Supported values: {sorted(supported_display_modes)}."
            )

        supported_covariance_types = {"robust", "classic"}

        if cov_type not in supported_covariance_types:
            raise ValueError(
                f"Unsupported cov_type {cov_type!r}. "
                "Supported values: "
                f"{sorted(supported_covariance_types)}."
            )


__all__ = ["GARCHModel"]
