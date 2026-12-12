"""HAR volatility model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import RegressionResultsWrapper


CovarianceType = Literal["nonrobust", "HAC"]


@dataclass(frozen=True)
class HARModel:
    """Linear regression on volatility over several past windows."""

    include_intercept: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.include_intercept, bool):
            raise TypeError("include_intercept must be a boolean.")

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
        *,
        cov_type: CovarianceType = "nonrobust",
        hac_maxlags: int | None = None,
    ) -> RegressionResultsWrapper:
        """Fit with OLS. Standard errors can be Newey-West."""
        self._validate_covariance_configuration(cov_type=cov_type, hac_maxlags=hac_maxlags)
        self._validate_features(features)
        self._validate_target(target)

        if not features.index.equals(target.index):
            raise ValueError("features and target must have identical indexes in identical order.")

        feature_data = features.astype(float).copy()
        target_data = target.astype(float).copy()
        design_matrix = self._build_design_matrix(feature_data)
        ols_model = sm.OLS(target_data, design_matrix)

        if cov_type == "nonrobust":
            fitted_result = ols_model.fit()
        else:
            fitted_result = ols_model.fit(cov_type="HAC", cov_kwds={"maxlags": hac_maxlags})

        return fitted_result

    def predict(self, fitted_result: RegressionResultsWrapper, features: pd.DataFrame) -> pd.Series:
        """Forecast with the fitted coefficients."""
        if not isinstance(fitted_result, RegressionResultsWrapper):
            raise TypeError("fitted_result must be a statsmodels RegressionResultsWrapper.")

        self._validate_features(features)
        fitted_exog_names = list(fitted_result.model.exog_names)

        if self.include_intercept:
            expected_predictor_names = [
                column_name for column_name in fitted_exog_names if column_name != "const"
            ]
        else:
            expected_predictor_names = fitted_exog_names

        provided_predictor_names = list(features.columns)
        missing_predictors = sorted(set(expected_predictor_names) - set(provided_predictor_names))
        unexpected_predictors = sorted(
            set(provided_predictor_names) - set(expected_predictor_names)
        )

        if missing_predictors:
            raise ValueError(
                f"Prediction features are missing required predictors: {missing_predictors}."
            )

        if unexpected_predictors:
            raise ValueError(
                f"Prediction features contain unexpected predictors: {unexpected_predictors}."
            )

        ordered_features = features.loc[:, expected_predictor_names].astype(float).copy()
        design_matrix = self._build_design_matrix(ordered_features)
        design_matrix = design_matrix.loc[:, fitted_exog_names]
        predicted_values = fitted_result.predict(design_matrix)

        return pd.Series(
            np.asarray(predicted_values, dtype=float), index=features.index, name="prediction"
        )

    @staticmethod
    def _validate_features(features: pd.DataFrame) -> None:
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a pandas DataFrame.")

        if features.empty:
            raise ValueError("features must not be empty.")

        if features.shape[1] == 0:
            raise ValueError("features must contain at least one predictor column.")

        if not features.columns.is_unique:
            raise ValueError("features must have unique column names.")

        non_numeric_columns = [
            column_name
            for column_name in features.columns
            if not pd.api.types.is_numeric_dtype(features[column_name])
        ]

        if non_numeric_columns:
            raise TypeError(
                f"All feature columns must be numeric. Non-numeric columns: {non_numeric_columns}."
            )

        if features.isna().any().any():
            raise ValueError(
                "features contain missing values. "
                "Resolve the modeling-sample policy before fitting "
                "or predicting."
            )

        feature_values = features.to_numpy(dtype=float, copy=False)

        if not np.isfinite(feature_values).all():
            raise ValueError("features must contain only finite values.")

    @staticmethod
    def _validate_target(target: pd.Series) -> None:
        if not isinstance(target, pd.Series):
            raise TypeError("target must be a pandas Series.")

        if target.empty:
            raise ValueError("target must not be empty.")

        if not pd.api.types.is_numeric_dtype(target):
            raise TypeError("target must contain numeric values.")

        if target.isna().any():
            raise ValueError(
                "target contains missing values. Resolve the modeling-sample policy before fitting."
            )

        target_values = target.to_numpy(dtype=float, copy=False)

        if not np.isfinite(target_values).all():
            raise ValueError("target must contain only finite values.")

    def _build_design_matrix(self, features: pd.DataFrame) -> pd.DataFrame:
        if not self.include_intercept:
            return features.copy()

        return sm.add_constant(features, has_constant="add")

    @staticmethod
    def _validate_covariance_configuration(*, cov_type: str, hac_maxlags: int | None) -> None:
        supported_covariance_types = {"nonrobust", "HAC"}

        if cov_type not in supported_covariance_types:
            raise ValueError(
                f"Unsupported cov_type {cov_type!r}. "
                "Supported values: "
                f"{sorted(supported_covariance_types)}."
            )

        if hac_maxlags is not None:
            if not isinstance(hac_maxlags, int) or isinstance(hac_maxlags, bool):
                raise TypeError("hac_maxlags must be an integer or None.")

            if hac_maxlags < 0:
                raise ValueError("hac_maxlags must be greater than or equal to zero.")

        if cov_type == "HAC" and hac_maxlags is None:
            raise ValueError("hac_maxlags is required when cov_type='HAC'.")

        if cov_type == "nonrobust" and hac_maxlags is not None:
            raise ValueError("hac_maxlags must be None when cov_type='nonrobust'.")


__all__ = ["HARModel"]
