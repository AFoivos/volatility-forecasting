"""Return calculations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd


ReturnType = Literal["simple", "log"]

SUPPORTED_RETURN_TYPES: tuple[ReturnType, ...] = ("simple", "log")

CANONICAL_RETURN_COLUMNS: Mapping[ReturnType, str] = MappingProxyType(
    {"simple": "simple_return", "log": "log_return"}
)


def get_canonical_return_column(return_type: object) -> str:
    """Column name for simple or log returns."""
    if not isinstance(return_type, str):
        raise TypeError("return_type must be a string.")

    try:
        return CANONICAL_RETURN_COLUMNS[return_type]
    except KeyError as error:
        raise ValueError(
            f"Unsupported return_type {return_type!r}. Available values: {SUPPORTED_RETURN_TYPES}."
        ) from error


@dataclass(frozen=True)
class ReturnCalculator:
    """Simple, log and cumulative returns."""

    def add_simple_returns(
        self,
        df: pd.DataFrame,
        price_column: str = "close",
        output_column: str = CANONICAL_RETURN_COLUMNS["simple"],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Add simple returns. Returns across gaps become NaN."""
        result = df.copy()
        simple_returns = result[price_column].pct_change()

        if valid_transition_mask is not None:
            if not isinstance(valid_transition_mask, pd.Series):
                raise TypeError("valid_transition_mask must be a pandas Series or None.")

            if not pd.api.types.is_bool_dtype(valid_transition_mask.dtype):
                raise TypeError("valid_transition_mask must have boolean dtype.")

            if not valid_transition_mask.index.equals(result.index):
                raise ValueError(
                    "valid_transition_mask must have exactly the same index as the input DataFrame."
                )

            simple_returns = simple_returns.where(valid_transition_mask)

        result[output_column] = simple_returns

        return result

    def add_log_returns(
        self,
        df: pd.DataFrame,
        price_column: str = "close",
        output_column: str = CANONICAL_RETURN_COLUMNS["log"],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Add log returns. Returns across gaps become NaN."""
        result = df.copy()
        log_prices = np.log(result[price_column])
        log_returns = log_prices.diff()

        if valid_transition_mask is not None:
            if not isinstance(valid_transition_mask, pd.Series):
                raise TypeError("valid_transition_mask must be a pandas Series or None.")

            if not pd.api.types.is_bool_dtype(valid_transition_mask.dtype):
                raise TypeError("valid_transition_mask must have boolean dtype.")

            if not valid_transition_mask.index.equals(result.index):
                raise ValueError(
                    "valid_transition_mask must have exactly the same index as the input DataFrame."
                )

            log_returns = log_returns.where(valid_transition_mask)

        result[output_column] = log_returns

        return result

    def add_cumulative_returns(
        self,
        df: pd.DataFrame,
        return_column: str = CANONICAL_RETURN_COLUMNS["simple"],
        output_column: str = "cumulative_return",
    ) -> pd.DataFrame:
        """Add cumulative returns."""
        result = df.copy()
        growth_factors = 1 + result[return_column]
        cumulative_growth = growth_factors.cumprod()
        result[output_column] = cumulative_growth - 1

        return result

    def add_all(
        self, df: pd.DataFrame, valid_transition_mask: pd.Series | None = None
    ) -> pd.DataFrame:
        """Add all three."""
        result = self.add_simple_returns(df, valid_transition_mask=valid_transition_mask)
        result = self.add_log_returns(result, valid_transition_mask=valid_transition_mask)
        result = self.add_cumulative_returns(result)

        return result


__all__ = [
    "CANONICAL_RETURN_COLUMNS",
    "ReturnCalculator",
    "ReturnType",
    "SUPPORTED_RETURN_TYPES",
    "get_canonical_return_column",
]
