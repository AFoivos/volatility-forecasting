"""
Leakage-safe χαρακτηριστικά κατεύθυνσης από ιστορικό price action.

Το module περιέχει έναν μικρό calculation component για features που
περιγράφουν την πρόσφατη κατεύθυνση και τη θέση της τιμής. Δεν αποφασίζει
BUY, SELL ή HOLD και δεν καταναλώνει μελλοντικές αποδόσεις.

Χρονικό συμβόλαιο
-----------------
Κάθε output στη γραμμή t χρησιμοποιεί μόνο:

- το OHLC candle της γραμμής t,
- returns μέχρι και τη γραμμή t,
- OHLC observations αυστηρά πριν από τη γραμμή t όταν κατασκευάζεται
  προηγούμενο rolling range.

Η downstream έρευνα πρέπει να θεωρεί τα outputs διαθέσιμα μετά το κλείσιμο
του candle t. Αν η υποθετική συναλλαγή εκτελείται νωρίτερα, απαιτείται
διαφορετικό availability contract.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd


SUPPORTED_DIRECTIONAL_CONTEXT_KINDS: tuple[str, ...] = (
    "rolling_return",
    "candle_body_fraction",
    "close_location_value",
    "prior_range_position",
)


@dataclass(frozen=True)
class DirectionalContextCalculator:
    """
    Υπολογίζει ιστορικά price-action features κατεύθυνσης.

    Η κλάση είναι stateless. Τα columns και οι μαθηματικές παράμετροι
    δίνονται σε κάθε κλήση, ώστε το ίδιο component να χρησιμοποιείται από
    διαφορετικά datasets και feature-timeframe branches.
    """

    def add_directional_context(
        self,
        df: pd.DataFrame,
        *,
        return_column: str,
        open_column: str,
        high_column: str,
        low_column: str,
        close_column: str,
        outputs: Sequence[dict[str, object]],
    ) -> pd.DataFrame:
        """
        Προσθέτει τα ζητούμενα directional-context outputs.

        Παράμετροι
        ----------
        df : pandas.DataFrame
            Prepared market frame. Δεν μεταβάλλεται in-place.

        return_column : str
            Στήλη fixed-frequency log returns.

        open_column, high_column, low_column, close_column : str
            Οι OHLC στήλες του effective feature timeframe.

        outputs : Sequence[dict[str, object]]
            Διαδοχή output specifications. Κάθε specification απαιτεί
            ``kind`` και ``col``. Τα ``rolling_return`` και
            ``prior_range_position`` απαιτούν επίσης θετικό ``period``.

        Επιστρέφει
        ----------
        pandas.DataFrame
            Νέο DataFrame με τα requested feature columns.

        Εξαιρέσεις
        ----------
        TypeError
            Αν οι containers, οι στήλες ή οι αριθμητικές τιμές έχουν
            λανθασμένο τύπο.

        ValueError
            Αν το frame/configuration είναι κενό, υπάρχουν μη πεπερασμένες
            OHLC τιμές, μη θετικές τιμές open ή μη έγκυρα periods.

        KeyError
            Αν λείπει required input column.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος container και configuration
        # -------------------------------------------------------------
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Το df πρέπει να είναι pandas DataFrame.")

        if df.empty:
            raise ValueError("Το df δεν μπορεί να είναι κενό.")

        if isinstance(outputs, (str, bytes)) or not isinstance(
            outputs,
            Sequence,
        ):
            raise TypeError("Το outputs πρέπει να είναι ακολουθία dictionaries.")

        normalized_outputs = tuple(outputs)

        if not normalized_outputs:
            raise ValueError("Απαιτείται τουλάχιστον ένα directional output.")

        column_parameters = {
            "return_column": return_column,
            "open_column": open_column,
            "high_column": high_column,
            "low_column": low_column,
            "close_column": close_column,
        }

        for parameter_name, column_name in column_parameters.items():
            self._validate_column_name(
                column_name,
                parameter_name=parameter_name,
            )

        missing_columns = set(column_parameters.values()) - set(df.columns)

        if missing_columns:
            raise KeyError(
                "Λείπουν directional-context input columns: "
                f"{sorted(missing_columns)}."
            )

        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Αριθμητική ακεραιότητα inputs
        # -------------------------------------------------------------
        for column_name in column_parameters.values():
            if not pd.api.types.is_numeric_dtype(result[column_name]):
                raise TypeError(
                    f"Η στήλη {column_name!r} πρέπει να είναι αριθμητική."
                )

        ohlc_columns = [
            open_column,
            high_column,
            low_column,
            close_column,
        ]
        ohlc_values = result[ohlc_columns].to_numpy(dtype=float)

        if not np.isfinite(ohlc_values).all():
            raise ValueError(
                "Οι OHLC στήλες πρέπει να περιέχουν μόνο πεπερασμένες τιμές."
            )

        if (result[open_column].to_numpy(dtype=float) <= 0.0).any():
            raise ValueError("Η open column πρέπει να είναι αυστηρά θετική.")

        valid_return_values = (
            result[return_column]
            .dropna()
            .to_numpy(dtype=float, copy=False)
        )

        if not np.isfinite(valid_return_values).all():
            raise ValueError(
                "Η return column περιέχει μη πεπερασμένες non-missing τιμές."
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Υπολογισμός κάθε requested output
        # -------------------------------------------------------------
        output_columns: set[str] = set()

        for output_index, output in enumerate(normalized_outputs, start=1):
            if not isinstance(output, dict):
                raise TypeError(
                    f"Το directional output {output_index} πρέπει να είναι dictionary."
                )

            kind = output.get("kind")
            output_column = output.get("col")

            if not isinstance(kind, str):
                raise TypeError(
                    f"Το directional output {output_index} απαιτεί string 'kind'."
                )

            if kind not in SUPPORTED_DIRECTIONAL_CONTEXT_KINDS:
                raise ValueError(
                    f"Μη υποστηριζόμενο directional kind {kind!r}. "
                    "Διαθέσιμα kinds: "
                    f"{SUPPORTED_DIRECTIONAL_CONTEXT_KINDS}."
                )

            self._validate_column_name(
                output_column,
                parameter_name=f"outputs[{output_index}]['col']",
            )

            if output_column in output_columns:
                raise ValueError(
                    f"Η output column {output_column!r} δηλώνεται περισσότερες "
                    "από μία φορές στο ίδιο directional instance."
                )

            output_columns.add(output_column)

            if kind == "rolling_return":
                period = self._validate_period(
                    output.get("period"),
                    output_index=output_index,
                )
                valid_returns = result[return_column].dropna()
                rolling_return = (
                    valid_returns
                    .rolling(window=period, min_periods=period)
                    .sum()
                )
                result[output_column] = rolling_return.reindex(result.index)

            elif kind == "candle_body_fraction":
                result[output_column] = (
                    result[close_column] - result[open_column]
                ) / result[open_column]

            elif kind == "close_location_value":
                candle_range = result[high_column] - result[low_column]
                numerator = (
                    2.0 * result[close_column]
                    - result[high_column]
                    - result[low_column]
                )
                result[output_column] = (
                    numerator
                    .div(candle_range.where(candle_range != 0.0))
                    .fillna(0.0)
                )

            elif kind == "prior_range_position":
                period = self._validate_period(
                    output.get("period"),
                    output_index=output_index,
                )
                prior_high = (
                    result[high_column]
                    .shift(1)
                    .rolling(window=period, min_periods=period)
                    .max()
                )
                prior_low = (
                    result[low_column]
                    .shift(1)
                    .rolling(window=period, min_periods=period)
                    .min()
                )
                prior_range = prior_high - prior_low
                centered_position = (
                    2.0
                    * (result[close_column] - prior_low)
                    / prior_range.where(prior_range != 0.0)
                    - 1.0
                )
                result[output_column] = centered_position.where(
                    prior_range.notna()
                )
                result.loc[
                    prior_range.eq(0.0),
                    output_column,
                ] = 0.0

        return result

    @staticmethod
    def _validate_column_name(
        value: object,
        *,
        parameter_name: str,
    ) -> None:
        """Ελέγχει ένα column identifier χωρίς silent normalization."""

        if not isinstance(value, str):
            raise TypeError(f"Το {parameter_name} πρέπει να είναι string.")

        if not value.strip():
            raise ValueError(f"Το {parameter_name} δεν μπορεί να είναι κενό.")

    @staticmethod
    def _validate_period(
        value: object,
        *,
        output_index: int,
    ) -> int:
        """Ελέγχει ότι ένα rolling period είναι θετικός ακέραιος."""

        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"Το directional output {output_index} απαιτεί integer 'period'."
            )

        if value <= 0:
            raise ValueError(
                f"Το period του directional output {output_index} πρέπει να είναι θετικό."
            )

        return value


__all__ = [
    "SUPPORTED_DIRECTIONAL_CONTEXT_KINDS",
    "DirectionalContextCalculator",
]
