"""
Leakage-safe signed efficiency ratio από ιστορικές αποδόσεις.

Το signed efficiency ratio μετρά ταυτόχρονα:

- την κατεύθυνση της πρόσφατης κίνησης,
- και το πόσο συνεπής ήταν η διαδρομή προς αυτή την κατεύθυνση.

Για rolling period ``N`` ορίζεται ως:

    άθροισμα signed returns των τελευταίων N παρατηρήσεων
    ----------------------------------------------------
    άθροισμα absolute returns των τελευταίων N παρατηρήσεων

Το αποτέλεσμα βρίσκεται θεωρητικά στο διάστημα ``[-1, 1]``:

- τιμή κοντά στο ``+1`` σημαίνει συνεπή ανοδική κίνηση,
- τιμή κοντά στο ``-1`` σημαίνει συνεπή καθοδική κίνηση,
- τιμή κοντά στο ``0`` σημαίνει θορυβώδη ή κατευθυντικά ουδέτερη κίνηση.

Χρονικό συμβόλαιο
-----------------
Κάθε output στη γραμμή ``t`` χρησιμοποιεί μόνο returns μέχρι και τη
γραμμή ``t``. Δεν χρησιμοποιούνται centered windows και δεν γίνεται
συμπίεση των missing observations.

Αν ένα rolling window περιέχει ``NaN`` από temporal gap, το output
παραμένει ``NaN`` μέχρι να συγκεντρωθεί ξανά πλήρες συνεχόμενο
ιστορικό. Έτσι δεν ενώνονται τεχνητά returns πριν και μετά από gap.

Το module δεν αποφασίζει:

- ποιο period πρέπει να χρησιμοποιηθεί,
- σε ποιο timeframe θα υπολογιστεί το feature,
- πώς θα χρησιμοποιηθεί σε μοντέλο,
- ή αν πρέπει να παραχθεί BUY, SELL ή HOLD.

Αυτές οι επιλογές ανήκουν στο runtime configuration και στο
ερευνητικό πείραμα.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.features.returns import (
    ReturnType,
    get_canonical_return_column,
)


@dataclass(frozen=True)
class SignedEfficiencyRatioCalculator:
    """
    Υπολογίζει παραμετρικά signed-efficiency-ratio outputs.

    Η κλάση είναι stateless. Το input column, τα periods και τα
    output column names δίνονται σε κάθε κλήση, ώστε το ίδιο
    component να μπορεί να χρησιμοποιηθεί από διαφορετικά datasets,
    timeframes και feature-pipeline instances.
    """

    def add_signed_efficiency_ratio(
        self,
        df: pd.DataFrame,
        *,
        return_type: ReturnType,
        outputs: Sequence[dict[str, object]],
    ) -> pd.DataFrame:
        """
        Προσθέτει ένα ή περισσότερα signed-efficiency-ratio outputs.

        Παράμετροι
        ----------
        df : pandas.DataFrame
            Prepared feature frame. Δεν μεταβάλλεται in-place.

        return_type : {"simple", "log"}
            Logical επιλογή του return input.

            Η επιλογή αντιστοιχίζεται αποκλειστικά στις canonical
            στήλες:

            - ``"simple"`` -> ``"simple_return"``
            - ``"log"`` -> ``"log_return"``

            Το calculator δεν δέχεται arbitrary column name.

        outputs : Sequence[dict[str, object]]
            Διαδοχή output specifications.

            Κάθε specification απαιτεί:

            - ``period``: θετικό ακέραιο rolling period,
            - ``col``: μη κενό output column name.

            Παράδειγμα:

                [
                    {
                        "period": 12,
                        "col": "signed_efficiency_ratio_12",
                    },
                    {
                        "period": 48,
                        "col": "signed_efficiency_ratio_48",
                    },
                ]

        Επιστρέφει
        ----------
        pandas.DataFrame
            Νέο DataFrame με όλα τα requested output columns.

        Εξαιρέσεις
        ----------
        TypeError
            Αν το ``df``, το ``outputs``, το input column ή κάποιο
            output parameter έχει λανθασμένο τύπο.

        ValueError
            Αν το frame/configuration είναι κενό, το input περιέχει
            μη πεπερασμένες non-missing τιμές, κάποιο period δεν είναι
            θετικό ή υπάρχουν διπλότυπα output column names.

        KeyError
            Αν λείπει η canonical return column που αντιστοιχεί
            στο επιλεγμένο ``return_type``.

        Σημειώσεις
        ----------
        Πλήρες rolling window με μηδενικές αποδόσεις παίρνει ουδέτερη
        τιμή ``0.0``.

        Ελλιπές window ή window που περιέχει temporal-gap ``NaN``
        παραμένει ``NaN``.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος container και βασικού configuration
        # -------------------------------------------------------------
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Το df πρέπει να είναι pandas DataFrame.")

        if df.empty:
            raise ValueError("Το df δεν μπορεί να είναι κενό.")

        return_column = get_canonical_return_column(return_type)

        if return_column not in df.columns:
            raise KeyError(
                f"Λείπει η canonical return column {return_column!r} "
                f"για return_type={return_type!r}. Το "
                "FeaturePipeline την υπολογίζει αυτόματα όταν "
                "υπάρχει η price column 'close'."
            )

        if isinstance(outputs, (str, bytes)) or not isinstance(
            outputs,
            Sequence,
        ):
            raise TypeError(
                "Το outputs πρέπει να είναι ακολουθία dictionaries."
            )

        normalized_outputs = tuple(outputs)

        if not normalized_outputs:
            raise ValueError(
                "Απαιτείται τουλάχιστον ένα "
                "signed-efficiency-ratio output."
            )

        result = df.copy()

        # -------------------------------------------------------------
        # Στάδιο 2: Αριθμητική ακεραιότητα του return input
        # -------------------------------------------------------------
        if not pd.api.types.is_numeric_dtype(result[return_column]):
            raise TypeError(
                f"Η στήλη {return_column!r} πρέπει να είναι αριθμητική."
            )

        valid_return_values = (
            result[return_column]
            .dropna()
            .to_numpy(dtype=float, copy=False)
        )

        if not np.isfinite(valid_return_values).all():
            raise ValueError(
                "Η return column περιέχει μη πεπερασμένες "
                "non-missing τιμές."
            )

        input_returns = result[return_column].astype(float)
        output_columns: set[str] = set()

        # -------------------------------------------------------------
        # Στάδιο 3: Υπολογισμός κάθε παραμετρικού output
        # -------------------------------------------------------------
        for output_index, output in enumerate(
            normalized_outputs,
            start=1,
        ):
            if not isinstance(output, dict):
                raise TypeError(
                    f"Το output {output_index} πρέπει να είναι dictionary."
                )

            period = self._validate_period(
                output.get("period"),
                output_index=output_index,
            )
            output_column = output.get("col")

            self._validate_column_name(
                output_column,
                parameter_name=f"outputs[{output_index}]['col']",
            )

            if output_column in output_columns:
                raise ValueError(
                    f"Η output column {output_column!r} δηλώνεται "
                    "περισσότερες από μία φορές στο ίδιο instance."
                )

            output_columns.add(output_column)

            # ---------------------------------------------------------
            # Αριθμητής:
            # καθαρή signed κίνηση μέσα στο rolling window.
            # ---------------------------------------------------------
            rolling_signed_move = input_returns.rolling(
                window=period,
                min_periods=period,
            ).sum()

            # ---------------------------------------------------------
            # Παρονομαστής:
            # συνολικό path length ανεξάρτητα από κατεύθυνση.
            #
            # Επειδή δεν προηγείται dropna(), ένα temporal-gap NaN
            # ακυρώνει το window μέχρι να υπάρξουν ξανά period
            # συνεχόμενες έγκυρες παρατηρήσεις.
            # ---------------------------------------------------------
            rolling_absolute_path = input_returns.abs().rolling(
                window=period,
                min_periods=period,
            ).sum()

            efficiency_ratio = rolling_signed_move.div(
                rolling_absolute_path.where(
                    rolling_absolute_path.ne(0.0)
                )
            )

            # ---------------------------------------------------------
            # Πλήρες zero-movement window:
            #
            #     signed move = 0
            #     absolute path = 0
            #
            # Δεν υπάρχει κατεύθυνση, άρα η ουδέτερη τιμή είναι 0.
            # Τα incomplete windows παραμένουν NaN.
            # ---------------------------------------------------------
            complete_zero_window = (
                rolling_absolute_path.eq(0.0)
                & rolling_signed_move.notna()
            )
            efficiency_ratio = efficiency_ratio.mask(
                complete_zero_window,
                0.0,
            )

            # Θεωρητικά ο λόγος είναι ήδη μέσα στο [-1, 1].
            # Το clip προστατεύει μόνο από ελάχιστο floating-point drift.
            result[output_column] = efficiency_ratio.clip(
                lower=-1.0,
                upper=1.0,
            )

        return result

    @staticmethod
    def _validate_column_name(
        value: object,
        *,
        parameter_name: str,
    ) -> None:
        """Ελέγχει ένα column identifier χωρίς silent normalization."""

        if not isinstance(value, str):
            raise TypeError(
                f"Το {parameter_name} πρέπει να είναι string."
            )

        if not value.strip():
            raise ValueError(
                f"Το {parameter_name} δεν μπορεί να είναι κενό."
            )

    @staticmethod
    def _validate_period(
        value: object,
        *,
        output_index: int,
    ) -> int:
        """Ελέγχει ότι το configured period είναι θετικός ακέραιος."""

        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"Το output {output_index} απαιτεί integer 'period'."
            )

        if value <= 0:
            raise ValueError(
                f"Το period του output {output_index} "
                "πρέπει να είναι θετικό."
            )

        return value


__all__ = [
    "SignedEfficiencyRatioCalculator",
]
