"""
Χαρακτηριστικά δομής τιμής σε δύο συνεχόμενα, μη επικαλυπτόμενα παράθυρα.

Στη γραμμή t, οι τελευταίες m παρατηρήσεις είναι το πρόσφατο παράθυρο.
Οι αμέσως προηγούμενες n παρατηρήσεις περιγράφουν την παλιότερη κίνηση:

    παλιότερο παράθυρο n -> πρόσφατο παράθυρο m -> κλείσιμο t

Τα n/m ορίζονται ανά output. Δεν εκτιμώνται εδώ όρια από δεδομένα και
δεν παράγονται σήματα ή μελλοντικοί στόχοι.

Το trend_return είναι η σύνθετη απόδοση του παλιότερου παραθύρου:
άθροισμα για log returns, γινόμενο των 1+r μείον 1 για simple returns.
Το trend_efficiency είναι το απόλυτο SER του ίδιου παραθύρου.

Το pullback_depth μετρά την αντίθετη μεταβολή σε μονάδες τιμής ως
ποσοστό της παλιότερης μεταβολής. Θετική τιμή σημαίνει υποχώρηση,
αρνητική συνέχεια και τιμή πάνω από 1 πλήρη αναίρεση της κίνησης.
Χωρίς μη μηδενική, επαρκώς συνεπή προηγούμενη κίνηση επιστρέφει NaN.

Το range_compression συγκρίνει τους μέσους σχετικούς όρους
(high-low)/close των δύο παραθύρων. Άγνωστος ή μηδενικός παλιότερος
παρονομαστής δίνει NaN, όχι αυθαίρετη ουδέτερη τιμή.

Κάθε output απαιτεί n+m συνεχόμενες έγκυρες αποδόσεις. Δεν αφαιρούνται
γραμμές με NaN. Η πολιτική χρονικών κενών παρέχεται από το data layer,
μέσω του valid_transition_mask ή ήδη ελεγμένων canonical returns.
Όλα τα outputs γίνονται γνωστά μετά το κλείσιμο του candle t.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np
import pandas as pd

from src.features.returns import ReturnType, get_canonical_return_column
from src.features.signed_efficiency_ratio import SignedEfficiencyRatioCalculator


SUPPORTED_PRICE_STRUCTURE_KINDS = (
    "trend_return",
    "trend_efficiency",
    "pullback_depth",
    "range_compression",
)


@dataclass(frozen=True)
class PriceStructureCalculator:
    """Υπολογίζει δομή τιμής χωρίς φόρτωση, resampling ή επιλογή στρατηγικής."""

    def add_price_structure(
        self,
        df: pd.DataFrame,
        *,
        return_type: ReturnType,
        outputs: Sequence[dict[str, object]],
        valid_transition_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """
        Επιστρέφει νέο frame με τα παραμετρικά χαρακτηριστικά δομής.

        Παράμετροι
        ----------
        df : pandas.DataFrame
            Προετοιμασμένα high/low/close και canonical return column.
        return_type : {"log", "simple"}
            Επιλέγει log_return ή simple_return. Το pipeline δημιουργεί
            τη dependency από το close μόνο όταν η στήλη απουσιάζει.
        outputs : Sequence[dict[str, object]]
            Κάθε output απαιτεί kind, trend_period, recent_period και col.
            Μόνο το pullback_depth απαιτεί επιπλέον min_efficiency στο (0, 1].
        valid_transition_mask : pandas.Series | None
            Προαιρετική boolean μάσκα με ακριβώς ίδιο index, χωρίς NaN.
            Εφαρμόζεται τοπικά χωρίς να αλλάζει η αρχική return column.

        Επιστρέφει
        ----------
        pandas.DataFrame
            Αντίγραφο του input. Ελλιπή παράθυρα παραμένουν NaN.

        Εξαιρέσεις
        ----------
        TypeError, ValueError
            Για μη έγκυρα δεδομένα, outputs, periods ή μάσκα.
        KeyError
            Αν λείπουν απαιτούμενες στήλες.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Το df πρέπει να είναι pandas DataFrame.")
        if df.empty:
            raise ValueError("Το df δεν μπορεί να είναι κενό.")

        return_column = get_canonical_return_column(return_type)
        required = ("high", "low", "close", return_column)
        missing = set(required) - set(df.columns)
        if missing:
            raise KeyError(f"Λείπουν απαιτούμενες στήλες: {sorted(missing)}.")

        for column in required:
            if not pd.api.types.is_numeric_dtype(df[column]):
                raise TypeError(f"Η στήλη {column!r} πρέπει να είναι αριθμητική.")

        prices = df[["high", "low", "close"]].to_numpy(dtype=float)
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Οι τιμές high/low/close πρέπει να είναι θετικές και πεπερασμένες.")
        if ((df["low"] > df["close"]) | (df["close"] > df["high"])).any():
            raise ValueError("Απαιτείται low <= close <= high.")

        returns = df[return_column].astype(float)
        if not np.isfinite(returns.dropna().to_numpy()).all():
            raise ValueError("Οι μη κενές αποδόσεις πρέπει να είναι πεπερασμένες.")
        if return_type == "simple" and returns.le(-1.0).any():
            raise ValueError("Οι simple returns πρέπει να είναι μεγαλύτερες από -1.")

        if valid_transition_mask is not None:
            if not isinstance(valid_transition_mask, pd.Series):
                raise TypeError("Η μάσκα μεταβάσεων πρέπει να είναι pandas Series.")
            if not valid_transition_mask.index.equals(df.index):
                raise ValueError("Ο index της μάσκας δεν ευθυγραμμίζεται με το df.")
            if (
                not pd.api.types.is_bool_dtype(valid_transition_mask)
                or valid_transition_mask.isna().any()
            ):
                raise ValueError("Η μάσκα πρέπει να είναι boolean χωρίς NaN.")
            returns = returns.where(valid_transition_mask)

        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("Το outputs πρέπει να είναι ακολουθία dictionaries.")
        if not outputs:
            raise ValueError("Απαιτείται τουλάχιστον ένα output.")

        result = df.copy()
        seen_columns: set[str] = set()
        relative_range = (df["high"] - df["low"]) / df["close"]
        ser_calculator = SignedEfficiencyRatioCalculator()

        for output in outputs:
            kind, column, n, m, minimum_efficiency = self._validate_output(output)
            if column in seen_columns or column in {*required, "timestamp", "open"}:
                raise ValueError(f"Μη επιτρεπτή ή διπλή output column {column!r}.")
            seen_columns.add(column)

            # Η μετατόπιση m κρατά τα παράθυρα ξένα μεταξύ τους.
            # Απαιτείται έγκυρο ολόκληρο το ιστορικό, μαζί με τη
            # μετάβαση στο πρώτο candle του παλιότερου παραθύρου.
            complete = returns.notna().rolling(n + m, min_periods=n + m).sum().eq(n + m)

            if kind == "trend_return":
                if return_type == "log":
                    value = returns.rolling(n, min_periods=n).sum().shift(m)
                else:
                    value = (
                        (1.0 + returns)
                        .rolling(n, min_periods=n)
                        .apply(np.prod, raw=True)
                        .shift(m)
                        - 1.0
                    )

            elif kind == "range_compression":
                recent_range = relative_range.rolling(m, min_periods=m).mean()
                older_range = relative_range.shift(m).rolling(n, min_periods=n).mean()
                value = recent_range.div(older_range.where(older_range.gt(0.0)))

            else:
                # Επαναχρησιμοποιείται ο υπάρχων SER calculator σε
                # μικρό βοηθητικό frame, όχι σε μεταλλαγμένο caller input.
                strength_frame = ser_calculator.add_signed_efficiency_ratio(
                    pd.DataFrame({return_column: returns}),
                    return_type=return_type,
                    outputs=[{"period": n, "col": "_structure_ser"}],
                )
                strength = strength_frame["_structure_ser"].abs().shift(m)

                if kind == "trend_efficiency":
                    value = strength
                else:
                    older_move = df["close"].shift(m) - df["close"].shift(n + m)
                    recent_move = df["close"] - df["close"].shift(m)
                    value = -recent_move.div(older_move.where(older_move.ne(0.0)))
                    value = value.where(strength.ge(minimum_efficiency))

            value = value.where(complete)
            if not np.isfinite(value.dropna().to_numpy(dtype=float)).all():
                raise ValueError(f"Ο υπολογισμός του {column!r} παρήγαγε μη πεπερασμένη τιμή.")
            result[column] = value

        return result

    @staticmethod
    def _validate_output(
        output: object,
    ) -> tuple[str, str, int, int, float]:
        """Απορρίπτει ασαφείς ρυθμίσεις αντί να αγνοεί λανθασμένα keys."""
        if not isinstance(output, dict):
            raise TypeError("Κάθε output πρέπει να είναι dictionary.")

        kind = output.get("kind")
        if not isinstance(kind, str) or kind not in SUPPORTED_PRICE_STRUCTURE_KINDS:
            raise ValueError(f"Μη υποστηριζόμενο price-structure kind {kind!r}.")

        required = {"kind", "col", "trend_period", "recent_period"}
        if kind == "pullback_depth":
            required.add("min_efficiency")
        if set(output) != required:
            raise ValueError(f"Το {kind!r} απαιτεί ακριβώς τα keys {sorted(required)}.")

        column = output["col"]
        if not isinstance(column, str) or not column.strip():
            raise ValueError("Το col πρέπει να είναι μη κενό string.")

        periods = []
        for name in ("trend_period", "recent_period"):
            period = output[name]
            if isinstance(period, bool) or not isinstance(period, int):
                raise TypeError(f"Το {name} πρέπει να είναι ακέραιος.")
            if period <= 0:
                raise ValueError(f"Το {name} πρέπει να είναι θετικό.")
            periods.append(period)

        minimum_efficiency = output.get("min_efficiency", 0.0)
        if kind == "pullback_depth":
            if isinstance(minimum_efficiency, bool) or not isinstance(minimum_efficiency, Real):
                raise TypeError("Το min_efficiency πρέπει να είναι πραγματικός αριθμός.")
            if not np.isfinite(minimum_efficiency) or not 0.0 < minimum_efficiency <= 1.0:
                raise ValueError("Το min_efficiency πρέπει να ανήκει στο (0, 1].")

        return kind, column, periods[0], periods[1], float(minimum_efficiency)


__all__ = ["PriceStructureCalculator", "SUPPORTED_PRICE_STRUCTURE_KINDS"]
