"""
Εργαλεία validation datasets.

Το module αυτό περιέχει τον DatasetValidator για τη βασική δομή και
ακεραιότητα market time-series datasets, καθώς και έναν ειδικό validator
για τα bid/ask/mid quotes των H1 datasets.

Βασική αρχή
-----------
Το validation ΔΕΝ διορθώνει και ΔΕΝ μεταβάλλει τα δεδομένα.

Το validation απαντά:

    "Υπάρχει κάποιο πρόβλημα στο dataset;"

Το cleaning θα είναι ξεχωριστό layer και θα απαντά:

    "Πώς διορθώνουμε το πρόβλημα που εντοπίστηκε;"


Validation policy
-----------------
ERROR:
    Σταματάει τη ροή με exception.

WARNING:
    Εμφανίζει μήνυμα και το validation συνεχίζει.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetValidator:
    """
    Validator για market time-series datasets.

    Η class κρατά το configuration του validation και παρέχει
    ένα ενιαίο public entry point:

        validator.validate(df)

    Παράμετροι
    ----------
    required_columns : tuple[str, ...]
        Οι στήλες που πρέπει να υπάρχουν υποχρεωτικά.

        Default:
        (
            "timestamp",
            "open",
            "high",
            "low",
            "close",
        )

    timestamp_column : str
        Το όνομα της timestamp στήλης.

        Default:
        "timestamp"

    Σημειώσεις
    -----
    Το @dataclass δημιουργεί αυτόματα το __init__().

    Το frozen=True σημαίνει ότι το configuration του object
    δεν μπορεί να αλλάξει κανονικά μετά τη δημιουργία του.

    Για παράδειγμα, δεν επιτρέπεται:

        validator.timestamp_column = "datetime"
    """

    # -----------------------------------------------------------------
    # Προεπιλεγμένη ρύθμιση
    # -----------------------------------------------------------------

    required_columns: tuple[str, ...] = (
        "timestamp",
        "open",
        "high",
        "low",
        "close",
    )

    timestamp_column: str = "timestamp"

    def validate(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Εκτελεί ολόκληρο το validation pipeline.

        Αυτή είναι η public method της class.

        Ο υπόλοιπος κώδικας χρειάζεται να καλεί μόνο:

            validator.validate(df)

        Παράμετροι
        ----------
        df : pd.DataFrame
            Το dataset που θέλουμε να ελέγξουμε.

        Επιστρέφει
        -------
        None
            Η method δεν επιστρέφει νέο DataFrame.

            Αν όλα είναι αποδεκτά, απλώς ολοκληρώνεται.

        Εξαιρέσεις
        ------
        TypeError
            Αν το input δεν είναι pandas DataFrame.

        ValueError
            Αν βρεθεί structural ή σοβαρό data-integrity error.
        """

        # Η σειρά έχει σημασία.
        #
        # Πρώτα ελέγχουμε ότι το object είναι DataFrame.
        # Μετά ότι έχει rows.
        # Μετά ότι υπάρχουν τα required columns.
        #
        # Από τη στιγμή που περάσει το _validate_required_columns(),
        # οι επόμενες private methods μπορούν να υποθέσουν ότι
        # timestamp/open/high/low/close υπάρχουν.
        self._validate_dataframe_type(df)
        self._validate_not_empty(df)
        self._validate_required_columns(df)

        # Οι παρακάτω έλεγχοι εξετάζουν το περιεχόμενο.
        self._validate_no_missing_values(df)
        self._validate_ohlc_consistency(df)
        self._validate_positive_prices(df)

    def _validate_dataframe_type(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι το input είναι pandas DataFrame.
        """

        # isinstance(object, class)
        # -------------------------
        # Ελέγχει αν ένα object είναι instance μιας συγκεκριμένης class.
        #
        # Εδώ:
        #
        # isinstance(df, pd.DataFrame)
        #
        # επιστρέφει:
        #
        # True  -> αν το df είναι DataFrame
        # False -> αν δεν είναι
        if not isinstance(df, pd.DataFrame):

            # type(df)
            # --------
            # Επιστρέφει τον πραγματικό τύπο του object.
            #
            # .__name__
            # ---------
            # Παίρνει το όνομα αυτού του type ως string.
            #
            # Για παράδειγμα:
            #
            # type([1, 2, 3]).__name__
            #
            # -> "list"
            raise TypeError(
                "Expected a pandas DataFrame, "
                f"got {type(df).__name__!r}."
            )

    def _validate_not_empty(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι το DataFrame περιέχει δεδομένα.
        """

        # df.empty
        # --------
        # Είναι boolean property του DataFrame.
        #
        # True:
        #     το DataFrame είναι άδειο
        #
        # False:
        #     περιέχει δεδομένα
        if df.empty:
            raise ValueError("Dataset is empty.")

    def _validate_required_columns(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι υπάρχουν όλα τα required columns.
        """

        # df.columns
        # ----------
        # Περιέχει τα ονόματα των columns.
        #
        # set(...)
        # --------
        # Μετατρέπει τα column names σε Python set.
        #
        # Τα sets είναι κατάλληλα εδώ επειδή μπορούμε να κάνουμε
        # εύκολα set difference.
        available_columns = set(df.columns)

        # Μετατρέπουμε και το tuple των required columns σε set.
        required_columns = set(self.required_columns)

        # Set difference:
        #
        # required - available
        #
        # σημαίνει:
        #
        # "ποια columns απαιτούμε αλλά δεν υπάρχουν;"
        #
        # Παράδειγμα:
        #
        # required:
        # {"timestamp", "open", "high", "low", "close"}
        #
        # available:
        # {"timestamp", "open", "high", "close"}
        #
        # αποτέλεσμα:
        # {"low"}
        missing_columns = required_columns - available_columns

        # Ένα μη κενό set αξιολογείται ως True.
        if missing_columns:

            # sorted(...)
            # -----------
            # Ταξινομεί τα column names για πιο σταθερό
            # και ευανάγνωστο error message.
            missing_columns_sorted = sorted(missing_columns)

            raise ValueError(
                f"Missing required columns: {missing_columns_sorted}"
            )

    def _validate_no_missing_values(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει για missing values στα required columns.

        Τα missing values θεωρούνται WARNING.

        Δηλαδή:
        - εμφανίζουμε πληροφορία
        - ΔΕΝ σταματάμε τη ροή

        Αυτό μας επιτρέπει να αποφασίσουμε αργότερα στο cleaning
        αν θα κάνουμε drop, fill, interpolation ή άλλη ενέργεια.
        """

        # Εδώ επιλέγουμε περισσότερες από μία στήλες,
        # άρα το αποτέλεσμα είναι DataFrame.
        required_df = df[list(self.required_columns)]

        # isna()
        # ------
        # Κάνει element-wise έλεγχο για missing values.
        #
        # Επιστρέφει DataFrame ίδιου shape με boolean τιμές:
        #
        # True  -> missing
        # False -> υπάρχει τιμή
        missing_mask = required_df.isna()

        # sum()
        # -----
        # Επειδή έχουμε DataFrame, η sum() γίνεται ανά column
        # από default.
        #
        # Τα booleans συμπεριφέρονται αριθμητικά ως:
        #
        # True  = 1
        # False = 0
        #
        # Άρα παίρνουμε μία Series με αριθμό NaN ανά column.
        missing_counts = missing_mask.sum()

        # Το:
        #
        # missing_counts > 0
        #
        # επιστρέφει boolean Series.
        #
        # Τη χρησιμοποιούμε ως mask ώστε να κρατήσουμε μόνο
        # τα columns που έχουν τουλάχιστον ένα missing value.
        missing_counts = missing_counts[
            missing_counts > 0
        ]

        # Series.empty
        # ------------
        # True αν η Series δεν έχει στοιχεία.
        #
        # Άρα αν ΔΕΝ είναι empty, υπάρχουν missing values.
        if not missing_counts.empty:

            # to_dict()
            # ---------
            # Μετατρέπει τη Series σε dictionary.
            #
            # Παράδειγμα:
            #
            # {
            #     "open": 2,
            #     "close": 5,
            # }
            missing_summary = missing_counts.to_dict()

            # WARNING:
            # Δεν χρησιμοποιούμε raise εδώ.
            # Το print() εμφανίζει το πρόβλημα αλλά η ροή συνεχίζει.
            print(
                "[WARNING] "
                f"Missing values found: {missing_summary}"
            )

    def _validate_ohlc_consistency(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει τη λογική συνέπεια των OHLC candles.

        Για κάθε candle πρέπει να ισχύει:

            high >= open
            high >= close

            low <= open
            low <= close

            high >= low

        Αν παραβιάζεται έστω ένας κανόνας,
        το candle θεωρείται invalid.
        """

        # Ακολουθούμε το convention:
        #
        # μία στήλη -> μία pd.Series
        open_series = df["open"]
        high_series = df["high"]
        low_series = df["low"]
        close_series = df["close"]

        # Κάθε comparison γίνεται element-wise και επιστρέφει
        # μία boolean Series.
        #
        # Παράδειγμα:
        #
        # high_series < open_series
        #
        # δίνει True στα rows όπου:
        #
        # high < open
        #
        # κάτι που δεν είναι λογικά έγκυρο OHLC candle.
        #
        # Το "|" σημαίνει element-wise OR.
        #
        # Άρα το row χαρακτηρίζεται invalid αν ισχύει
        # ΕΣΤΩ ΜΙΑ από τις παρακάτω συνθήκες.
        invalid_mask = (
            (high_series < open_series)
            | (high_series < close_series)
            | (low_series > open_series)
            | (low_series > close_series)
            | (high_series < low_series)
        )

        # Η invalid_mask είναι boolean Series.
        #
        # Η sum() μετρά πόσα True περιέχει.
        invalid_count = invalid_mask.sum()

        # Εδώ το θεωρούμε σοβαρό data-integrity problem.
        #
        # Άρα χρησιμοποιούμε raise και σταματάμε τη ροή.
        if invalid_count > 0:
            raise ValueError(
                f"Found {invalid_count} rows "
                "with invalid OHLC relationships."
            )

    def _validate_positive_prices(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι όλες οι OHLC τιμές είναι αυστηρά θετικές.

        Για τα market datasets μας δεν περιμένουμε:

            open <= 0
            high <= 0
            low <= 0
            close <= 0

        Non-positive prices θεωρούνται σοβαρό data-integrity error.
        """

        # Εδώ θέλουμε να εξετάσουμε κάθε price column ξεχωριστά
        # ως pd.Series.
        open_series = df["open"]
        high_series = df["high"]
        low_series = df["low"]
        close_series = df["close"]

        # Για κάθε Series δημιουργούμε ξεχωριστό boolean mask.
        #
        # True:
        #     η τιμή είναι <= 0
        #
        # False:
        #     η τιμή είναι > 0
        open_invalid_mask = open_series <= 0
        high_invalid_mask = high_series <= 0
        low_invalid_mask = low_series <= 0
        close_invalid_mask = close_series <= 0

        # Μετράμε πόσα invalid values υπάρχουν σε κάθε Series.
        open_invalid_count = open_invalid_mask.sum()
        high_invalid_count = high_invalid_mask.sum()
        low_invalid_count = low_invalid_mask.sum()
        close_invalid_count = close_invalid_mask.sum()

        # Δημιουργούμε dictionary μόνο με τις στήλες
        # που έχουν πραγματικά πρόβλημα.
        invalid_summary: dict[str, int] = {}

        if open_invalid_count > 0:
            invalid_summary["open"] = open_invalid_count

        if high_invalid_count > 0:
            invalid_summary["high"] = high_invalid_count

        if low_invalid_count > 0:
            invalid_summary["low"] = low_invalid_count

        if close_invalid_count > 0:
            invalid_summary["close"] = close_invalid_count

        # Αν το dictionary δεν είναι άδειο, τότε υπάρχει
        # τουλάχιστον μία non-positive price value.
        if invalid_summary:
            raise ValueError(
                "Non-positive OHLC prices found: "
                f"{invalid_summary}"
            )


@dataclass(frozen=True)
class QuoteQualityReport:
    """Μη παρεμβατική σύνοψη ελέγχου των close quotes.

    Τα πλήθη αναφέρονται σε raw rows. Μία row μπορεί να εμφανίζεται
    σε περισσότερες από μία κατηγορίες και δεν αφαιρείται αυτόματα.
    """

    rows: int
    nonfinite_close_quotes: int
    crossed_close_quotes: int
    zero_close_spreads: int
    negative_close_spreads: int


@dataclass(frozen=True)
class BidAskMidValidator:
    """Ελέγχει τη quote δομή και αναφέρει προβλήματα bid/ask close.

    Ο validator απαιτεί πεπερασμένες αριθμητικές ``mid_*`` τιμές,
    επειδή αυτές αποτελούν το price basis του H1 volatility experiment.
    Η OHLC συνέπεια και η θετικότητα ελέγχονται από τον υπάρχοντα
    ``DatasetValidator`` αφού οι mid στήλες γίνουν canonical OHLC.

    Crossed quotes και μη θετικά spreads καταγράφονται χωρίς αλλαγή
    ή αυτόματη απόρριψη raw rows.
    """

    def validate(self, frame: pd.DataFrame) -> QuoteQualityReport:
        """Επιστρέφει diagnostics χωρίς να μεταβάλει το input.

        Parameters
        ----------
        frame : pd.DataFrame
            Raw frame με bid/ask close, spread close και mid OHLC.

        Returns
        -------
        QuoteQualityReport
            Πλήθη προβλημάτων στα close quotes.

        Raises
        ------
        TypeError
            Αν το input δεν είναι pandas DataFrame.
        ValueError
            Αν το frame είναι κενό, λείπουν στήλες, υπάρχουν μη
            αριθμητικές quote τιμές ή μη πεπερασμένες mid OHLC τιμές.
        """

        if not isinstance(frame, pd.DataFrame):
            raise TypeError("Expected a pandas DataFrame.")

        if frame.empty:
            raise ValueError("The quote dataset is empty.")

        quote_columns = (
            "bid_close",
            "ask_close",
            "spread_close",
        )
        mid_columns = (
            "mid_open",
            "mid_high",
            "mid_low",
            "mid_close",
        )
        required_columns = quote_columns + mid_columns
        missing = sorted(set(required_columns) - set(frame.columns))

        if missing:
            raise ValueError(f"Missing quote columns: {missing}.")

        try:
            numeric = frame.loc[:, list(required_columns)].apply(
                pd.to_numeric,
                errors="raise",
            )
            values = numeric.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Bid/ask and mid quote columns must be numeric."
            ) from exc

        if not np.isfinite(values[:, len(quote_columns):]).all():
            raise ValueError(
                "Mid OHLC contains missing or nonfinite values."
            )

        bid_close = values[:, 0]
        ask_close = values[:, 1]
        spread_close = values[:, 2]
        finite_close_quotes = np.isfinite(values[:, :3]).all(axis=1)

        return QuoteQualityReport(
            rows=len(frame),
            nonfinite_close_quotes=int((~finite_close_quotes).sum()),
            crossed_close_quotes=int(
                (finite_close_quotes & (ask_close < bid_close)).sum()
            ),
            zero_close_spreads=int(
                (finite_close_quotes & (spread_close == 0)).sum()
            ),
            negative_close_spreads=int(
                (finite_close_quotes & (spread_close < 0)).sum()
            ),
        )


__all__ = [
    "BidAskMidValidator",
    "DatasetValidator",
    "QuoteQualityReport",
]
