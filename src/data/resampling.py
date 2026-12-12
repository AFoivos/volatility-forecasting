"""
Συντηρητικά εργαλεία OHLC resampling για market time series.

Σκοπός
-------
Το module είναι υπεύθυνο για τη μετατροπή ενός ήδη prepared
fixed-frequency OHLC dataset σε χαμηλότερη χρονική συχνότητα.

Παράδειγμα:

    BTCUSD 1-minute candles
        ↓
    OHLCResampler
        ↓
    BTCUSD 30-minute candles

Ευθύνη
--------------
Το resampling layer αναλαμβάνει:

- temporal aggregation,
- OHLC aggregation semantics,
- έλεγχο ότι κάθε target candle έχει πλήρη source coverage,
- συντηρητική απόρριψη μη ολοκληρωμένων candles στόχου.

Δεν αναλαμβάνει:

- loading,
- structural validation του raw dataset,
- timestamp normalization,
- duplicate correction,
- interpolation,
- gap filling,
- synthetic candle generation,
- return calculation,
- feature engineering.

Αυτές οι ευθύνες παραμένουν στα αντίστοιχα data / feature layers.

Αρχιτεκτονική
------------
Η αναμενόμενη χρήση είναι:

    registered source dataset
            ↓
        DataPipeline
            ↓
    validated / normalized / cleaned source candles
            ↓
       OHLCResampler
            ↓
    lower-frequency OHLC candles
            ↓
    transition policy / features / research pipeline

Συντηρητικός σχεδιασμός
-------------------
Το σημαντικότερο design decision είναι ότι incomplete target
candles ΔΕΝ συμπληρώνονται.

Για παράδειγμα, για:

    source frequency = 1 minute
    target frequency = 30 minutes

ένα πλήρες target candle απαιτεί ακριβώς:

    30 source observations.

Αν υπάρχουν μόνο 29, το target candle απορρίπτεται.

Έτσι ένα missing 1-minute observation δεν κρύβεται μέσα σε ένα
φαινομενικά κανονικό 30-minute OHLC candle.

Μελλοντικά στάδια
-------------
Αργότερα μπορούν να προστεθούν, αν υπάρξει πραγματική ανάγκη:

- alternative incomplete-bin policies,
- session-aware aggregation,
- configurable extra-column aggregation,
- dedicated resampling stage στο DataPipeline.

Δεν υλοποιούνται πρόωρα σε αυτή τη φάση.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OHLCResampler:
    """
    Συντηρητικό resampling πλήρων OHLC candles σταθερής συχνότητας.

    Παράμετροι
    ----------
    source_frequency : str
        Αναμενόμενη συχνότητα του source dataset.

        Example:

            "1min"

    target_frequency : str
        Επιθυμητή lower-frequency candle frequency.

        Example:

            "30min"

    timestamp_column : str
        Όνομα της normalized timestamp column.

        Default:

            "timestamp"

    Σημειώσεις
    -----
    Για κάθε target interval εφαρμόζονται τα standard OHLC rules:

        target open
            =
        first source open

        target high
            =
        max(source high)

        target low
            =
        min(source low)

        target close
            =
        last source close

    Αν υπάρχει ``volume`` column:

        target volume
            =
        sum(source volume)

    Ένα target candle διατηρείται μόνο αν περιέχει ακριβώς τον
    αναμενόμενο αριθμό source candles.

    Για source=1min και target=30min:

        expected_count = 30 / 1 = 30

    Αυτό αποτρέπει τη δημιουργία candles πάνω από missing
    intrabar data.
    """

    source_frequency: str
    target_frequency: str
    timestamp_column: str = "timestamp"

    def resample(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Aggregation προετοιμασμένου OHLC DataFrame στη συχνότητα στόχου.

        Παράμετροι
        ----------
        df : pd.DataFrame
        Προετοιμασμένα market data στη συχνότητα πηγής.

            Απαιτούμενες στήλες:

            - timestamp
            - open
            - high
            - low
            - close

            Η timestamp column πρέπει να έχει ήδη normalized
            pandas datetime representation.

        Επιστρέφει
        -------
        pd.DataFrame
            OHLC DataFrame χαμηλότερης συχνότητας που περιέχει μόνο πλήρη
            candles στόχου.

        Εξαιρέσεις
        ------
        TypeError
            Αν το ``df`` δεν είναι pandas DataFrame.

        ValueError
            Αν:

            - λείπουν απαιτούμενες στήλες,
            - τα timestamps δεν είναι datetime τιμές,
            - η συχνότητα στόχου δεν είναι μεγαλύτερη από τη συχνότητα πηγής,
            - ο λόγος συχνότητας στόχου προς πηγή δεν είναι ακέραιος,
            - το αποτέλεσμα δεν περιέχει κανένα πλήρες candle στόχου.

        Σημειώσεις
        -----
        Δεν εκτελείται interpolation ή συμπλήρωση gaps.

        Missing παρατηρήσεις της πηγής προκαλούν την αφαίρεση του αντίστοιχου
        candle στόχου αντί για τεχνητή διόρθωσή του.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος βασικού συμβολαίου εισόδου
        # -------------------------------------------------------------
        if not isinstance(
            df,
            pd.DataFrame,
        ):
            raise TypeError(
                "Expected a pandas DataFrame, "
                f"got {type(df).__name__!r}."
            )

        required_columns = {
            self.timestamp_column,
            "open",
            "high",
            "low",
            "close",
        }

        available_columns = set(
            df.columns
        )

        missing_columns = (
            required_columns
            - available_columns
        )

        if missing_columns:
            raise ValueError(
                "Missing required columns for OHLC resampling: "
                f"{sorted(missing_columns)}"
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος σχέσης συχνοτήτων
        # -------------------------------------------------------------
        #
        # pd.Timedelta μετατρέπει strings όπως:
        #
        #     "1min"
        #     "30min"
        #
        # σε χρονικές διάρκειες που μπορούν να συγκριθούν και
        # να χρησιμοποιηθούν αριθμητικά.
        #
        source_delta = pd.Timedelta(
            self.source_frequency
        )

        target_delta = pd.Timedelta(
            self.target_frequency
        )

        if target_delta <= source_delta:
            raise ValueError(
                "target_frequency must be larger than "
                "source_frequency."
            )

        frequency_ratio = (
            target_delta
            / source_delta
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Απαίτηση ακριβούς διαιρετότητας συχνοτήτων
        # -------------------------------------------------------------
        #
        # Θέλουμε target bins που αποτελούνται από ακέραιο αριθμό
        # candles πηγής.
        #
        # Για παράδειγμα:
        #
        #     30min / 1min = 30
        #
        # είναι έγκυρο.
        #
        if not float(
            frequency_ratio
        ).is_integer():
            raise ValueError(
                "target_frequency must be an integer multiple "
                "of source_frequency."
            )

        expected_source_rows = int(
            frequency_ratio
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Έλεγχος αναπαράστασης timestamp
        # -------------------------------------------------------------
        timestamp_series = df[
            self.timestamp_column
        ]

        if not isinstance(
            timestamp_series.dtype,
            pd.DatetimeTZDtype,
        ):
            raise ValueError(
                "timestamp column must contain timezone-aware "
                "pandas datetime values before resampling."
            )

        # -------------------------------------------------------------
        # Στάδιο 5: Κατασκευή ρητού αντιγράφου εργασίας
        # -------------------------------------------------------------
        #
        # Δεν μεταβάλλουμε το caller's DataFrame in place.
        #
        working_data = (
            df.copy()
            .sort_values(
                self.timestamp_column
            )
            .set_index(
                self.timestamp_column
            )
        )

        # -------------------------------------------------------------
        # Στάδιο 6: Ρύθμιση χρηματοοικονομικής σημασιολογίας aggregation
        # -------------------------------------------------------------
        #
        # Τα OHLC fields δεν μπορούν να aggregated με την ίδια
        # function:
        #
        # open  -> first
        # high  -> maximum
        # low   -> minimum
        # close -> last
        #
        aggregation_rules = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
        }

        # Το volume, όταν υπάρχει, είναι additive μέσα στο
        # διάστημα στόχου.
        if "volume" in working_data.columns:
            aggregation_rules[
                "volume"
            ] = "sum"

        # -------------------------------------------------------------
        # Στάδιο 7: Κατασκευή φυσικών bins στη συχνότητα στόχου
        # -------------------------------------------------------------
        #
        # Για 30-minute candles:
        #
        #     [00:00, 00:30)
        #     [00:30, 01:00)
        #     ...
        #
        # label="left"
        #     το timestamp του candle είναι η αρχή του interval.
        #
        # closed="left"
        #     το left boundary ανήκει στο bin.
        #
        resampler = working_data.resample(
            self.target_frequency,
            label="left",
            closed="left",
            origin="start_day",
        )

        aggregated_data = resampler.agg(
            aggregation_rules
        )

        # -------------------------------------------------------------
        # Στάδιο 8: Καταμέτρηση παρατηρήσεων πηγής ανά candle στόχου
        # -------------------------------------------------------------
        #
        # size() μετρά πόσα source rows μπήκαν σε κάθε target bin.
        #
        # Για BTCUSD 1m -> 30m θέλουμε:
        #
        #     count == 30
        #
        source_counts = (
            resampler.size()
        )

        complete_bin_mask = (
            source_counts
            == expected_source_rows
        )

        # -------------------------------------------------------------
        # Στάδιο 9: Απόρριψη μη ολοκληρωμένων candles
        # -------------------------------------------------------------
        #
        # Δεν γίνεται:
        #
        # fill
        # interpolation
        # forward-fill
        #
        # Το incomplete target candle απλώς δεν αποτελεί έγκυρο
        # observation του derived 30-minute dataset.
        #
        complete_data = (
            aggregated_data.loc[
                complete_bin_mask
            ]
            .dropna(
                subset=[
                    "open",
                    "high",
                    "low",
                    "close",
                ]
            )
            .reset_index()
        )

        # -------------------------------------------------------------
        # Στάδιο 10: Έλεγχος ύπαρξης χρησιμοποιήσιμης εξόδου
        # -------------------------------------------------------------
        if complete_data.empty:
            raise ValueError(
                "Resampling produced no complete target candles."
            )

        # -------------------------------------------------------------
        # Στάδιο 11: Επιστροφή ρητού dataset χαμηλότερης συχνότητας
        # -------------------------------------------------------------
        return complete_data


__all__ = [
    "OHLCResampler",
]
