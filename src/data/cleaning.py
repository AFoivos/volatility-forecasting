"""
Εργαλεία καθαρισμού datasets.

Το module αυτό περιέχει τον DatasetCleaner, ο οποίος είναι
υπεύθυνος για deterministic διορθώσεις σε market time-series
datasets μετά τον εντοπισμό data-quality προβλημάτων.

Βασική αρχή
-----------
Το validation και το cleaning είναι διαφορετικά layers.

Το validation απαντά:

    "Υπάρχει κάποιο πρόβλημα στο dataset;"

Το cleaning απαντά:

    "Πώς διορθώνουμε ένα γνωστό πρόβλημα;"

Ο DatasetCleaner μεταβάλλει τη representation των δεδομένων
επιστρέφοντας νέο DataFrame.

Δεν μεταβάλλει το input DataFrame in-place.

Cleaning policy
---------------
Στην πρώτη έκδοση το cleaner μπορεί να:

- ταξινομήσει timestamps χρονολογικά,
- αφαιρέσει duplicated timestamps,
- αφαιρέσει προαιρετικά rows με missing required values,
- επαναφέρει καθαρό RangeIndex.

Δεν κάνει:

- gap filling,
- interpolation,
- synthetic candle generation,
- resampling,
- price correction.

Αυτές οι ενέργειες απαιτούν ξεχωριστή και σαφή
research / transformation policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class DatasetCleaner:
    """
    Cleaner για market time-series datasets.

    Παράμετροι
    ----------
    timestamp_column : str
        Το όνομα της timestamp στήλης.

        Default:
        "timestamp"

    sort_timestamps : bool
        Αν είναι True, ταξινομεί το dataset σε αύξουσα
        χρονολογική σειρά.

        Default:
        True

    drop_duplicate_timestamps : bool
        Αν είναι True, αφαιρεί duplicated timestamps.

        Default:
        True

    duplicate_keep : {"first", "last"}
        Καθορίζει ποιο row θα διατηρηθεί όταν υπάρχουν
        duplicated timestamps.

        "first":
            διατηρείται η πρώτη εμφάνιση.

        "last":
            διατηρείται η τελευταία εμφάνιση.

        Default:
        "first"

    drop_missing_required_values : bool
        Αν είναι True, αφαιρεί rows που έχουν missing value
        σε τουλάχιστον μία required column.

        Default:
        False

        Παραμένει False από default επειδή η αυτόματη αφαίρεση
        observations είναι σημαντική research απόφαση.

    required_columns : tuple[str, ...]
        Columns στις οποίες εφαρμόζεται το optional
        missing-value cleaning.

        Default:
        (
            "timestamp",
            "open",
            "high",
            "low",
            "close",
        )

    reset_index : bool
        Αν είναι True, δημιουργεί νέο συνεχόμενο RangeIndex
        μετά την ολοκλήρωση του cleaning.

        Default:
        True

    Σημειώσεις
    -----
    Το cleaner υποθέτει ότι το dataset έχει ήδη περάσει
    από structural validation και timestamp normalization.

    Το component δεν εκτελεί validation.

    Εφαρμόζει μόνο τις cleaning policies που έχουν
    ενεργοποιηθεί από το configuration.
    """

    # -----------------------------------------------------------------
    # Ρύθμιση
    # -----------------------------------------------------------------

    timestamp_column: str = "timestamp"
    sort_timestamps: bool = True
    drop_duplicate_timestamps: bool = True
    duplicate_keep: Literal["first", "last"] = "first"

    drop_missing_required_values: bool = False

    required_columns: tuple[str, ...] = (
        "timestamp",
        "open",
        "high",
        "low",
        "close",
    )

    reset_index: bool = True

    def clean(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Εκτελεί ολόκληρο το cleaning pipeline.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Dataset που θέλουμε να καθαρίσουμε.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame μετά την εφαρμογή όλων
            των ενεργών cleaning stages.

        Σημειώσεις
        -----
        Το αρχικό DataFrame δεν μεταβάλλεται.

        Η σειρά των cleaning operations είναι σκόπιμη:

        1. copy
        2. chronological sorting
        3. duplicate timestamp removal
        4. optional missing-value removal
        5. index reset
        """

        # -------------------------------------------------------------
        # 1. Copy
        # -------------------------------------------------------------
        #
        # Δεν θέλουμε uncontrolled in-place mutation.
        #
        # Το αρχικό DataFrame μπορεί να χρησιμοποιείται
        # και σε άλλα experiments ή notebook cells.
        #
        cleaned_df = df.copy()

        # -------------------------------------------------------------
        # 2. Chronological sorting
        # -------------------------------------------------------------
        #
        # Αν sort_timestamps=True, ταξινομούμε το dataset
        # με βάση την timestamp column.
        #
        # Το sort_values() επιστρέφει νέο ordering των rows
        # χωρίς να αλλάζει τις πραγματικές market observations.
        #
        if self.sort_timestamps:
            cleaned_df = cleaned_df.sort_values(
                by=self.timestamp_column,
            )

        # -------------------------------------------------------------
        # 3. Duplicate timestamp removal
        # -------------------------------------------------------------
        #
        # Ένα market time-series dataset συνήθως πρέπει να έχει
        # μία observation ανά timestamp.
        #
        # Το subset δηλώνει ότι duplicate θεωρούμε rows
        # με ίδιο timestamp, ανεξάρτητα από τις υπόλοιπες columns.
        #
        # Το duplicate_keep καθορίζει ποια εμφάνιση
        # θα διατηρηθεί:
        #
        # "first"
        #     κρατάμε την πρώτη
        #
        # "last"
        #     κρατάμε την τελευταία
        #
        if self.drop_duplicate_timestamps:
            cleaned_df = cleaned_df.drop_duplicates(
                subset=[self.timestamp_column],
                keep=self.duplicate_keep,
            )

        # -------------------------------------------------------------
        # 4. Missing required values
        # -------------------------------------------------------------
        #
        # Από default ΔΕΝ αφαιρούμε rows με missing values.
        #
        # Η αφαίρεση market observations μπορεί να επηρεάσει:
        #
        # - returns,
        # - indicators,
        # - volatility estimates,
        # - backtesting,
        # - εκπαίδευση μοντέλου.
        #
        # Για αυτό απαιτεί explicit configuration:
        #
        # drop_missing_required_values=True
        #
        if self.drop_missing_required_values:
            cleaned_df = cleaned_df.dropna(
                subset=list(self.required_columns),
            )

        # -------------------------------------------------------------
        # 5. Reset index
        # -------------------------------------------------------------
        #
        # Μετά από sorting / duplicate removal / row dropping,
        # το αρχικό index μπορεί να έχει gaps:
        #
        # 0
        # 1
        # 4
        # 7
        #
        # Με reset_index(drop=True) δημιουργούμε:
        #
        # 0
        # 1
        # 2
        # 3
        #
        if self.reset_index:
            cleaned_df = cleaned_df.reset_index(
                drop=True,
            )

        return cleaned_df


__all__ = [
    "DatasetCleaner",
]
