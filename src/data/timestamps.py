"""
Εργαλεία κανονικοποίησης timestamps.

Το module αυτό περιέχει components που είναι υπεύθυνα
για την κανονικοποίηση της timestamp στήλης ενός dataset.

Βασική αρχή
-----------
Το timestamp normalization είναι transformation.

ΔΕΝ είναι validation.

Το component υποθέτει ότι το dataset έχει ήδη περάσει
το structural validation του DatasetValidator.

Δηλαδή θεωρούμε ήδη ότι:

- το input είναι pandas DataFrame,
- το dataset δεν είναι κενό,
- υπάρχει η timestamp column.

Η ευθύνη αυτού του module είναι να μετατρέψει
την timestamp representation σε μία σταθερή και προβλέψιμη μορφή.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimestampNormalizer:
    """
    Κανονικοποιεί την timestamp στήλη ενός market dataset.

    Παράμετροι
    ----------
    timestamp_column : str
        Το όνομα της timestamp στήλης.

        Default:
        "timestamp"

    utc : bool
        Αν είναι True, η pandas.to_datetime()
        μετατρέπει / κανονικοποιεί τα timestamps σε UTC.

        Default:
        True

    Σημειώσεις
    -----
    Το component αυτό ΔΕΝ εκτελεί structural validation.

    Υποθέτει ότι το DataFrame έχει ήδη περάσει από:

        DatasetValidator.validate(df)

    και επομένως θεωρεί δεδομένο ότι:

    - το input είναι pandas DataFrame,
    - υπάρχει η timestamp column,
    - το dataset δεν είναι κενό.

    Το component επίσης δεν ελέγχει:

    - chronological ordering,
    - duplicated timestamps,
    - missing intervals,
    - expected frequency.

    Αυτές οι ευθύνες ανήκουν στο temporal validation layer.
    """

    # -----------------------------------------------------------------
    # Ρύθμιση
    # -----------------------------------------------------------------

    timestamp_column: str = "timestamp"
    utc: bool = True

    def normalize(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Κανονικοποιεί την timestamp στήλη του DataFrame.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Dataset που έχει ήδη περάσει structural validation.

        Επιστρέφει
        -------
        pd.DataFrame
            Νέο DataFrame όπου η timestamp column έχει μετατραπεί
            σε pandas datetime representation.

        Εξαιρέσεις
        ------
        ValueError
            Αν κάποια timestamp τιμή δεν μπορεί να μετατραπεί
            σε datetime.

        Σημειώσεις
        -----
        Δεν μεταβάλλουμε το αρχικό DataFrame in-place.

        Δημιουργούμε copy ώστε το transformation να είναι explicit
        και να μην αλλάζει σιωπηρά το object του caller.
        """

        # -------------------------------------------------------------
        # 1. Copy
        # -------------------------------------------------------------
        #
        # Δεν θέλουμε uncontrolled in-place mutation.
        #
        # Το input DataFrame μπορεί να χρησιμοποιείται και αλλού
        # μέσα σε notebook, experiment ή pipeline.
        #
        # Για αυτό δημιουργούμε νέο DataFrame και εφαρμόζουμε
        # το transformation επάνω σε αυτό.
        normalized_df = df.copy()

        # -------------------------------------------------------------
        # 2. Timestamp conversion
        # -------------------------------------------------------------
        #
        # pd.to_datetime()
        # ----------------
        # Μετατρέπει values όπως:
        #
        # "2025-01-01 10:30:00"
        #
        # σε pandas datetime representation.
        #
        # errors="raise"
        # --------------
        # Αν κάποια τιμή δεν μπορεί να μετατραπεί,
        # θέλουμε το operation να αποτύχει καθαρά.
        #
        # Δεν χρησιμοποιούμε:
        #
        # errors="coerce"
        #
        # επειδή αυτό θα μετέτρεπε invalid timestamps σε NaT
        # και θα έκρυβε ένα πιθανό data-quality problem.
        #
        # utc=self.utc
        # ------------
        # Αν utc=True, τα timestamps κανονικοποιούνται σε UTC.
        normalized_df[self.timestamp_column] = pd.to_datetime(
            normalized_df[self.timestamp_column],
            errors="raise",
            utc=self.utc,
        )

        # -------------------------------------------------------------
        # 3. Return
        # -------------------------------------------------------------
        #
        # Το component κάνει μόνο timestamp transformation.
        #
        # Δεν κάνει:
        #
        # - sorting
        # - duplicate removal
        # - gap filling
        # - frequency validation
        #
        # Αυτά ανήκουν σε άλλα layers.
        return normalized_df


__all__ = [
    "TimestampNormalizer",
]