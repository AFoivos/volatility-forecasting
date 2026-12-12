"""
Εργαλεία χρονικού validation.

Το module αυτό περιέχει τον TemporalValidator, ο οποίος είναι
υπεύθυνος για τον έλεγχο της χρονικής ακεραιότητας ενός
market time-series dataset.

Βασική αρχή
-----------
Το temporal validation εκτελείται ΑΦΟΥ έχει προηγηθεί:

    DatasetValidator
        ↓
    TimestampNormalizer
        ↓
    TemporalValidator

Ο DatasetValidator ελέγχει τη βασική δομή και την
ακεραιότητα των market δεδομένων.

Ο TimestampNormalizer μετατρέπει την timestamp column
σε σταθερή pandas datetime representation.

Ο TemporalValidator ελέγχει αν αυτή η χρονική δομή
είναι κατάλληλη για time-series analysis.

Validation policy
-----------------
ERROR:
    Σταματάει τη ροή με exception όταν η χρονική
    αναπαράσταση δεν είναι αξιόπιστη.

WARNING:
    Εμφανίζει πληροφορία αλλά επιτρέπει στη ροή
    να συνεχίσει όταν το πρόβλημα μπορεί να διορθωθεί
    αργότερα από το cleaning layer ή μπορεί να οφείλεται
    σε φυσιολογικό market closure.

Σημαντικό
---------
Το temporal validation ΔΕΝ διορθώνει τα δεδομένα.

Δεν κάνει:

- sorting,
- duplicate removal,
- gap filling,
- timestamp interpolation.

Αυτές είναι cleaning / transformation ευθύνες.
"""

from __future__ import annotations

from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class TemporalValidator:
    """
    Validator για τη χρονική ακεραιότητα market time-series datasets.

    Παράμετροι
    ----------
    timestamp_column : str
        Το όνομα της timestamp στήλης.

        Default:
        "timestamp"

    require_utc : bool
        Αν είναι True, απαιτεί η timestamp column
        να είναι timezone-aware και normalized σε UTC.

        Default:
        True

    expected_frequency : str | None
        Η αναμενόμενη χρονική απόσταση μεταξύ candles.

        Η τιμή πρέπει να είναι συμβατή με pandas.Timedelta().

        Παραδείγματα:
        "30min"
        "1h"
        "1D"

        Αν είναι None, δεν εκτελείται frequency validation.

        Default:
        None

    Σημειώσεις
    -----
    Το component υποθέτει ότι το dataset έχει ήδη περάσει
    από timestamp normalization.

    Δεν επαναλαμβάνει structural checks όπως:

    - αν το input είναι pandas DataFrame,
    - αν το dataset είναι κενό,
    - αν υπάρχει η timestamp column,
    - αν υπάρχουν τα OHLC columns.

    Οι έλεγχοι αυτοί ανήκουν στο structural validation layer.

    Το expected_frequency χρησιμοποιείται για δύο διαφορετικούς
    temporal ελέγχους:

    1. frequency-grid consistency
    2. gap detection

    Ένα μεγαλύτερο interval που παραμένει ακέραιο πολλαπλάσιο
    του expected frequency θεωρείται gap και παράγει WARNING.

    Ένα interval που δεν είναι ακέραιο πολλαπλάσιο του expected
    frequency θεωρείται temporal inconsistency και παράγει ERROR.
    """

    # -----------------------------------------------------------------
    # Ρύθμιση
    # -----------------------------------------------------------------

    timestamp_column: str = "timestamp"
    require_utc: bool = True
    expected_frequency: str | None = None

    def validate(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Εκτελεί ολόκληρο το temporal validation pipeline.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Dataset του οποίου η timestamp column έχει ήδη
            κανονικοποιηθεί από τον TimestampNormalizer.

        Επιστρέφει
        -------
        None
            Η method δεν μεταβάλλει και δεν επιστρέφει DataFrame.

            Αν οι temporal checks ολοκληρωθούν επιτυχώς,
            απλώς τερματίζει.

        Εξαιρέσεις
        ------
        TypeError
            Αν η timestamp column δεν έχει pandas datetime dtype.

        ValueError
            Αν:

            - υπάρχουν missing timestamps (NaT),
            - απαιτείται UTC αλλά η timestamp column
              δεν είναι timezone-aware ή δεν είναι UTC,
            - το expected_frequency δεν είναι έγκυρο,
            - υπάρχουν intervals που δεν είναι ευθυγραμμισμένα
              με το expected frequency.

        Σημειώσεις
        -----
        Τα duplicated timestamps, η μη χρονολογική σειρά
        και τα temporal gaps θεωρούνται WARNING.

        Ο λόγος είναι ότι μπορούν είτε:

        - να αντιμετωπιστούν αργότερα από το DatasetCleaner,
        - είτε να οφείλονται σε φυσιολογικά market closures.

        Gap detection σε αυτή τη φάση ΔΕΝ είναι ακόμα
        market-calendar-aware.
        """

        # -------------------------------------------------------------
        # Σειρά χρονικών ελέγχων
        # -------------------------------------------------------------
        #
        # Η σειρά των checks είναι σκόπιμη.
        #
        # Πρώτα επιβεβαιώνουμε ότι η timestamp representation
        # είναι κατάλληλη για temporal analysis.
        #
        # Μετά ελέγχουμε:
        #
        # - timezone
        # - missing timestamps
        # - duplicates
        # - chronological ordering
        #
        # Τέλος, αν έχει δηλωθεί expected_frequency,
        # ελέγχουμε:
        #
        # - frequency-grid consistency
        # - temporal gaps
        #
        self._validate_datetime_dtype(df)
        self._validate_timezone(df)
        self._validate_no_missing_timestamps(df)
        self._validate_unique_timestamp(df)
        self._validate_chronological_order(df)

        if self.expected_frequency is not None:
            self._validate_frequency_grid(df)
            self._validate_gaps(df)

    def _validate_datetime_dtype(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι η timestamp column έχει pandas datetime dtype.
        """

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # is_datetime64_any_dtype()
        # -------------------------------------------------------------
        #
        # Ελέγχει αν το dtype της Series ανήκει στην οικογένεια
        # των pandas / NumPy datetime64 dtypes.
        #
        # Παραδείγματα valid dtypes:
        #
        # datetime64[ns]
        # datetime64[ns, UTC]
        #
        if not pd.api.types.is_datetime64_any_dtype(
            timestamp_series.dtype
        ):
            raise TypeError(
                "Timestamp column must have a pandas datetime dtype. "
                f"Got {timestamp_series.dtype!r}."
            )

    def _validate_timezone(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι η timestamp column είναι normalized σε UTC
        όταν το configuration require_utc=True.
        """

        if not self.require_utc:
            return

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # dtype με timezone
        # -------------------------------------------------------------
        #
        # Αν το dtype δεν είναι DatetimeTZDtype,
        # τότε τα timestamps είναι timezone-naive.
        #
        if not isinstance(
            timestamp_series.dtype,
            pd.DatetimeTZDtype,
        ):
            raise ValueError(
                "Timestamp column must be timezone-aware "
                "when require_utc=True."
            )

        # -------------------------------------------------------------
        # Έλεγχος UTC
        # -------------------------------------------------------------
        #
        # Θέλουμε μία canonical timezone representation
        # για ολόκληρο το project.
        #
        timezone = str(timestamp_series.dtype.tz)

        if timezone != "UTC":
            raise ValueError(
                "Timestamp column must be normalized to UTC. "
                f"Got timezone {timezone!r}."
            )

    def _validate_no_missing_timestamps(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι δεν υπάρχουν missing timestamps (NaT).

        Missing timestamp θεωρείται ERROR επειδή ένα time-series row
        χωρίς γνωστή χρονική θέση δεν μπορεί να τοποθετηθεί αξιόπιστα
        στη χρονική ακολουθία.
        """

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # Μάσκα missing timestamps
        # -------------------------------------------------------------
        #
        # Στις datetime Series το missing timestamp
        # αναπαρίσταται ως:
        #
        # NaT
        #
        missing_mask = timestamp_series.isna()

        missing_count = missing_mask.sum()

        if missing_count > 0:
            raise ValueError(
                f"Found {missing_count} missing timestamps (NaT)."
            )

    def _validate_unique_timestamp(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει αν υπάρχουν duplicated timestamps.

        Τα duplicated timestamps θεωρούνται WARNING.

        Δεν αφαιρούνται εδώ.
        Η πιθανή διόρθωση ανήκει στο cleaning layer.
        """

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # Εντοπισμός διπλότυπων
        # -------------------------------------------------------------
        #
        # duplicated() με default keep="first":
        #
        # πρώτη εμφάνιση timestamp -> False
        # επόμενη ίδια timestamp   -> True
        #
        duplicate_mask = timestamp_series.duplicated()

        duplicate_count = duplicate_mask.sum()

        if duplicate_count > 0:
            print(
                "[WARNING] "
                f"Found {duplicate_count} duplicated timestamps."
            )

    def _validate_chronological_order(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι τα timestamps βρίσκονται σε αύξουσα
        χρονολογική σειρά.

        Unsorted timestamps θεωρούνται WARNING.

        Το validation δεν κάνει sorting.
        Η διόρθωση ανήκει στο cleaning layer.
        """

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # is_monotonic_increasing
        # -------------------------------------------------------------
        #
        # True:
        #     η χρονική σειρά κινείται μόνο προς τα εμπρός
        #     ή περιέχει ίσες διαδοχικές τιμές.
        #
        # False:
        #     υπάρχει τουλάχιστον ένα σημείο όπου
        #     η χρονική σειρά κινείται προς τα πίσω.
        #
        if not timestamp_series.is_monotonic_increasing:
            print(
                "[WARNING] "
                "Timestamps are not in chronological order."
            )

    def _validate_frequency_grid(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Ελέγχει ότι τα timestamp intervals είναι ευθυγραμμισμένα
        με το expected temporal frequency.

        Για παράδειγμα, αν:

            expected_frequency = "30min"

        θεωρούνται grid-aligned intervals:

            30min
            60min
            90min
            120min

        επειδή είναι ακέραια πολλαπλάσια των 30 λεπτών.

        Αντίθετα:

            45min

        δεν βρίσκεται πάνω στο αναμενόμενο 30-minute grid
        και θεωρείται temporal inconsistency.
        """

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # Expected frequency -> Timedelta
        # -------------------------------------------------------------
        #
        # Μετατρέπουμε το string configuration:
        #
        # "30min"
        #
        # σε:
        #
        # Timedelta("0 days 00:30:00")
        #
        # ώστε να μπορούμε να κάνουμε χρονικές πράξεις.
        #
        try:
            expected_delta = pd.Timedelta(
                self.expected_frequency
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid expected_frequency: "
                f"{self.expected_frequency!r}."
            ) from exc

        # Το expected frequency πρέπει να είναι θετικό.
        #
        # Τιμές όπως:
        #
        # "0min"
        # "-30min"
        #
        # δεν έχουν νόημα για market time-series frequency.
        if expected_delta <= pd.Timedelta(0):
            raise ValueError(
                "expected_frequency must represent "
                "a positive time interval."
            )

        # -------------------------------------------------------------
        # Διαφορές timestamps
        # -------------------------------------------------------------
        #
        # diff()
        # ------
        # Υπολογίζει:
        #
        # current timestamp - previous timestamp
        #
        # Η πρώτη τιμή είναι NaT επειδή δεν υπάρχει
        # προηγούμενο timestamp.
        #
        intervals = timestamp_series.diff().dropna()

        # -------------------------------------------------------------
        # Συμβατότητα με το πλέγμα συχνότητας
        # -------------------------------------------------------------
        #
        # Αν ένα interval ανήκει στο σωστό temporal grid,
        # πρέπει να διαιρείται ακριβώς με το expected_delta.
        #
        # Παράδειγμα:
        #
        # 60min % 30min = 0
        #
        # ενώ:
        #
        # 45min % 30min = 15min
        #
        invalid_mask = (
            intervals % expected_delta
        ) != pd.Timedelta(0)

        invalid_count = invalid_mask.sum()

        if invalid_count > 0:
            raise ValueError(
                f"Found {invalid_count} timestamp intervals "
                "that are not aligned with expected frequency "
                f"{self.expected_frequency!r}."
            )

    def _validate_gaps(
        self,
        df: pd.DataFrame,
    ) -> None:
        """
        Εντοπίζει χρονικά gaps μεγαλύτερα από το expected frequency.

        Τα gaps θεωρούνται WARNING.

        Σε αυτή τη φάση ο validator δεν γνωρίζει ακόμη
        market calendars ή trading sessions.

        Επομένως ένα gap μπορεί να σημαίνει:

        - missing candle,
        - weekend,
        - market closure,
        - session boundary.

        Για αυτό αναφέρεται αλλά δεν θεωρείται αυτόματα error.
        """

        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # Αναμενόμενη συχνότητα
        # -------------------------------------------------------------
        #
        # Η εγκυρότητα του expected_frequency έχει ήδη ελεγχθεί
        # από το _validate_frequency_grid().
        #
        expected_delta = pd.Timedelta(
            self.expected_frequency
        )

        # -------------------------------------------------------------
        # Διαφορές timestamps
        # -------------------------------------------------------------
        intervals = timestamp_series.diff().dropna()

        # -------------------------------------------------------------
        # Εντοπισμός gaps
        # -------------------------------------------------------------
        #
        # Gap θεωρούμε κάθε interval μεγαλύτερο
        # από το αναμενόμενο.
        #
        # Για 30-minute dataset:
        #
        # 30min -> normal
        # 60min -> gap
        # 90min -> gap
        #
        gap_mask = intervals > expected_delta

        gap_count = gap_mask.sum()

        if gap_count > 0:
            print(
                "[WARNING] "
                f"Found {gap_count} temporal gaps larger than "
                f"expected frequency {self.expected_frequency!r}."
            )


__all__ = [
    "TemporalValidator",
]