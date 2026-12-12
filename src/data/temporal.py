"""
Εργαλεία χρονικού profiling για market time-series datasets.

Το module αυτό περιέχει components για descriptive analysis
της χρονικής δομής ενός ήδη prepared time-series dataset.

Σκοπός
------
Το temporal profiling απαντά στην ερώτηση:

    "Πώς είναι χρονικά δομημένο αυτό το dataset;"

Για παράδειγμα:

- πότε ξεκινά και πότε τελειώνει,
- πόσες observations περιέχει,
- πόσα timestamp intervals υπάρχουν,
- ποιο είναι το συνολικό χρονικό span,
- ποιο είναι το minimum / median / maximum interval,
- πόσες διαδοχικές observations βρίσκονται ακριβώς
  στο expected frequency,
- ποια είναι η distribution των observed intervals.

Η βασική θέση του module στην architecture είναι:

    DataPipeline
        ↓
    prepared DataFrame
        ↓
    TemporalProfiler
        ↓
    TemporalProfile
        ↓
    GapAnalyzer
        ↓
    research / analysis policy

Διαχωρισμός ευθυνών
----------------------
Το module αυτό είναι diagnostic / descriptive.

Δεν κάνει:

- structural validation,
- timestamp normalization,
- chronological sorting,
- duplicate removal,
- gap filling,
- interpolation,
- market-calendar classification,
- feature engineering.

Οι responsibilities αυτές ανήκουν σε άλλα components.

Συγκεκριμένα:

    TemporalValidator
        ↓
    ελέγχει αν υπάρχει temporal inconsistency

ενώ:

    TemporalProfiler
        ↓
    περιγράφει quantitatively τη χρονική δομή

Το profiling δεν αλλάζει το input DataFrame.

Expected input
--------------
Η κανονική χρήση είναι πάνω στο αποτέλεσμα του DataPipeline:

    data = DataPipeline().run("eurusd_30m")

    metadata = get_dataset_metadata("eurusd_30m")

    profiler = TemporalProfiler(
        expected_frequency=metadata.expected_frequency,
    )

    profile = profiler.profile(data)

Το component επομένως υποθέτει ότι έχουν ήδη προηγηθεί:

    structural validation
        ↓
    timestamp normalization
        ↓
    temporal validation
        ↓
    deterministic cleaning

Μελλοντικά στάδια
-------------
Το module δεν επιχειρεί να εξηγήσει ΓΙΑΤΙ ένα interval
είναι μεγαλύτερο από το expected frequency.

Η detailed gap detection και measurement ανήκει στο:

    src/data/gaps.py

και η μελλοντική διάκριση:

    expected market closure
        vs
    suspicious missing data

θα αποτελέσει ξεχωριστό classification stage.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


# ---------------------------------------------------------------------
# Χρονικό profile
# ---------------------------------------------------------------------
#
# Το TemporalProfile είναι result object.
#
# Δεν εκτελεί calculations.
#
# Αποθηκεύει τα descriptive statistics που υπολογίζει
# ο TemporalProfiler.
#
# Η διάκριση είναι:
#
# TemporalProfiler
#     ↓
# computation
#
# TemporalProfile
#     ↓
# structured result
#
# Με αυτόν τον τρόπο η mathematical / pandas implementation
# παραμένει ξεχωριστή από την representation του αποτελέσματος.
#


@dataclass(frozen=True)
class TemporalProfile:
    """
    Structured summary της χρονικής δομής ενός dataset.

    Παράμετροι
    ----------
    start_timestamp : pd.Timestamp
        Το πρώτο timestamp του dataset.

    end_timestamp : pd.Timestamp
        Το τελευταίο timestamp του dataset.

    observation_count : int
        Ο συνολικός αριθμός observations / rows.

    interval_count : int
        Ο αριθμός temporal transitions μεταξύ διαδοχικών rows.

        Για N observations υπάρχουν:

            N - 1

        intervals.

        Παράδειγμα:

            timestamps:
            10:00
            10:30
            11:00

        έχουμε:

            3 observations
            2 intervals

    total_span : pd.Timedelta
        Η συνολική χρονική απόσταση:

            end_timestamp - start_timestamp

    expected_frequency : str
        Η configured expected frequency του dataset.

        Παράδειγμα:

            "30min"

    expected_interval : pd.Timedelta
        Η ίδια expected frequency σε pandas Timedelta
        representation.

        Παράδειγμα:

            "30min"

        γίνεται:

            Timedelta("0 days 00:30:00")

    minimum_interval : pd.Timedelta | None
        Το μικρότερο observed interval μεταξύ
        διαδοχικών timestamps.

        Είναι None όταν το dataset έχει μόνο μία observation
        και επομένως δεν υπάρχουν intervals.

    median_interval : pd.Timedelta | None
        Η median χρονική απόσταση μεταξύ διαδοχικών timestamps.

        Η median είναι χρήσιμη descriptive statistic επειδή
        επηρεάζεται λιγότερο από μεγάλα gaps σε σχέση με τον mean.

    maximum_interval : pd.Timedelta | None
        Το μεγαλύτερο observed interval.

        Μεγάλη τιμή εδώ μπορεί να υποδεικνύει μεγάλο gap,
        αλλά το TemporalProfile δεν επιχειρεί να το ταξινομήσει.

    expected_interval_count : int
        Πόσα observed intervals είναι ακριβώς ίσα
        με το expected interval.

    non_expected_interval_count : int
        Πόσα observed intervals διαφέρουν από το
        expected interval.

        Αυτό είναι descriptive statistic.

        Δεν σημαίνει αυτόματα ότι όλα αυτά τα intervals
        είναι corrupted observations.

        Για παράδειγμα, μπορεί να αντιστοιχούν σε:

        - weekend closure,
        - exchange closure,
        - holiday,
        - πραγματικά missing observations.

    expected_interval_ratio : float | None
        Το ποσοστό των intervals που είναι ακριβώς
        ίσα με το expected interval:

            expected_interval_count
            -----------------------
                 interval_count

        Επιστρέφεται None όταν δεν υπάρχουν intervals.

    Σημειώσεις
    -----
    Το object είναι frozen dataclass επειδή αναπαριστά
    result / diagnostic state που δεν θέλουμε να αλλάζει
    accidental μετά τον υπολογισμό του.

    Το TemporalProfile δεν περιέχει gap records.

    Τα individual gaps θα αποτελέσουν responsibility
    του GapAnalyzer στο gaps.py.
    """

    start_timestamp: pd.Timestamp
    end_timestamp: pd.Timestamp

    observation_count: int
    interval_count: int

    total_span: pd.Timedelta

    expected_frequency: str
    expected_interval: pd.Timedelta

    minimum_interval: pd.Timedelta | None
    median_interval: pd.Timedelta | None
    maximum_interval: pd.Timedelta | None

    expected_interval_count: int
    non_expected_interval_count: int

    expected_interval_ratio: float | None


# ---------------------------------------------------------------------
# Χρονικός profiler
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalProfiler:
    """
    Υπολογίζει descriptive temporal statistics για ένα dataset.

    Παράμετροι
    ----------
    expected_frequency : str
        Η αναμενόμενη χρονική απόσταση μεταξύ observations.

        Η τιμή πρέπει να μπορεί να μετατραπεί από:

            pandas.Timedelta()

        Παραδείγματα:

            "1min"
            "30min"
            "1h"
            "1D"

    timestamp_column : str
        Το όνομα της timestamp column.

        Default:

            "timestamp"

    Εξαιρέσεις
    ------
    ValueError
        Αν το expected_frequency δεν μπορεί να μετατραπεί
        σε pandas Timedelta ή αν αντιπροσωπεύει μη θετικό
        χρονικό διάστημα.

    Σημειώσεις
    -----
    Το component προορίζεται να χρησιμοποιείται πάνω
    σε prepared DataFrame.

    Δηλαδή αναμένει ότι η timestamp column:

    - υπάρχει,
    - έχει datetime dtype,
    - δεν περιέχει NaT,
    - είναι chronologically sorted,
    - έχει ήδη περάσει temporal validation.

    Δεν επαναλαμβάνουμε ολόκληρο τον TemporalValidator εδώ.

    Αυτό διατηρεί το separation of concerns:

        TemporalValidator
            ↓
        validity / integrity

        TemporalProfiler
            ↓
        descriptive diagnostics
    """

    expected_frequency: str
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        """
        Ελέγχει ότι το profiler configuration είναι έγκυρο.

        Εξαιρέσεις
        ------
        ValueError
            Αν το expected_frequency:

            - δεν μπορεί να μετατραπεί σε pandas Timedelta,
            - είναι μηδέν,
            - είναι αρνητικό.

        Σημειώσεις
        -----
        Το validation εδώ αφορά το configuration
        του ίδιου του TemporalProfiler.

        Δεν αποτελεί dataset validation.
        """

        # -------------------------------------------------------------
        # Έλεγχος ρύθμισης αναμενόμενης συχνότητας
        # -------------------------------------------------------------
        #
        # Η pandas.Timedelta() μετατρέπει textual duration
        # representations σε objects κατάλληλα για temporal arithmetic.
        #
        # Παράδειγμα:
        #
        # "30min"
        #     ↓
        # Timedelta("0 days 00:30:00")
        #
        try:
            expected_interval = pd.Timedelta(
                self.expected_frequency
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Invalid expected_frequency: "
                f"{self.expected_frequency!r}."
            ) from exc

        # -------------------------------------------------------------
        # Απαίτηση θετικής διάρκειας
        # -------------------------------------------------------------
        #
        # Time-series frequency πρέπει να είναι strictly positive.
        #
        # Δεν έχουν temporal νόημα configurations όπως:
        #
        # "0min"
        # "-30min"
        #
        if expected_interval <= pd.Timedelta(0):
            raise ValueError(
                "expected_frequency must represent "
                "a positive time interval."
            )

    def profile(
        self,
        df: pd.DataFrame,
    ) -> TemporalProfile:
        """
        Δημιουργεί temporal profile για το input dataset.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Προετοιμασμένο market time-series dataset.

            Η timestamp column αναμένεται να έχει ήδη
            normalized pandas datetime representation
            και chronological ordering.

        Επιστρέφει
        -------
        TemporalProfile
            Structured temporal summary του dataset.

        Σημειώσεις
        -----
        Για timestamps:

            t_0, t_1, ..., t_n

        υπολογίζουμε τα διαδοχικά intervals:

            Δt_i = t_i - t_{i-1}

        Στην pandas αυτό αντιστοιχεί σε:

            timestamp_series.diff()

        Η πρώτη τιμή της diff() είναι NaT επειδή
        δεν υπάρχει προηγούμενο timestamp.

        Για αυτό χρησιμοποιούμε:

            .dropna()

        πριν υπολογίσουμε interval statistics.

        Το method δεν μεταβάλλει το input DataFrame.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Πρόσβαση στα timestamps
        # -------------------------------------------------------------
        #
        # Δεν δημιουργούμε copy του ολόκληρου DataFrame,
        # επειδή δεν πρόκειται να κάνουμε mutation.
        #
        # Παίρνουμε μόνο reference στη timestamp Series
        # για read-only calculations.
        #
        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # Στάδιο 2: Βασικά χρονικά όρια dataset
        # -------------------------------------------------------------
        #
        # Στο prepared dataset θεωρούμε chronological ordering.
        #
        # Άρα:
        #
        #.iloc[0]
        #     ↓
        # earliest observation
        #
        # .iloc[-1]
        #     ↓
        # latest observation
        #
        start_timestamp = timestamp_series.iloc[0]
        end_timestamp = timestamp_series.iloc[-1]

        observation_count = len(timestamp_series)

        # -------------------------------------------------------------
        # Στάδιο 3: Συνολική χρονική έκταση
        # -------------------------------------------------------------
        #
        # Ο συνολικός χρόνος που καλύπτει το dataset είναι:
        #
        #     T = t_last - t_first
        #
        total_span = (
            end_timestamp
            - start_timestamp
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Αναμενόμενη συχνότητα
        # -------------------------------------------------------------
        #
        # Μετατρέπουμε το configuration σε Timedelta ώστε
        # να μπορούμε να κάνουμε direct comparisons με
        # παρατηρούμενες διαφορές timestamps.
        #
        expected_interval = pd.Timedelta(
            self.expected_frequency
        )

        # -------------------------------------------------------------
        # Στάδιο 5: Παρατηρούμενα διαστήματα timestamps
        # -------------------------------------------------------------
        #
        # Η pandas diff() υπολογίζει:
        #
        #     Δt_i = t_i - t_{i-1}
        #
        # Για παράδειγμα:
        #
        # 10:00
        # 10:30
        # 11:00
        #
        # γίνεται:
        #
        # NaT
        # 30min
        # 30min
        #
        # Η πρώτη τιμή αφαιρείται επειδή δεν υπάρχει
        # προηγούμενη observation.
        #
        intervals = (
            timestamp_series
            .diff()
            .dropna()
        )

        interval_count = len(intervals)

        # -------------------------------------------------------------
        # Στάδιο 6: Περίπτωση χωρίς χρονικά διαστήματα
        # -------------------------------------------------------------
        #
        # Ένα valid non-empty dataset μπορεί θεωρητικά
        # να περιέχει μόνο μία observation.
        #
        # Τότε:
        #
        # observation_count = 1
        # interval_count = 0
        #
        # και statistics όπως min / median / max
        # δεν ορίζονται.
        #
        if interval_count == 0:
            return TemporalProfile(
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                observation_count=observation_count,
                interval_count=0,
                total_span=total_span,
                expected_frequency=self.expected_frequency,
                expected_interval=expected_interval,
                minimum_interval=None,
                median_interval=None,
                maximum_interval=None,
                expected_interval_count=0,
                non_expected_interval_count=0,
                expected_interval_ratio=None,
            )

        # -------------------------------------------------------------
        # Στάδιο 7: Περιγραφικά στατιστικά χρονικών διαστημάτων
        # -------------------------------------------------------------
        #
        # minimum_interval
        # ----------------
        # Το μικρότερο observed spacing.
        #
        # median_interval
        # ---------------
        # Η median του distribution.
        #
        # maximum_interval
        # ----------------
        # Το μεγαλύτερο observed spacing.
        #
        # Το maximum είναι ιδιαίτερα χρήσιμο σαν πρώτη
        # ένδειξη για μεγάλα temporal gaps.
        #
        minimum_interval = intervals.min()
        median_interval = intervals.median()
        maximum_interval = intervals.max()

        # -------------------------------------------------------------
        # Στάδιο 8: Σύγκριση με το αναμενόμενο διάστημα
        # -------------------------------------------------------------
        #
        # Δημιουργούμε boolean mask:
        #
        # intervals == expected_interval
        #
        # Για κάθε transition:
        #
        # True
        #     αν είναι ακριβώς το expected spacing
        #
        # False
        #     αν είναι διαφορετικό
        #
        # Στην pandas:
        #
        # True = 1
        # False = 0
        #
        # οπότε .sum() μετρά πόσα expected intervals έχουμε.
        #
        expected_mask = (
            intervals
            == expected_interval
        )

        expected_interval_count = int(
            expected_mask.sum()
        )

        non_expected_interval_count = (
            interval_count
            - expected_interval_count
        )

        # -------------------------------------------------------------
        # Στάδιο 9: Λόγος αναμενόμενων διαστημάτων
        # -------------------------------------------------------------
        #
        # Υπολογίζουμε:
        #
        #               expected intervals
        # ratio = -------------------------------
        #               all observed intervals
        #
        # Παράδειγμα:
        #
        # 98 expected intervals
        #  2 larger intervals
        #
        # ratio = 98 / 100 = 0.98
        #
        expected_interval_ratio = (
            expected_interval_count
            / interval_count
        )

        # -------------------------------------------------------------
        # Στάδιο 10: Δομημένο αποτέλεσμα
        # -------------------------------------------------------------
        #
        # Επιστρέφουμε result object αντί για dictionary.
        #
        # Αυτό κάνει το API explicit:
        #
        # profile.start_timestamp
        # profile.maximum_interval
        # profile.expected_interval_ratio
        #
        return TemporalProfile(
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
            observation_count=observation_count,
            interval_count=interval_count,
            total_span=total_span,
            expected_frequency=self.expected_frequency,
            expected_interval=expected_interval,
            minimum_interval=minimum_interval,
            median_interval=median_interval,
            maximum_interval=maximum_interval,
            expected_interval_count=expected_interval_count,
            non_expected_interval_count=non_expected_interval_count,
            expected_interval_ratio=expected_interval_ratio,
        )

    def interval_distribution(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Υπολογίζει τη distribution των observed timestamp intervals.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Προετοιμασμένο market time-series dataset.

        Επιστρέφει
        -------
        pd.DataFrame
            DataFrame με columns:

            interval
                Το observed timestamp interval.

            count
                Πόσες φορές εμφανίζεται.

            share
                Το ποσοστό του συγκεκριμένου interval
                επί όλων των observed transitions.

        Σημειώσεις
        -----
        Η method είναι χρήσιμη για exploratory diagnostics.

        Για παράδειγμα, σε 30-minute dataset μπορεί να δούμε:

            interval    count    share
            30min       50000    0.995
            60min          20    0.0004
            2 days         250    0.0046

        Αυτό δεν αποτελεί gap classification.

        Απλώς περιγράφει τη distribution των temporal spacings.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Διαφορές timestamps
        # -------------------------------------------------------------
        #
        # Όπως και στο profile():
        #
        #     Δt_i = t_i - t_{i-1}
        #
        timestamp_series = df[self.timestamp_column]

        intervals = (
            timestamp_series
            .diff()
            .dropna()
        )

        # -------------------------------------------------------------
        # Στάδιο 2: Απουσία χρονικών διαστημάτων
        # -------------------------------------------------------------
        #
        # Για dataset με μία observation επιστρέφουμε
        # empty DataFrame με σταθερό schema.
        #
        if intervals.empty:
            return pd.DataFrame(
                columns=[
                    "interval",
                    "count",
                    "share",
                ]
            )

        # -------------------------------------------------------------
        # Στάδιο 3: Καταμετρήσεις συχνοτήτων
        # -------------------------------------------------------------
        #
        # value_counts()
        # --------------
        # Μετρά πόσες φορές εμφανίζεται κάθε unique interval.
        #
        # sort_index()
        # ------------
        # Ταξινομεί τα intervals χρονικά:
        #
        # 1min
        # 2min
        # 5min
        # 1h
        # ...
        #
        # αντί να τα ταξινομεί με βάση το count.
        #
        interval_counts = (
            intervals
            .value_counts(sort=False)
            .sort_index()
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Μετατροπή Series -> DataFrame
        # -------------------------------------------------------------
        #
        # Με rename_axis() δίνουμε semantic όνομα
        # στο Series index.
        #
        # Με reset_index() μετατρέπουμε το index
        # σε κανονική DataFrame column.
        #
        distribution = (
            interval_counts
            .rename_axis("interval")
            .reset_index(name="count")
        )

        # -------------------------------------------------------------
        # Στάδιο 5: Σχετικό ποσοστό
        # -------------------------------------------------------------
        #
        # Για κάθε interval:
        #
        #             interval count
        # share = -------------------------
        #             total intervals
        #
        distribution["share"] = (
            distribution["count"]
            / len(intervals)
        )

        return distribution


__all__ = [
    "TemporalProfile",
    "TemporalProfiler",
]
