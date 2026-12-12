"""
Εργαλεία ανάλυσης gaps για market time-series datasets.

Το module αυτό περιέχει τον GapAnalyzer, ο οποίος είναι υπεύθυνος
για τον αναλυτικό εντοπισμό και τη μέτρηση temporal gaps σε ένα
ήδη prepared market time-series dataset.

Σκοπός
------
Το gap analysis απαντά στην ερώτηση:

    "Πού ακριβώς υπάρχουν μεγαλύτερα-than-expected
    χρονικά intervals και πόσα expected temporal grid slots
    παρεμβάλλονται μεταξύ δύο διαδοχικών timestamps;"

Η βασική θέση του module στην architecture είναι:

    DataPipeline
        ↓
    prepared DataFrame
        ↓
    TemporalProfiler
        ↓
    descriptive temporal structure

και παράλληλα:

    DataPipeline
        ↓
    prepared DataFrame
        ↓
    GapAnalyzer
        ↓
    detailed gap records
        ↓
    research / future classification policy

Διαχωρισμός ευθυνών
----------------------
Το GapAnalyzer είναι diagnostic / analytical component.

Δεν κάνει:

- structural validation,
- timestamp normalization,
- chronological sorting,
- duplicate removal,
- gap filling,
- interpolation,
- synthetic candle generation,
- resampling,
- market-calendar classification,
- holiday classification,
- feature engineering.

Η διάκριση μεταξύ των temporal components είναι:

    TemporalValidator
        ↓
    "Υπάρχει temporal inconsistency;"

    TemporalProfiler
        ↓
    "Πώς είναι συνολικά δομημένο το dataset;"

    GapAnalyzer
        ↓
    "Πού ακριβώς βρίσκονται τα gaps και πόσο μεγάλα είναι;"

Το module δεν μεταβάλλει το input DataFrame.

Expected input
--------------
Η κανονική χρήση είναι πάνω σε prepared data:

    data = DataPipeline().run("eurusd_30m")

    metadata = get_dataset_metadata("eurusd_30m")

    analyzer = GapAnalyzer(
        expected_frequency=metadata.expected_frequency,
    )

    gaps = analyzer.analyze(data)

Το component επομένως υποθέτει ότι έχουν ήδη προηγηθεί:

    structural validation
        ↓
    timestamp normalization
        ↓
    temporal validation
        ↓
    deterministic cleaning

Mathematical interpretation
---------------------------
Για δύο διαδοχικά timestamps:

    t_(i-1), t_i

ορίζουμε το observed interval:

    Δt_i = t_i - t_(i-1)

και το configured expected interval:

    Δt_expected

Έχουμε gap όταν:

    Δt_i > Δt_expected

Αν τα timestamps βρίσκονται πάνω στο expected temporal grid,
τότε ο αριθμός των expected intermediate grid slots είναι:

                              Δt_i
    missing_grid_slots = --------------- - 1
                          Δt_expected

Παράδειγμα για 30-minute data:

    previous timestamp = 10:00
    next timestamp     = 11:30

τότε:

    observed interval = 90 minutes
    expected interval = 30 minutes

και:

    90
    -- - 1 = 2
    30

Άρα μεταξύ των δύο observed timestamps υπάρχουν
δύο expected temporal grid slots:

    10:30
    11:00

Σημαντικό:

Αυτό δεν σημαίνει από μόνο του ότι πρόκειται για δύο
πραγματικά missing market observations.

Για παράδειγμα, τα ίδια theoretical grid slots μπορεί
να βρίσκονται μέσα σε:

- weekend closure,
- holiday closure,
- exchange closure,
- session boundary.

Η excess interval duration ορίζεται ως:

    excess_interval_duration
        =
    observed_interval - expected_interval

οπότε στο ίδιο παράδειγμα:

    90min - 30min = 60min

Important limitation
--------------------
Το GapAnalyzer εντοπίζει και μετρά gaps.

Δεν αποφασίζει ΓΙΑΤΙ υπάρχει ένα gap.

Ένα μεγαλύτερο interval μπορεί να αντιστοιχεί σε:

- πραγματικά missing market data,
- weekend closure,
- exchange closure,
- holiday,
- session boundary,
- trading halt,
- άλλο market-specific event.

Επομένως οι quantities:

    missing_grid_slot_count
    excess_interval_duration

είναι καθαρά temporal / mathematical diagnostics.

Δεν αποτελούν από μόνες τους απόδειξη ότι έχουν χαθεί
market observations από το dataset.

Η διάκριση:

    expected market closure
        vs
    suspicious missing data

θα πρέπει να αποτελεί ξεχωριστό future classification stage.

Μελλοντικά στάδια
-------------
Μελλοντικά μπορεί να προστεθεί ξεχωριστό component που θα
χρησιμοποιεί:

- asset class,
- exchange / venue,
- trading sessions,
- weekends,
- market calendars,
- holiday calendars,

ώστε να ταξινομεί τα gap records.

Αυτό δεν υλοποιείται εδώ ώστε να αποφύγουμε premature
market-calendar abstraction και να διατηρήσουμε καθαρό
separation of concerns.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class GapAnalyzer:
    """
    Εντοπίζει και μετρά temporal gaps σε prepared time-series data.

    Παράμετροι
    ----------
    expected_frequency : str
        Η αναμενόμενη χρονική απόσταση μεταξύ διαδοχικών
        observations.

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
        Αν το expected_frequency:

        - δεν μπορεί να μετατραπεί σε pandas Timedelta,
        - είναι μηδέν,
        - είναι αρνητικό.

    Σημειώσεις
    -----
    Το GapAnalyzer προορίζεται να χρησιμοποιείται πάνω
    σε prepared DataFrame.

    Αναμένει ότι η timestamp column:

    - υπάρχει,
    - έχει pandas datetime dtype,
    - δεν περιέχει NaT,
    - είναι chronologically sorted,
    - δεν περιέχει duplicated timestamps,
    - έχει ήδη περάσει temporal validation.

    Δεν επαναλαμβάνουμε ολόκληρο τον TemporalValidator.

    Αυτό είναι intentional separation of concerns:

        TemporalValidator
            ↓
        temporal validity

        GapAnalyzer
            ↓
        detailed temporal diagnostics

    Το component δεν κάνει mutation του input DataFrame.

    Επίσης δεν επιχειρεί να ερμηνεύσει τα detected gaps
    ως πραγματικό data loss.

    Η classification ενός gap απαιτεί επιπλέον market context.
    """

    expected_frequency: str
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        """
        Ελέγχει ότι το configuration του GapAnalyzer είναι έγκυρο.

        Εξαιρέσεις
        ------
        ValueError
            Αν το expected_frequency δεν μπορεί να μετατραπεί
            σε pandas Timedelta ή αν δεν είναι strictly positive.

        Σημειώσεις
        -----
        Αυτό το validation αφορά αποκλειστικά το configuration
        του GapAnalyzer.

        Δεν αποτελεί dataset validation.

        Η ίδια σχεδιαστική λογική χρησιμοποιείται και στον
        TemporalProfiler:

            component configuration
                ↓
            __post_init__()

        ενώ:

            dataset integrity
                ↓
            TemporalValidator
        """

        # -------------------------------------------------------------
        # Έλεγχος ρύθμισης αναμενόμενης συχνότητας
        # -------------------------------------------------------------
        #
        # Η pandas.Timedelta() μετατρέπει textual duration
        # representations σε αντικείμενα κατάλληλα για temporal
        # αριθμητικές πράξεις.
        #
        # Παράδειγμα:
        #
        #     "30min"
        #
        # γίνεται:
        #
        #     Timedelta("0 days 00:30:00")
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
        # Η expected frequency πρέπει να είναι strictly positive.
        #
        # Configurations όπως:
        #
        #     "0min"
        #     "-30min"
        #
        # δεν έχουν νόημα ως spacing μεταξύ market observations.
        #
        if expected_interval <= pd.Timedelta(0):
            raise ValueError(
                "expected_frequency must represent "
                "a positive time interval."
            )

    def analyze(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Εντοπίζει όλα τα temporal gaps του input dataset.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Προετοιμασμένο market time-series dataset.

            Η timestamp column αναμένεται να έχει ήδη
            normalized pandas datetime representation,
            chronological ordering και να έχει περάσει
            temporal validation.

        Επιστρέφει
        -------
        pd.DataFrame
            Ένα DataFrame με μία row ανά detected gap.

            Οι columns είναι:

            previous_timestamp
                Το timestamp της observation ακριβώς πριν
                από το gap.

            next_timestamp
                Το timestamp της πρώτης observation μετά
                από το gap.

            observed_interval
                Η πραγματική χρονική απόσταση μεταξύ:

                    previous_timestamp
                        και
                    next_timestamp

            expected_interval
                Το configured expected interval του dataset.

            missing_grid_slot_count
                Ο αριθμός των expected temporal grid slots που
                βρίσκονται μεταξύ των δύο observed timestamps,
                εξαιρώντας το endpoint που πράγματι υπάρχει.

                Υπολογίζεται ως:

                                             observed_interval
                    missing_grid_slots = ----------------------------- - 1
                                             expected_interval

                Η τιμή είναι καθαρά temporal / mathematical
                measure.

                Δεν σημαίνει αυτόματα ότι τα αντίστοιχα slots
                είναι πραγματικά missing market observations.

                Για παράδειγμα μπορεί να αντιστοιχούν σε:

                - weekend closure,
                - holiday,
                - exchange closure,
                - session boundary.

            excess_interval_duration
                Το χρονικό μέρος του observed interval που
                υπερβαίνει ένα normal expected transition:

                    excess_interval_duration
                        =
                    observed_interval - expected_interval

                Και αυτή η ποσότητα αποτελεί temporal measure.

                Δεν συνεπάγεται από μόνη της πραγματικό data loss.

            Αν δεν υπάρχουν gaps, επιστρέφεται empty DataFrame
            με το ίδιο σταθερό schema.

        Σημειώσεις
        -----
        Για timestamps:

            t_0, t_1, ..., t_n

        υπολογίζουμε:

            Δt_i = t_i - t_(i-1)

        μέσω:

            timestamp_series.diff()

        Gap θεωρούμε κάθε interval για το οποίο:

            Δt_i > Δt_expected

        Η method δεν επιχειρεί να χαρακτηρίσει το gap ως:

        - valid market closure,
        - weekend,
        - holiday,
        - corrupted / missing data.

        Αυτό απαιτεί market-calendar-aware classification
        και αποτελεί διαφορετική responsibility.

        Η method δεν μεταβάλλει το input DataFrame.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Πρόσβαση στα timestamps
        # -------------------------------------------------------------
        #
        # Δεν δημιουργούμε copy ολόκληρου του DataFrame επειδή
        # το GapAnalyzer εκτελεί μόνο read-only calculations.
        #
        # Παίρνουμε reference στη timestamp Series.
        #
        # Η ύπαρξη και εγκυρότητα αυτής της column αναμένεται
        # να έχει ήδη ελεγχθεί από τα upstream data components.
        #
        timestamp_series = df[self.timestamp_column]

        # -------------------------------------------------------------
        # Στάδιο 2: Αναμενόμενο χρονικό διάστημα
        # -------------------------------------------------------------
        #
        # Το configuration έχει ήδη ελεγχθεί στο __post_init__().
        #
        # Εδώ μετατρέπουμε ξανά το string σε Timedelta ώστε
        # να το χρησιμοποιήσουμε στις calculations της method.
        #
        expected_interval = pd.Timedelta(
            self.expected_frequency
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Παρατηρούμενα διαστήματα timestamps
        # -------------------------------------------------------------
        #
        # Η pandas diff() υπολογίζει:
        #
        #     Δt_i = t_i - t_(i-1)
        #
        # Παράδειγμα:
        #
        #     timestamp
        #
        #     10:00
        #     10:30
        #     11:30
        #
        # γίνεται:
        #
        #     NaT
        #     30min
        #     60min
        #
        # Η πρώτη τιμή είναι NaT επειδή η πρώτη observation
        # δεν έχει προηγούμενο timestamp.
        #
        observed_intervals = timestamp_series.diff()

        # -------------------------------------------------------------
        # Στάδιο 4: Εντοπισμός gaps
        # -------------------------------------------------------------
        #
        # Δημιουργούμε boolean mask:
        #
        #     observed_interval > expected_interval
        #
        # Για παράδειγμα σε 30-minute dataset:
        #
        #     30min -> False
        #     60min -> True
        #     90min -> True
        #
        # Δεν χρησιμοποιούμε:
        #
        #     interval != expected_interval
        #
        # επειδή το GapAnalyzer έχει responsibility μόνο για
        # larger-than-expected intervals.
        #
        # Smaller / off-grid intervals αποτελούν temporal
        # ζήτημα validation.
        #
        gap_mask = (
            observed_intervals
            > expected_interval
        )

        # -------------------------------------------------------------
        # Στάδιο 5: Περίπτωση χωρίς gaps
        # -------------------------------------------------------------
        #
        # Αν το boolean mask δεν περιέχει κανένα True,
        # το dataset δεν έχει larger-than-expected intervals.
        #
        # Επιστρέφουμε empty DataFrame με σταθερό schema ώστε
        # ο caller να μπορεί πάντα να γράφει:
        #
        #     gaps["observed_interval"]
        #
        # χωρίς να αλλάζει το public structure του result.
        #
        if not gap_mask.any():
            return pd.DataFrame(
                columns=[
                    "previous_timestamp",
                    "next_timestamp",
                    "observed_interval",
                    "expected_interval",
                    "missing_grid_slot_count",
                    "excess_interval_duration",
                ]
            )

        # -------------------------------------------------------------
        # Στάδιο 6: Προηγούμενα timestamps
        # -------------------------------------------------------------
        #
        # Η shift(1) μετακινεί τη Series κατά μία row.
        #
        # Conceptually:
        #
        # original:
        #
        #     row 0 -> 10:00
        #     row 1 -> 10:30
        #     row 2 -> 11:30
        #
        # shift(1):
        #
        #     row 0 -> NaT
        #     row 1 -> 10:00
        #     row 2 -> 10:30
        #
        # Έτσι στη row του current timestamp t_i έχουμε
        # διαθέσιμο και το προηγούμενο timestamp t_(i-1).
        #
        previous_timestamps = timestamp_series.shift(1)

        # -------------------------------------------------------------
        # Στάδιο 7: Κατασκευή βασικών εγγραφών gaps
        # -------------------------------------------------------------
        #
        # Χρησιμοποιούμε το ίδιο gap_mask πάνω σε:
        #
        # - previous timestamps,
        # - current / next timestamps,
        # - παρατηρούμενα χρονικά διαστήματα.
        #
        # Επειδή όλες οι Series διατηρούν το ίδιο pandas index,
        # οι values παραμένουν σωστά aligned.
        #
        gaps = pd.DataFrame(
            {
                "previous_timestamp": (
                    previous_timestamps.loc[gap_mask]
                ),
                "next_timestamp": (
                    timestamp_series.loc[gap_mask]
                ),
                "observed_interval": (
                    observed_intervals.loc[gap_mask]
                ),
            }
        )

        # -------------------------------------------------------------
        # Στάδιο 8: Αναμενόμενο χρονικό διάστημα
        # -------------------------------------------------------------
        #
        # Αποθηκεύουμε το expected interval και στο result.
        #
        # Παρότι είναι ίδιο για όλες τις rows, αυτό κάνει κάθε
        # gap record self-describing και διευκολύνει:
        #
        # - inspection,
        # - concatenation διαφορετικών analyses,
        # - future reporting,
        # - αποσφαλμάτωση.
        #
        gaps["expected_interval"] = expected_interval

        # -------------------------------------------------------------
        # Στάδιο 9: Πλήθος ελλειπόντων slots του χρονικού πλέγματος
        # -------------------------------------------------------------
        #
        # Για grid-aligned time-series intervals ισχύει:
        #
        #                    observed interval
        # multiple = -------------------------------
        #                    expected interval
        #
        # Παράδειγμα:
        #
        #     observed = 90min
        #     expected = 30min
        #
        #     multiple = 90 / 30 = 3
        #
        # Αυτό σημαίνει ότι από το previous_timestamp μέχρι
        # το next_timestamp υπάρχουν τρία expected temporal steps.
        #
        # Το τελευταίο step καταλήγει στο next_timestamp,
        # δηλαδή σε observation που πράγματι υπάρχει.
        #
        # Επομένως τα intermediate expected grid slots είναι:
        #
        #     multiple - 1
        #
        # δηλαδή:
        #
        #     3 - 1 = 2
        #
        # Σημαντικό:
        # -----------
        # Δεν ονομάζουμε αυτά τα slots "missing observations".
        #
        # Για παράδειγμα, σε ένα FX weekend gap μπορεί να υπάρχουν
        # πολλά theoretical 30-minute grid slots ενώ η αγορά ήταν
        # φυσιολογικά κλειστή και επομένως δεν αναμέναμε πραγματικά
        # market observations σε αυτά τα timestamps.
        #
        interval_multiple = (
            gaps["observed_interval"]
            / expected_interval
        )

        gaps["missing_grid_slot_count"] = (
            interval_multiple
            - 1
        ).astype("int64")

        # -------------------------------------------------------------
        # Στάδιο 10: Υπερβάλλουσα διάρκεια διαστήματος
        # -------------------------------------------------------------
        #
        # Ένα normal temporal transition θα είχε διάρκεια:
        #
        #     expected_interval
        #
        # ενώ το συγκεκριμένο transition έχει:
        #
        #     observed_interval
        #
        # Η διαφορά:
        #
        #     observed_interval - expected_interval
        #
        # μετρά πόσο μεγαλύτερο είναι το transition από το
        # ρυθμισμένη αναμενόμενη χρονική απόσταση.
        #
        # Παράδειγμα:
        #
        #     observed = 90min
        #     expected = 30min
        #
        #     excess = 90min - 30min = 60min
        #
        # Και εδώ χρησιμοποιούμε ουδέτερη temporal ορολογία.
        #
        # Η excess duration δεν συνεπάγεται από μόνη της
        # πραγματικό data loss.
        #
        gaps["excess_interval_duration"] = (
            gaps["observed_interval"]
            - expected_interval
        )

        # -------------------------------------------------------------
        # Στάδιο 11: Καθαρισμός index αποτελέσματος
        # -------------------------------------------------------------
        #
        # Το filtering με gap_mask διατηρεί το original DataFrame
        # index του αποτελέσματος.
        #
        # Για diagnostic result object προτιμούμε νέο συνεχόμενο
        # RangeIndex:
        #
        #     0
        #     1
        #     2
        #     ...
        #
        # Το original row index δεν αποτελεί μέρος της semantic
        # ταυτότητας ενός temporal gap.
        #
        gaps = gaps.reset_index(
            drop=True
        )

        # -------------------------------------------------------------
        # Στάδιο 12: Δομημένο αποτέλεσμα
        # -------------------------------------------------------------
        #
        # Επιστρέφουμε tabular result επειδή ένα dataset μπορεί
        # να περιέχει από μηδέν μέχρι πολλές χιλιάδες gaps.
        #
        # Το DataFrame είναι κατάλληλο για:
        #
        # - notebook inspection,
        # - filtering,
        # - aggregation,
        # - visualization,
        # - μελλοντική ταξινόμηση gaps.
        #
        return gaps


__all__ = [
    "GapAnalyzer",
]
