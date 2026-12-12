"""
Πολιτική transitions σταθερής συχνότητας για προετοιμασμένα time-series datasets.

Το module αυτό περιέχει το component που αποφασίζει αν ένα
transition μεταξύ δύο διαδοχικών observations μπορεί να
χρησιμοποιηθεί ως valid fixed-frequency transition.

Σκοπός
------
Σε ένα dataset με configured frequency:

    Δt_expected

δεν αρκεί να υπάρχουν δύο διαδοχικές rows στο DataFrame.

Για analytical quantities όπως ένα 30-minute return, θέλουμε
οι δύο prices να απέχουν πράγματι 30 minutes.

Για δύο διαδοχικά timestamps:

    t_(i-1), t_i

ορίζουμε:

    Δt_i = t_i - t_(i-1)

και το transition θεωρείται valid όταν:

    Δt_i = Δt_expected

Παράδειγμα για 30-minute data:

    10:00 -> 10:30
        valid = True

    10:30 -> 11:00
        valid = True

    Friday 21:30 -> Sunday 22:00
        valid = False

Η τελευταία περίπτωση μπορεί να αποτελεί απολύτως φυσιολογικό
market closure, αλλά δεν είναι 30-minute transition.

Αρχιτεκτονική
------------
Η θέση του component στη συνολική ροή είναι:

    DataPipeline
        ↓
    prepared DataFrame
        ↓
    FixedFrequencyTransitionPolicy
        ↓
    boolean transition mask
        ↓
    ReturnCalculator
        ↓
    fixed-frequency returns
        ↓
    stationarity / ACF / volatility

Παράλληλα, το gap-analysis branch παραμένει ξεχωριστό:

    prepared DataFrame
        ↓
    GapAnalyzer
        ↓
    GapClassifier
        ↓
    semantic explanation of gaps

Η διάκριση είναι σημαντική.

Το GapClassifier απαντά:

    "Τι είδους gap φαίνεται να είναι αυτό;"

Η FixedFrequencyTransitionPolicy απαντά:

    "Έχει αυτό το pair observations ακριβώς το configured
    temporal spacing που απαιτεί η fixed-frequency analysis;"

Διαχωρισμός ευθυνών
----------------------
Το module αυτό αναλαμβάνει μόνο transition eligibility με βάση
το temporal spacing.

Δεν κάνει:

- loading,
- structural validation,
- timestamp normalization,
- chronological sorting,
- duplicate removal,
- gap detection,
- gap classification,
- market-calendar interpretation,
- holiday handling,
- price-return calculation,
- interpolation,
- resampling,
- synthetic candle generation,
- feature engineering.

Ειδικά δεν χρησιμοποιεί labels όπως:

    expected_closure
    suspicious
    unknown

για να αποφασίσει το mask.

Για fixed-frequency analysis ο κανόνας είναι απλούστερος:

    observed interval == expected interval
        -> valid

    observed interval != expected interval
        -> invalid

Έτσι ένα expected weekend closure και ένα suspicious one-slot
gap αντιμετωπίζονται διαφορετικά από τον GapClassifier ως προς
την αιτία τους, αλλά και τα δύο αποκλείονται από ένα strict
30-minute return calculation επειδή κανένα δεν είναι πραγματικό
30-minute transition.

Expected input
--------------
Η intended χρήση είναι πάνω σε prepared data:

    metadata = get_dataset_metadata("eurusd_30m")

    data = DataPipeline().run("eurusd_30m")

    policy = FixedFrequencyTransitionPolicy(
        expected_frequency=metadata.expected_frequency,
    )

    valid_transition_mask = policy.build_mask(data)

Το returned Series έχει το ίδιο pandas index με το input
DataFrame.

Αυτό επιτρέπει ασφαλές index-aligned masking:

    returns = prices.pct_change()

    returns = returns.where(
        valid_transition_mask
    )

Mathematical interpretation
---------------------------
Για timestamps:

    t_0, t_1, ..., t_n

υπολογίζουμε:

    Δt_i = t_i - t_(i-1)

Για κάθε row i > 0:

                    { True,  αν Δt_i = Δt_expected
    valid_i    =    {
                    { False, διαφορετικά

Για την πρώτη row:

    valid_0 = False

επειδή δεν υπάρχει προηγούμενο observation t_(-1).

Η πρώτη row πρέπει έτσι κι αλλιώς να έχει NaN return επειδή
δεν υπάρχει προηγούμενη price observation.

Γιατί ισότητα αντί για ταξινόμηση gap;
-------------------------------------------
Η policy δεν προσπαθεί να αποφασίσει αν ένα larger interval
είναι φυσιολογικό ή προβληματικό.

Αυτό είναι responsibility του GapClassifier.

Για παράδειγμα:

    Friday close -> Sunday open

μπορεί να είναι:

    gap_classification = "expected_closure"

αλλά εξακολουθεί να μην είναι:

    30-minute transition

Άρα για strict 30-minute return analysis:

    valid = False

Αντίστοιχα:

    Wednesday 23:00 -> Thursday 00:00

σε 30-minute data μπορεί να είναι:

    gap_classification = "suspicious"

και επίσης:

    valid = False

Η transition policy επομένως βασίζεται στη χρονική διάρκεια,
όχι στη semantic αιτία του gap.

Important limitation
--------------------
Το mask δηλώνει suitability για strict fixed-frequency analysis.

Δεν δηλώνει ότι ένα invalid transition πρέπει να διαγραφεί
από το dataset.

Δεν δηλώνει ότι η price movement ανάμεσα στα endpoints είναι
άχρηστη.

Ένα weekend return, overnight return ή session-jump return
μπορεί να είναι ενδιαφέρον analytical object από μόνο του.

Απλώς δεν πρέπει να αναμειγνύεται μηχανικά με returns που
υποτίθεται ότι έχουν σταθερό horizon.

Μελλοντικά στάδια
-------------
Μελλοντικά μπορούν να προστεθούν διαφορετικές analysis
policies, αν υπάρξει πραγματική ανάγκη.

Παραδείγματα:

- session-aware return policies,
- overnight-return extraction,
- closure-jump returns,
- market-calendar-aware transitions.

Δεν υλοποιούνται τώρα ώστε να παραμείνει η v1 μικρή,
ρητή και εύκολα ελέγξιμη.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class FixedFrequencyTransitionPolicy:
    """
    Δημιουργεί mask για valid fixed-frequency temporal transitions.

    Παράμετροι
    ----------
    expected_frequency : str
        Η configured αναμενόμενη απόσταση μεταξύ δύο
        διαδοχικών observations.

        Η τιμή πρέπει να μπορεί να μετατραπεί μέσω:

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
    Το component προορίζεται να χρησιμοποιείται μετά το
    DataPipeline.

    Αναμένει επομένως ότι η timestamp column:

    - υπάρχει,
    - έχει datetime dtype,
    - δεν περιέχει NaT,
    - είναι chronologically sorted,
    - δεν περιέχει duplicate timestamps,
    - έχει ήδη περάσει temporal validation.

    Δεν επαναλαμβάνουμε τον TemporalValidator.

    Η διάκριση είναι:

        TemporalValidator
            -> dataset temporal validity

        FixedFrequencyTransitionPolicy
            -> analytical transition eligibility

    Το component δεν μεταβάλλει το input DataFrame.
    """

    expected_frequency: str
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        """
        Ελέγχει το configuration της transition policy.

        Εξαιρέσεις
        ------
        ValueError
            Αν το expected_frequency δεν μπορεί να μετατραπεί
            σε pandas Timedelta ή δεν είναι strictly positive.

        Σημειώσεις
        -----
        Το validation εδώ αφορά αποκλειστικά το component
        configuration.

        Δεν αποτελεί validation του input dataset.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Ανάλυση αναμενόμενης συχνότητας
        # -------------------------------------------------------------
        #
        # Η pandas.Timedelta() μετατρέπει textual duration
        # configuration σε object κατάλληλο για temporal arithmetic.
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
        # Στάδιο 2: Απαίτηση θετικής χρονικής απόστασης
        # -------------------------------------------------------------
        #
        # Ένα fixed-frequency transition πρέπει να έχει strictly
        # θετική διάρκεια.
        #
        # Values όπως:
        #
        #     "0min"
        #     "-30min"
        #
        # δεν έχουν νόημα ως expected spacing.
        #
        if expected_interval <= pd.Timedelta(0):
            raise ValueError(
                "expected_frequency must represent "
                "a positive time interval."
            )

    def build_mask(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """
        Δημιουργεί boolean mask για valid fixed-frequency transitions.

        Παράμετροι
        ----------
        df : pd.DataFrame
            Prepared time-series DataFrame.

            Η timestamp column αναμένεται να έχει ήδη
            normalized datetime representation και σωστή
            chronological ordering.

        Επιστρέφει
        -------
        pd.Series
            Boolean Series με το ίδιο index με το input DataFrame.

            Για κάθε row:

                True
                    Το current timestamp απέχει ακριβώς
                    expected_frequency από το previous timestamp.

                False
                    Δεν υπάρχει previous observation ή το observed
                    interval διαφέρει από το expected interval.

            Το returned Series έχει name:

                "valid_fixed_frequency_transition"

        Εξαιρέσεις
        ------
        KeyError
            Αν η configured timestamp_column δεν υπάρχει στο
            DataFrame.

            Το KeyError προκύπτει από το explicit pandas column
            access και δεν μετατρέπεται σε custom exception.

        Σημειώσεις
        -----
        Για:

            Δt_i = t_i - t_(i-1)

        εφαρμόζουμε:

            valid_i = (Δt_i == Δt_expected)

        Η πρώτη row γίνεται False επειδή:

            timestamp.diff()

        επιστρέφει NaT για το πρώτο observation.

        Το mask διατηρεί ακριβώς το original pandas index.

        Αυτό είναι κρίσιμο επειδή η pandas κάνει index alignment
        όταν χρησιμοποιούμε:

            series.where(mask)

        Άρα κάθε boolean value εφαρμόζεται στην αντίστοιχη
        observation και όχι απλώς στην ίδια positional θέση.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Πρόσβαση στα timestamps
        # -------------------------------------------------------------
        #
        # Δεν αντιγράφουμε ολόκληρο το DataFrame επειδή η policy
        # κάνει μόνο read-only temporal calculation.
        #
        timestamp_series = df[
            self.timestamp_column
        ]

        # -------------------------------------------------------------
        # Στάδιο 2: Προσδιορισμός αναμενόμενου διαστήματος
        # -------------------------------------------------------------
        #
        # Το configuration έχει ήδη ελεγχθεί στο __post_init__().
        #
        expected_interval = pd.Timedelta(
            self.expected_frequency
        )

        # -------------------------------------------------------------
        # Στάδιο 3: Υπολογισμός παρατηρούμενων διαστημάτων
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
        #     11:00
        #     12:00
        #
        # γίνεται:
        #
        #     NaT
        #     30min
        #     30min
        #     60min
        #
        observed_intervals = (
            timestamp_series.diff()
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Κανόνας ισότητας σταθερής συχνότητας
        # -------------------------------------------------------------
        #
        # Ένα transition είναι valid μόνο όταν:
        #
        #     observed_interval == expected_interval
        #
        valid_transition_mask = (
            observed_intervals
            == expected_interval
        )

        # -------------------------------------------------------------
        # Στάδιο 5: Ανάθεση ρητού σημασιολογικού ονόματος στη Series
        # -------------------------------------------------------------
        #
        valid_transition_mask.name = (
            "valid_fixed_frequency_transition"
        )

        # -------------------------------------------------------------
        # Στάδιο 6: Επιστροφή μάσκας ευθυγραμμισμένης με το index
        # -------------------------------------------------------------
        #
        # Δεν κάνουμε reset_index(), γιατί θέλουμε pandas
        # label-based alignment με το original DataFrame.
        #
        return valid_transition_mask


__all__ = [
    "FixedFrequencyTransitionPolicy",
]
