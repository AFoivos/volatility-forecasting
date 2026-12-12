"""
Συντηρητικά εργαλεία ταξινόμησης gaps για market time-series datasets.

Το module αυτό περιέχει τον GapClassifier, ο οποίος είναι υπεύθυνος
για την πρώτη semantic classification των raw temporal gaps που
παράγει ο GapAnalyzer.

Σκοπός
------
Ο GapAnalyzer απαντά:

    "Πού υπάρχουν larger-than-expected temporal intervals;"

Ο GapClassifier απαντά:

    "Με βάση το market context που γνωρίζουμε σήμερα,
    ποια gaps μοιάζουν με expected closures,
    ποια είναι suspicious και ποια παραμένουν unknown;"

Η βασική θέση του module στην architecture είναι:

    DataPipeline
        ↓
    prepared DataFrame
        ↓
    GapAnalyzer
        ↓
    raw gap records
        ↓
    GapClassifier
        ↓
    classified gap records
        ↓
    research / future correction policy

Διαχωρισμός ευθυνών
----------------------
Το GapClassifier κάνει classification.

Δεν κάνει:

- structural validation,
- timestamp normalization,
- chronological sorting,
- duplicate removal,
- gap detection,
- gap measurement,
- gap filling,
- interpolation,
- synthetic candle generation,
- resampling,
- market-data correction,
- feature engineering.

Η διάκριση είναι:

    GapAnalyzer
        ↓
    detection / measurement

    GapClassifier
        ↓
    semantic interpretation

    future correction policy
        ↓
    πιθανή αντιμετώπιση μόνο αφού έχει προηγηθεί classification

Conservative v1 policy
----------------------
Η πρώτη έκδοση είναι σκόπιμα περιορισμένη.

Δεν εισάγουμε ακόμη:

- market-calendar libraries,
- exchange-specific calendars,
- holiday calendars,
- venue metadata,
- DST tables,
- session templates.

Αντίθετα, χρησιμοποιούμε μόνο information που ήδη υπάρχει
στο project:

    asset_class

και temporal information που ήδη υπάρχει στα gap records.

Οι classifications είναι:

    "expected_closure"
        Υπάρχει αρκετά ισχυρό evidence ότι το gap αντιστοιχεί
        σε γνωστή recurring market-closure structure.

    "suspicious"
        Το gap αξίζει data-quality investigation.

        Αυτό ΔΕΝ σημαίνει ότι έχουμε αποδείξει corruption
        ή missing market data.

    "unknown"
        Η current policy δεν έχει αρκετή πληροφορία για
        αξιόπιστη classification.

Η χρήση του "unknown" είναι intentional.

Είναι προτιμότερο να δηλώσουμε ότι δεν γνωρίζουμε ακόμη
την αιτία ενός gap παρά να δημιουργήσουμε fragile ή
λανθασμένο market-specific rule.

Current rules
-------------
Crypto
~~~~~~
Για asset_class == "crypto":

    κάθε detected gap -> "suspicious"

Η v1 policy θεωρεί τα crypto datasets continuous-market data
χωρίς προγραμματισμένο weekly weekend closure.

Αυτό δεν αποτελεί απόδειξη data corruption.

Ένα gap μπορεί να σχετίζεται, για παράδειγμα, με:

- exchange maintenance,
- data-provider outage,
- ingestion problem,
- πραγματικά missing observations.

Για αυτό χρησιμοποιούμε "suspicious" και όχι "missing_data".

FX
~~
Για asset_class == "fx":

1. Friday -> Sunday gaps:

       "expected_closure"

   Η rule αναγνωρίζει το βασικό recurring FX weekend structure.

2. Gap με ακριβώς ένα intermediate temporal grid slot,
   το οποίο δεν έχει ήδη ταξινομηθεί ως Friday -> Sunday:

       "suspicious"

   Παράδειγμα για 30-minute data:

       23:00
       23:30   <- intermediate grid slot
       00:00

3. Όλα τα υπόλοιπα FX gaps:

       "unknown"

   Αυτό κρατά περιπτώσεις όπως holidays, special sessions,
   year-end closures και άλλα market-specific events εκτός
   premature automatic classification.

Άλλα asset classes
~~~~~~~~~~~~~~~~~~
Για asset classes για τα οποία δεν έχουμε ακόμη explicit policy:

    "unknown"

Αυτό είναι ιδιαίτερα σημαντικό για:

- index,
- commodity,

όπου η σωστή classification θα χρειαστεί venue / session /
market-calendar information.

Expected input
--------------
Η κανονική χρήση είναι:

    metadata = get_dataset_metadata("eurusd_30m")

    data = DataPipeline().run("eurusd_30m")

    gaps = GapAnalyzer(
        expected_frequency=metadata.expected_frequency,
    ).analyze(data)

    classifier = GapClassifier(
        asset_class=metadata.asset_class,
    )

    classified_gaps = classifier.classify(gaps)

Expected output
---------------
Το output διατηρεί όλες τις columns του GapAnalyzer και
προσθέτει:

    gap_classification
    classification_reason

Παράδειγμα:

    previous_timestamp
    next_timestamp
    observed_interval
    expected_interval
    missing_grid_slot_count
    excess_interval_duration
    gap_classification
    classification_reason

Important limitation
--------------------
Η classification είναι policy-based diagnostic interpretation.

Δεν αποτελεί ground truth.

Ειδικά σε financial markets, η πραγματική αιτία ενός temporal
gap μπορεί να απαιτεί:

- official exchange calendar,
- broker / venue session specification,
- holiday schedule,
- daylight-saving-time rules,
- data-provider documentation.

Μελλοντικά στάδια
-------------
Μελλοντικά το module μπορεί να επεκταθεί ώστε να χρησιμοποιεί
πλουσιότερο market metadata.

Πιθανή εξέλιξη:

    DatasetMetadata
        ↓
    venue / calendar / session metadata
        ↓
    GapClassifier
        ↓
    calendar-aware classification

Δεν προσθέτουμε αυτά τα abstractions στην v1 πριν υπάρξει
πραγματική ανάγκη από τα datasets του project.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class GapClassifier:
    """
    Ταξινομεί raw gap records με conservative market-aware rules.

    Παράμετροι
    ----------
    asset_class : str
        Η asset class του dataset.

        Παραδείγματα:

            "crypto"
            "fx"
            "index"
            "commodity"

        Η τιμή συνήθως προέρχεται από:

            DatasetMetadata.asset_class

    Εξαιρέσεις
    ------
    ValueError
        Αν το asset_class:

        - δεν είναι string,
        - είναι empty,
        - περιέχει μόνο whitespace.

    Σημειώσεις
    -----
    Το GapClassifier καταναλώνει το output του GapAnalyzer.

    Δηλαδή αναμένει DataFrame με columns όπως:

        previous_timestamp
        next_timestamp
        observed_interval
        expected_interval
        missing_grid_slot_count
        excess_interval_duration

    Δεν επαναλαμβάνει gap detection.

    Δεν αλλάζει το input DataFrame.

    Η method classify() δημιουργεί copy και προσθέτει
    classification columns στο copy.

    Οι classifications είναι diagnostic labels και όχι
    επιβεβαιωμένο market ground truth.
    """

    asset_class: str

    def __post_init__(self) -> None:
        """
        Ελέγχει ότι το classifier configuration είναι έγκυρο.

        Εξαιρέσεις
        ------
        ValueError
            Αν το asset_class δεν είναι non-empty string.

        Σημειώσεις
        -----
        Το validation εδώ αφορά μόνο το configuration του
        GapClassifier.

        Δεν αποτελεί validation των gap records.

        Η διάκριση παραμένει:

            component configuration
                ↓
            __post_init__()

            gap-record integrity
                ↓
            upstream GapAnalyzer / project workflow
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Έλεγχος τύπου asset class
        # -------------------------------------------------------------
        #
        # Το classifier χρειάζεται textual asset-class metadata
        # ώστε να επιλέξει την κατάλληλη conservative policy.
        #
        if not isinstance(self.asset_class, str):
            raise ValueError(
                "asset_class must be a non-empty string."
            )

        # -------------------------------------------------------------
        # Στάδιο 2: Έλεγχος κενής τιμής
        # -------------------------------------------------------------
        #
        # Η strip() αφαιρεί leading / trailing whitespace.
        #
        # Έτσι values όπως:
        #
        #     ""
        #     "   "
        #
        # θεωρούνται invalid configuration.
        #
        if not self.asset_class.strip():
            raise ValueError(
                "asset_class must be a non-empty string."
            )

    def classify(
        self,
        gaps: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Προσθέτει conservative semantic classification στα gap records.

        Παράμετροι
        ----------
        gaps : pd.DataFrame
            Raw gap records, συνήθως output από:

                GapAnalyzer.analyze()

            Η method αναμένει τουλάχιστον τις columns:

                previous_timestamp
                next_timestamp
                missing_grid_slot_count

        Επιστρέφει
        -------
        pd.DataFrame
            Copy του input DataFrame με δύο επιπλέον columns:

            gap_classification
                Μία από τις τιμές:

                    "expected_closure"
                    "suspicious"
                    "unknown"

            classification_reason
                Human-readable explanation της rule που οδήγησε
                στη συγκεκριμένη classification.

        Εξαιρέσεις
        ------
        KeyError
            Αν λείπει required column από το input DataFrame.

            Δεν κάνουμε full schema validation, αλλά αποτυγχάνουμε
            καθαρά αν λείπει information που είναι απαραίτητη για
            τις classification rules.

        Σημειώσεις
        -----
        Η method δεν μεταβάλλει το input DataFrame.

        Η αρχική κατάσταση κάθε gap είναι:

            "unknown"

        και μόνο όταν μία conservative rule ταιριάξει αλλάζουμε
        την classification.

        Αυτή η σειρά είναι intentional:

            unknown by default
                ↓
            explicit evidence
                ↓
            more specific classification

        Είναι ασφαλέστερη από το να θεωρούμε κάθε gap
        automatically suspicious ή expected.
        """

        # -------------------------------------------------------------
        # Στάδιο 1: Πρόσβαση σε απαιτούμενες στήλες
        # -------------------------------------------------------------
        #
        # Δεν υλοποιούμε δεύτερο μεγάλο validator εδώ.
        #
        # Παρ' όλα αυτά, οι παρακάτω columns είναι ουσιαστικά
        # dependencies του classification algorithm.
        #
        # Με explicit access αποκτούμε άμεσα και καθαρά KeyError
        # αν το classifier χρησιμοποιηθεί με incompatible input.
        #
        previous_timestamps = gaps["previous_timestamp"]
        next_timestamps = gaps["next_timestamp"]
        missing_grid_slot_count = gaps[
            "missing_grid_slot_count"
        ]

        # -------------------------------------------------------------
        # Στάδιο 2: Αντιγραφή εισόδου
        # -------------------------------------------------------------
        #
        # Το classification είναι diagnostic enrichment.
        #
        # Δεν θέλουμε να αλλάξουμε accidental το raw gap result
        # που μπορεί να χρησιμοποιείται και αλλού στο notebook
        # ή σε άλλο analytical stage.
        #
        classified = gaps.copy()

        # -------------------------------------------------------------
        # Στάδιο 3: Συντηρητική προεπιλεγμένη ταξινόμηση
        # -------------------------------------------------------------
        #
        # Ξεκινάμε από:
        #
        #     unknown
        #
        # αντί να υποθέσουμε ότι ένα gap είναι expected closure
        # ή πραγματικό data-quality issue.
        #
        classified["gap_classification"] = "unknown"
        classified["classification_reason"] = (
            "No conservative classification rule matched."
        )

        # -------------------------------------------------------------
        # Στάδιο 4: Περίπτωση κενής εισόδου
        # -------------------------------------------------------------
        #
        # Αν ο GapAnalyzer δεν βρήκε gaps, διατηρούμε το schema
        # και επιστρέφουμε άμεσα.
        #
        if classified.empty:
            return classified

        # -------------------------------------------------------------
        # Στάδιο 5: Κανονικοποίηση ρύθμισης asset class
        # -------------------------------------------------------------
        #
        # Η lower() κάνει το policy lookup case-insensitive.
        #
        # Δεν αλλάζουμε το frozen dataclass field.
        # Χρησιμοποιούμε local normalized representation.
        #
        normalized_asset_class = (
            self.asset_class
            .strip()
            .lower()
        )

        # -------------------------------------------------------------
        # Στάδιο 6: Πολιτική crypto
        # -------------------------------------------------------------
        #
        # Στην current v1 policy θεωρούμε τα crypto datasets
        # continuous-market datasets χωρίς scheduled weekly
        # κλείσιμο Σαββατοκύριακου.
        #
        # Επομένως κάθε detected larger-than-expected interval
        # είναι candidate για investigation.
        #
        # Χρησιμοποιούμε "suspicious", όχι "missing_data",
        # επειδή μπορεί να υπάρχει άλλη εξήγηση όπως exchange
        # maintenance ή data-provider interruption.
        #
        if normalized_asset_class == "crypto":
            classified["gap_classification"] = "suspicious"
            classified["classification_reason"] = (
                "Crypto v1 policy treats detected gaps as "
                "suspicious because no scheduled weekly "
                "market closure is assumed."
            )

            return classified

        # -------------------------------------------------------------
        # Στάδιο 7: Πολιτική FX
        # -------------------------------------------------------------
        #
        # Για FX εφαρμόζουμε μόνο δύο conservative rules:
        #
        # 1. Friday -> Sunday
        #       expected_closure
        #
        # 2. exactly one intermediate grid slot
        #       suspicious
        #
        # Όλα τα υπόλοιπα παραμένουν unknown.
        #
        if normalized_asset_class == "fx":

            # ---------------------------------------------------------
            # Στάδιο 7a: Εξαγωγή ημέρας εβδομάδας
            # ---------------------------------------------------------
            #
            # Η pandas .dt.dayofweek χρησιμοποιεί:
            #
            # Monday    = 0
            # Tuesday   = 1
            # Wednesday = 2
            # Thursday  = 3
            # Friday    = 4
            # Saturday  = 5
            # Sunday    = 6
            #
            # Χρησιμοποιούμε numeric weekdays αντί για day_name()
            # επειδή είναι language-independent και κατάλληλα
            # για boolean rules.
            #
            previous_day_of_week = (
                previous_timestamps
                .dt.dayofweek
            )

            next_day_of_week = (
                next_timestamps
                .dt.dayofweek
            )

            # ---------------------------------------------------------
            # Στάδιο 7b: Προφανές κλείσιμο FX Σαββατοκύριακου
            # ---------------------------------------------------------
            #
            # Friday -> Sunday είναι το βασικό recurring weekly
            # FX closure pattern που μπορούμε να αναγνωρίσουμε
            # χωρίς external market calendar.
            #
            # Δεν hard-codeάρουμε συγκεκριμένη duration επειδή
            # UTC session times μπορεί να μεταβάλλονται γύρω από
            # DST transitions ή provider conventions.
            #
            fx_weekend_mask = (
                (previous_day_of_week == 4)
                & (next_day_of_week == 6)
            )

            classified.loc[
                fx_weekend_mask,
                "gap_classification",
            ] = "expected_closure"

            classified.loc[
                fx_weekend_mask,
                "classification_reason",
            ] = (
                "FX Friday-to-Sunday gap matches the "
                "recurring weekly market-closure structure."
            )

            # ---------------------------------------------------------
            # Στάδιο 7c: Ύποπτα gaps ενός slot πλέγματος
            # ---------------------------------------------------------
            #
            # Αν ανάμεσα στα δύο observed endpoints υπάρχει
            # ακριβώς ένα theoretical temporal grid slot:
            #
            #     missing_grid_slot_count == 1
            #
            # τότε έχουμε την μικρότερη δυνατή larger-than-expected
            # discontinuity πάνω στο validated temporal grid.
            #
            # Παράδειγμα 30-minute data:
            #
            #     23:00
            #     23:30   <- intermediate slot
            #     00:00
            #
            # Αν το gap έχει ήδη αναγνωριστεί ως Friday -> Sunday,
            # δεν το κάνουμε override.
            #
            single_grid_slot_mask = (
                missing_grid_slot_count
                == 1
            )

            suspicious_fx_mask = (
                single_grid_slot_mask
                & ~fx_weekend_mask
            )

            classified.loc[
                suspicious_fx_mask,
                "gap_classification",
            ] = "suspicious"

            classified.loc[
                suspicious_fx_mask,
                "classification_reason",
            ] = (
                "FX gap contains exactly one intermediate "
                "temporal grid slot and does not match the "
                "Friday-to-Sunday weekend rule."
            )

            return classified

        # -------------------------------------------------------------
        # Στάδιο 8: Μη υποστηριζόμενες / μη μοντελοποιημένες ακόμη asset classes
        # -------------------------------------------------------------
        #
        # Για asset classes όπως:
        #
        #     index
        #     commodity
        #
        # δεν έχουμε ακόμη αρκετό venue / session / calendar
        # metadata για αξιόπιστη classification.
        #
        # Διατηρούμε λοιπόν το conservative default:
        #
        #     unknown
        #
        classified["classification_reason"] = (
            "No v1 classification policy is defined for "
            f"asset_class={normalized_asset_class!r}."
        )

        return classified


__all__ = [
    "GapClassifier",
]
