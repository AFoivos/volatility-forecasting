"""
Ενορχήστρωση του data pipeline.

Το module αυτό συντονίζει τα διαφορετικά στάδια
προετοιμασίας ενός dataset.

Η class ΔΕΝ υλοποιεί η ίδια:
- loading logic
- structural validation logic
- timestamp normalization logic
- temporal validation logic
- cleaning logic

Αντίθετα, χρησιμοποιεί τα αντίστοιχα components
και καθορίζει τη σειρά με την οποία εκτελούνται.

Η βασική ροή είναι:

dataset name
    ↓
loading
    ↓
structural validation
    ↓
timestamp normalization
    ↓
temporal validation
    ↓
dataset cleaning
    ↓
prepared DataFrame
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from src.data.loader import load_dataset
from src.data.registry import get_dataset_metadata
from src.data.temporal_validation import TemporalValidator
from src.data.timestamps import TimestampNormalizer
from src.data.validation import DatasetValidator
from src.data.cleaning import DatasetCleaner
from src.data.quote_ohlc import QuoteOHLCAdapter


@dataclass(frozen=True)
class DataPipeline:
    """
    High-level pipeline για την προετοιμασία datasets.

    Παράμετροι
    ----------
    validate : bool
        Καθορίζει αν θα εκτελείται structural validation
        μετά τη φόρτωση του dataset.

        Default:
        True

    normalize_timestamp : bool
        Καθορίζει αν θα εκτελείται timestamp normalization
        μετά το structural validation.

        Default:
        True

    validate_temporal : bool
        Καθορίζει αν θα εκτελείται temporal validation
        μετά το timestamp normalization.

        Το temporal validation απαιτεί:

            normalize_timestamp=True

        Default:
        True
    clean : bool
        Καθορίζει αν θα εκτελείται dataset cleaning
        μετά το temporal validation.

        Default:
        True

    cleaner : DatasetCleaner
        Το configured cleaner component που χρησιμοποιείται
        όταν clean=True.

        Default:
        νέο DatasetCleaner με το default configuration.

    Σημειώσεις
    -----
    Χρησιμοποιούμε @dataclass επειδή η class κρατά
    configuration.

    Το frozen=True σημαίνει ότι αυτό το configuration
    δεν αλλάζει μετά τη δημιουργία του object.

    Το pipeline είναι orchestration layer.

    Δεν υλοποιεί το ίδιο τη λογική των διαφορετικών
    processing stages.
    """

    # -------------------------------------------------------------
    # Ρύθμιση pipeline
    # -------------------------------------------------------------
    #
    # Από default θέλουμε:
    #
    # - structural validation
    # - timestamp normalization
    # - temporal validation
    #
    validate: bool = True
    normalize_timestamp: bool = True
    validate_temporal: bool = True
    clean: bool = True
    
    cleaner: DatasetCleaner = field(
        default_factory=DatasetCleaner
    )

    def __post_init__(self) -> None:
        """
        Ελέγχει ότι το pipeline configuration
        είναι εσωτερικά συνεπές.

        Εξαιρέσεις
        ------
        ValueError
            Αν έχει ενεργοποιηθεί temporal validation
            χωρίς timestamp normalization.
        """

        # ---------------------------------------------------------
        # Εξάρτηση χρονικού validation
        # ---------------------------------------------------------
        #
        # Ο TemporalValidator περιμένει η timestamp column
        # να έχει ήδη μετατραπεί σε pandas datetime representation.
        #
        # Επομένως ο συνδυασμός:
        #
        # normalize_timestamp=False
        # validate_temporal=True
        #
        # δεν είναι έγκυρος.
        if self.validate_temporal and not self.normalize_timestamp:
            raise ValueError(
                "Temporal validation requires timestamp normalization. "
                "Set normalize_timestamp=True or validate_temporal=False."
            )
        if self.clean and not self.normalize_timestamp:
            raise ValueError(
                "Dataset cleaning requires timestamp normalization. "
                "Set normalize_timestamp=True or clean=False."
            )

    def run(
        self,
        dataset_name: str,
        **read_csv_kwargs,
    ) -> pd.DataFrame:
        """
        Εκτελεί το data pipeline.

        Παράμετροι
        ----------
        dataset_name : str
            Το logical όνομα του dataset όπως υπάρχει
            στο DATASET_REGISTRY.

            Παράδειγμα:
            "ethusd_30m"

        **read_csv_kwargs
            Επιπλέον keyword arguments τα οποία
            προωθούνται στην pandas.read_csv()
            μέσω της load_dataset().

        Επιστρέφει
        -------
        pd.DataFrame
            Το DataFrame μετά την ολοκλήρωση
            όλων των ενεργών pipeline stages.
        """

        # ---------------------------------------------------------
        # Στάδιο 1: Φόρτωση
        # ---------------------------------------------------------
        #
        # Η load_dataset() αναλαμβάνει:
        #
        # dataset name
        #     ↓
        # registry
        #     ↓
        # filename
        #     ↓
        # path
        #     ↓
        # pd.read_csv()
        #
        df = load_dataset(
            dataset_name,
            **read_csv_kwargs,
        )

        # ---------------------------------------------------------
        # Quote schema -> canonical OHLC
        # ---------------------------------------------------------
        # Το registry επιλέγει ρητά τη βάση τιμών. Η αναπαράσταση αυτή
        # χρειάζεται πριν από τον validator, ιδίως όταν το CSV έχει μόνο
        # bid_* / ask_* columns. Τα native datasets διατηρούν τη ροή τους.
        metadata = get_dataset_metadata(dataset_name)
        if metadata.price_basis != "native":
            df = QuoteOHLCAdapter(metadata.price_basis).transform(df)

        # ---------------------------------------------------------
        # Στάδιο 2: Δομικός έλεγχος
        # ---------------------------------------------------------
        #
        # Αν το configuration έχει:
        #
        # validate=True
        #
        # δημιουργούμε DatasetValidator και εκτελούμε
        # το structural validation pipeline.
        #
        # Σε αυτό το στάδιο ελέγχουμε τη βασική δομή
        # και ακεραιότητα του dataset πριν προχωρήσουμε
        # σε οποιοδήποτε transformation.
        #
        # Ο DatasetValidator ελέγχει μεταξύ άλλων:
        #
        # - ότι το input είναι pandas DataFrame
        # - ότι το dataset δεν είναι κενό
        # - ότι υπάρχουν τα required columns
        # - missing values
        # - OHLC consistency
        # - positive prices
        #
        # Το validation ΔΕΝ μεταβάλλει το DataFrame.
        #
        # Απλώς εντοπίζει προβλήματα και ανάλογα
        # με τη σοβαρότητά τους:
        #
        # - εμφανίζει warning
        # - ή σταματά τη ροή με exception
        #
        if self.validate:

            validator = DatasetValidator()

            validator.validate(df)

        # ---------------------------------------------------------
        # Στάδιο 3: Κανονικοποίηση timestamp
        # ---------------------------------------------------------
        #
        # Αν το configuration έχει:
        #
        # normalize_timestamp=True
        #
        # δημιουργούμε TimestampNormalizer και μετατρέπουμε
        # την timestamp column σε σταθερή pandas datetime
        # αναπαράσταση.
        #
        # Η ροή είναι:
        #
        # raw timestamp values
        #     ↓
        # pd.to_datetime()
        #     ↓
        # Κανονικοποίηση UTC
        #     ↓
        # normalized timestamp column
        #
        # Στην κανονική pipeline ροή, το component αυτό
        # εκτελείται μετά το structural validation.
        #
        # Ο TimestampNormalizer δεν επαναλαμβάνει
        # structural checks και θεωρεί ότι οι βασικές
        # προϋποθέσεις του input έχουν ήδη εξασφαλιστεί
        # από τον caller / pipeline configuration.
        #
        # Δεν αναλαμβάνει:
        #
        # - chronological sorting
        # - duplicate removal
        # - gap detection
        # - frequency validation
        #
        # Η normalize() επιστρέφει νέο DataFrame,
        # επομένως αναθέτουμε ξανά το αποτέλεσμα στο df.
        #
        if self.normalize_timestamp:
            timestamp_normalizer = TimestampNormalizer()
            df = timestamp_normalizer.normalize(df)

        # ---------------------------------------------------------
        # Στάδιο 4: Χρονικός έλεγχος
        # ---------------------------------------------------------
        #
        # Αν το configuration έχει:
        #
        # validate_temporal=True
        #
        # παίρνουμε τα metadata του dataset από το registry.
        #
        # Από αυτά χρειαζόμαστε το:
        #
        # expected_frequency
        #
        # ώστε ο TemporalValidator να γνωρίζει ποια
        # temporal frequency περιμένουμε από το dataset.
        #
        # Παράδειγμα:
        #
        # "ethusd_30m"
        #     ↓
        # DatasetMetadata
        #     ↓
        # expected_frequency="30min"
        #
        # Στη συνέχεια δημιουργούμε TemporalValidator
        # και εκτελούμε τον temporal validation pipeline.
        #
        # Ο TemporalValidator ελέγχει:
        #
        # - datetime representation
        # - timezone / UTC
        # - missing timestamps (NaT)
        # - duplicated timestamps
        # - chronological ordering
        # - expected-frequency grid
        # - temporal gaps
        #
        # Frequency-grid inconsistencies θεωρούνται ERROR.
        #
        # Temporal gaps θεωρούνται WARNING επειδή
        # σε αυτή τη φάση δεν έχουμε ακόμη
        # market-calendar / session-aware logic.
        #
        # Το temporal validation ΔΕΝ μεταβάλλει
        # το DataFrame.
        #
        # Sorting, duplicate removal, gap filling
        # και άλλες διορθώσεις ανήκουν στο cleaning layer.
        #
        if self.validate_temporal:
            metadata = get_dataset_metadata(dataset_name)
            temporal_validator = TemporalValidator(
                expected_frequency=metadata.expected_frequency,
            )
            temporal_validator.validate(df)
            
        # ---------------------------------------------------------
        # Στάδιο 5: Καθαρισμός dataset
        # ---------------------------------------------------------
        #
        # Αν το configuration έχει:
        #
        # clean=True
        #
        # δημιουργούμε DatasetCleaner και εφαρμόζουμε
        # τις ενεργές cleaning policies.
        #
        # Το cleaning εκτελείται αφού προηγηθεί το validation,
        # ώστε πρώτα να γνωρίζουμε ποια data-quality προβλήματα
        # υπάρχουν στο dataset.
        #
        # Η λογική είναι:
        #
        # validation
        #     ↓
        # detection
        #     ↓
        # cleaning
        #     ↓
        # correction
        #
        # Ο DatasetCleaner μπορεί να αναλάβει:
        #
        # - chronological sorting
        # - duplicate timestamp removal
        # - optional removal rows με missing required values
        # - index reset
        #
        # Το cleaner ΔΕΝ αναλαμβάνει:
        #
        # - validation
        # - gap filling
        # - interpolation
        # - synthetic candle generation
        # - resampling
        #
        # Η clean() επιστρέφει νέο DataFrame,
        # επομένως αναθέτουμε ξανά το αποτέλεσμα στο df.
        #
        if self.clean:
            df = self.cleaner.clean(df)

        # ---------------------------------------------------------
        # Μελλοντικά στάδια
        # ---------------------------------------------------------
        #
        # Αργότερα μπορούμε να προσθέσουμε εδώ:
        #
        # if self.resample:
        #     ...
        #
        # if self.transform:
        #     ...

        return df


__all__ = [
    "DataPipeline",
]
