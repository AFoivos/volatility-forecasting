"""
Registry και metadata για τα datasets του project.

Σκοπός:
- Να έχουμε ένα κεντρικό σημείο όπου δηλώνουμε ποια datasets υπάρχουν.
- Να μη γράφουμε filenames και dataset-specific πληροφορίες
  διάσπαρτα σε notebooks και modules.
- Να μπορούμε αργότερα να αλλάξουμε filename ή metadata
  χωρίς να αλλάζουμε όλο τον υπόλοιπο κώδικα.
- Να παρέχουμε ένα ενιαίο source of truth για πληροφορίες όπως:
  symbol, asset class, timeframe και expected frequency.

Βασική αρχή
-----------
Το registry περιγράφει:

    "Τι ΕΙΝΑΙ το dataset;"

Δεν περιγράφει:

    "Πώς θέλουμε να το επεξεργαστούμε;"

Δηλαδή εδώ ανήκουν dataset metadata όπως:

- filename
- symbol
- asset class
- timeframe
- expected frequency

ενώ επιλογές όπως:

- validate=True
- normalize_timestamp=True
- clean=True

ανήκουν στο configuration των pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass


# ---------------------------------------------------------------------
# Μεταδεδομένα dataset
# ---------------------------------------------------------------------
#
# Μέχρι τώρα το registry είχε τη μορφή:
#
# logical_name -> filename
#
# Για παράδειγμα:
#
# "ethusd_30m" -> "ethusd_30m.csv"
#
# Καθώς όμως το project μεγαλώνει, χρειαζόμαστε περισσότερες
# πληροφορίες για κάθε dataset.
#
# Για αυτό χρησιμοποιούμε ένα structured metadata object.
#
# Έτσι το registry γίνεται:
#
# logical_name
#     ↓
# DatasetMetadata
#     ├── filename
#     ├── symbol
#     ├── asset_class
#     ├── timeframe
#     └── expected_frequency
#
# Αυτό μας επιτρέπει να έχουμε ένα κεντρικό source of truth
# για τις βασικές ιδιότητες κάθε dataset.


@dataclass(frozen=True)
class DatasetMetadata:
    """
    Περιγράφει τα βασικά metadata ενός registered dataset.

    Παράμετροι
    ----------
    filename : str
        Το πραγματικό filename του dataset.

        Παράδειγμα:
        "ethusd_30m.csv"

    symbol : str
        Το market symbol που αντιπροσωπεύει το dataset.

        Παράδειγμα:
        "ETHUSD"

    asset_class : str
        Η κατηγορία του financial instrument.

        Παραδείγματα:
        "crypto"
        "fx"
        "index"
        "commodity"

    timeframe : str
        Το logical timeframe του dataset.

        Παράδειγμα:
        "30m"

    expected_frequency : str
        Η αναμενόμενη χρονική απόσταση μεταξύ candles,
        σε μορφή που μπορεί να χρησιμοποιηθεί από pandas.

        Παράδειγμα:
        "30min"

    price_basis : {"native", "bid", "ask", "mid"}, default="native"
        Ποια OHLC αναπαράσταση χρησιμοποιεί το DataPipeline. Το "native"
        διατηρεί τις υπάρχουσες open/high/low/close στήλες. Οι υπόλοιπες
        επιλογές αντιγράφουν τις αντίστοιχες prefixed στήλες, χωρίς να
        διαγράφουν το BID/ASK source ή να μεταβάλλουν το raw CSV.

    Σημειώσεις
    -----
    Χρησιμοποιούμε @dataclass επειδή το object αποτελεί
    structured configuration / metadata.

    Το frozen=True σημαίνει ότι τα metadata δεν μπορούν
    να αλλάξουν κανονικά μετά τη δημιουργία του object.

    Αυτό είναι επιθυμητό επειδή το registry λειτουργεί
    ως σταθερό source of truth για το project.
    """

    filename: str
    symbol: str
    asset_class: str
    timeframe: str
    expected_frequency: str
    price_basis: str = "native"


# ---------------------------------------------------------------------
# Registry datasets
# ---------------------------------------------------------------------
#
# Το registry παραμένει dictionary.
#
# Η διαφορά είναι ότι πλέον τα values δεν είναι απλά strings.
#
# Παλιά:
#
# dict[str, str]
#
# Δηλαδή:
#
# logical_name -> filename
#
#
# Τώρα:
#
# dict[str, DatasetMetadata]
#
# Δηλαδή:
#
# logical_name -> DatasetMetadata
#
#
# Για παράδειγμα:
#
# "ethusd_30m"
#       ↓
# DatasetMetadata(
#     filename="ethusd_30m.csv",
#     symbol="ETHUSD",
#     asset_class="crypto",
#     timeframe="30m",
#     expected_frequency="30min",
# )
#
# Ο υπόλοιπος κώδικας συνεχίζει να χρησιμοποιεί
# το logical dataset name:
#
# "ethusd_30m"
#
# και δεν χρειάζεται να γνωρίζει πού βρίσκεται το αρχείο
# ή ποιες metadata πληροφορίες το συνοδεύουν.

DATASET_REGISTRY: dict[str, DatasetMetadata] = {
    # Νέες πηγές H1: παραμένουν χωριστές από τα παλιά 30m datasets.
    # Δεν μπορούμε να ανακατασκευάσουμε πραγματικά 30m candles από H1.
    "eurusd_1h_bid_ask": DatasetMetadata(
        filename="EURUSD_H1_BID_ASK.csv",
        symbol="EURUSD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
        price_basis="bid",
    ),
    "xauusd_1h_bid_ask": DatasetMetadata(
        filename="XAUUSD_H1_BID_ASK.csv",
        symbol="XAUUSD",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
        price_basis="bid",
    ),
    "ethusd_30m": DatasetMetadata(
        filename="ethusd_30m.csv",
        symbol="ETHUSD",
        asset_class="crypto",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "btcusd_1m": DatasetMetadata(
        filename="btcusd_1m.csv",
        symbol="BTCUSD",
        asset_class="crypto",
        timeframe="1m",
        expected_frequency="1min",
    ),

    "brent_30m": DatasetMetadata(
        filename="brent_30m.csv",
        symbol="BRENT",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "eu50_30m": DatasetMetadata(
        filename="eu50_30m.csv",
        symbol="EU50",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "uk100_30m": DatasetMetadata(
        filename="uk100_30m.csv",
        symbol="UK100",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "usoil_30m": DatasetMetadata(
        filename="usoil_30m.csv",
        symbol="USOIL",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "xagusd_30m": DatasetMetadata(
        filename="xagusd_30m.csv",
        symbol="XAGUSD",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "eurusd_30m": DatasetMetadata(
        filename="eurusd_30m.csv",
        symbol="EURUSD",
        asset_class="fx",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "spx500_30m": DatasetMetadata(
        filename="spx500_30m.csv",
        symbol="SPX500",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "us100_30m": DatasetMetadata(
        filename="us100_30m.csv",
        symbol="US100",
        asset_class="index",
        timeframe="30m",
        expected_frequency="30min",
    ),

    "xauusd_30m": DatasetMetadata(
        filename="xauusd_30m.csv",
        symbol="XAUUSD",
        asset_class="commodity",
        timeframe="30m",
        expected_frequency="30min",
    ),
    "audjpy_1h": DatasetMetadata(
        filename="h1/AUDJPY_H1_BID_ASK.csv",
        symbol="AUDJPY",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "audusd_1h": DatasetMetadata(
        filename="h1/AUDUSD_H1_BID_ASK.csv",
        symbol="AUDUSD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "brent_1h": DatasetMetadata(
        filename="h1/BRENT_H1_BID_ASK.csv",
        symbol="BRENT",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "copper_1h": DatasetMetadata(
        filename="h1/COPPER_H1_BID_ASK.csv",
        symbol="COPPER",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "dax40_1h": DatasetMetadata(
        filename="h1/DAX40_H1_BID_ASK.csv",
        symbol="DAX40",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "dxy_1h": DatasetMetadata(
        filename="h1/DXY_H1_BID_ASK.csv",
        symbol="DXY",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "eurostoxx50_1h": DatasetMetadata(
        filename="h1/EUROSTOXX50_H1_BID_ASK.csv",
        symbol="EUROSTOXX50",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "eurusd_1h": DatasetMetadata(
        filename="h1/EURUSD_H1_BID_ASK.csv",
        symbol="EURUSD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "nasdaq100_1h": DatasetMetadata(
        filename="h1/NASDAQ100_H1_BID_ASK.csv",
        symbol="NASDAQ100",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "nikkei225_1h": DatasetMetadata(
        filename="h1/NIKKEI225_H1_BID_ASK.csv",
        symbol="NIKKEI225",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "sp500_1h": DatasetMetadata(
        filename="h1/SP500_H1_BID_ASK.csv",
        symbol="SP500",
        asset_class="index",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "usdcad_1h": DatasetMetadata(
        filename="h1/USDCAD_H1_BID_ASK.csv",
        symbol="USDCAD",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "usdjpy_1h": DatasetMetadata(
        filename="h1/USDJPY_H1_BID_ASK.csv",
        symbol="USDJPY",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "usdnok_1h": DatasetMetadata(
        filename="h1/USDNOK_H1_BID_ASK.csv",
        symbol="USDNOK",
        asset_class="fx",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "vol_1h": DatasetMetadata(
        filename="h1/VOL_H1_BID_ASK.csv",
        symbol="VOL",
        asset_class="unknown",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "wti_1h": DatasetMetadata(
        filename="h1/WTI_H1_BID_ASK.csv",
        symbol="WTI",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "xagusd_1h": DatasetMetadata(
        filename="h1/XAGUSD_H1_BID_ASK.csv",
        symbol="XAGUSD",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
    "xauusd_1h": DatasetMetadata(
        filename="h1/XAUUSD_H1_BID_ASK.csv",
        symbol="XAUUSD",
        asset_class="commodity",
        timeframe="1h",
        expected_frequency="1h",
    ),
}


def get_dataset_metadata(
    dataset_name: str,
) -> DatasetMetadata:
    """
    Επιστρέφει τα metadata ενός registered dataset.

    Παράμετροι
    ----------
    dataset_name : str
        Το logical όνομα του dataset.

        Παράδειγμα:
        "ethusd_30m"

    Επιστρέφει
    -------
    DatasetMetadata
        Το metadata object που περιγράφει το dataset.

    Εξαιρέσεις
    ------
    KeyError
        Αν το dataset_name δεν υπάρχει στο registry.

    Παραδείγματα
    --------
    >>> metadata = get_dataset_metadata("ethusd_30m")

    >>> metadata.filename
    'ethusd_30m.csv'

    >>> metadata.symbol
    'ETHUSD'

    >>> metadata.expected_frequency
    '30min'
    """

    # Ο operator "in" ελέγχει αν ένα key υπάρχει
    # μέσα σε ένα dictionary.
    #
    # Παράδειγμα:
    #
    # "ethusd_30m" in DATASET_REGISTRY
    #
    # επιστρέφει:
    #
    # True
    #
    # Αν το logical name δεν υπάρχει, θέλουμε να σταματήσουμε
    # με καθαρό και ενημερωτικό error message.
    if dataset_name not in DATASET_REGISTRY:

        # .keys()
        # -------
        # Επιστρέφει όλα τα logical dataset names
        # που υπάρχουν στο registry.
        #
        # sorted()
        # --------
        # Τα ταξινομεί αλφαβητικά ώστε το error message
        # να είναι σταθερό και ευανάγνωστο.
        available = sorted(DATASET_REGISTRY.keys())

        raise KeyError(
            f"Unknown dataset: {dataset_name!r}. "
            f"Available datasets: {available}"
        )

        # Αναζήτηση στο dictionary.
    #
    # Σε αντίθεση με την παλιά έκδοση, το αποτέλεσμα
    # δεν είναι πλέον filename string.
    #
    # Είναι DatasetMetadata object.
    return DATASET_REGISTRY[dataset_name]


def get_dataset_filename(
    dataset_name: str,
) -> str:
    """
    Επιστρέφει το πραγματικό filename ενός registered dataset.

    Παράμετροι
    ----------
    dataset_name : str
        Το logical όνομα του dataset.

        Παράδειγμα:
        "ethusd_30m"

    Επιστρέφει
    -------
    str
        Το πραγματικό filename του dataset.

        Παράδειγμα:
        "ethusd_30m.csv"

    Εξαιρέσεις
    ------
    KeyError
        Αν το dataset_name δεν υπάρχει στο registry.

    Παραδείγματα
    --------
    >>> get_dataset_filename("ethusd_30m")
    'ethusd_30m.csv'

    Σημειώσεις
    -----
    Η function διατηρεί το υπάρχον public API του project.

    Αυτό σημαίνει ότι components όπως ο loader μπορούν
    να συνεχίσουν να χρησιμοποιούν:

        get_dataset_filename(dataset_name)

    χωρίς να χρειάζεται να γνωρίζουν ότι το registry
    πλέον αποθηκεύει DatasetMetadata objects.
    """

    # -------------------------------------------------------------
    # 1. Logical name -> metadata
    # -------------------------------------------------------------
    #
    # Το validation του dataset_name γίνεται κεντρικά
    # μέσα στη get_dataset_metadata().
    #
    # Έτσι δεν επαναλαμβάνουμε την ίδια registry lookup
    # και error-handling logic σε πολλές functions.
    metadata = get_dataset_metadata(dataset_name)

    # -------------------------------------------------------------
    # 2. Metadata -> filename
    # -------------------------------------------------------------
    #
    # Παίρνουμε μόνο την πληροφορία που χρειάζεται
    # ο caller αυτής της function.
    #
    # Για τον loader αυτή είναι το πραγματικό filename.
    return metadata.filename


# ---------------------------------------------------------------------
# Δημόσιο API
# ---------------------------------------------------------------------
#
# Το __all__ δηλώνει ποια names θεωρούμε μέρος
# του δημόσιου API του module.
#
# Πλέον εκθέτουμε:
#
# DatasetMetadata
#     Τον τύπο που περιγράφει ένα dataset.
#
# DATASET_REGISTRY
#     Το κεντρικό registry.
#
# get_dataset_metadata()
#     Για components που χρειάζονται dataset-specific metadata.
#
# get_dataset_filename()
#     Για components που χρειάζονται μόνο το filename.
#
__all__ = [
    "DatasetMetadata",
    "DATASET_REGISTRY",
    "get_dataset_metadata",
    "get_dataset_filename",
]
