"""
Εργαλεία φόρτωσης datasets.

Το module είναι υπεύθυνο για τη φόρτωση registered datasets.

Η ροή είναι:

dataset name
    ↓
registry
    ↓
filename
    ↓
PathManager
    ↓
absolute path
    ↓
pandas.read_csv()
    ↓
DataFrame
"""

from __future__ import annotations

import pandas as pd

from src.data.registry import get_dataset_filename
from src.utils import PathManager


def load_dataset(
    dataset_name: str,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """
    Φορτώνει ένα registered dataset ως pandas DataFrame.

    Παράμετροι
    ----------
    dataset_name : str
        Το logical όνομα του dataset.

        Παράδειγμα:
        "ethusd_30m"

    **read_csv_kwargs
        Πρόσθετα keyword arguments για την pandas.read_csv().

    Επιστρέφει
    -------
    pd.DataFrame
        Το dataset φορτωμένο στη RAM.
    """

    # -------------------------------------------------------------
    # 1. Logical name -> filename
    # -------------------------------------------------------------
    #
    # "ethusd_30m"
    #
    # γίνεται:
    #
    # "ethusd_30m.csv"
    filename = get_dataset_filename(dataset_name)

    # -------------------------------------------------------------
    # 2. Δημιουργούμε PathManager
    # -------------------------------------------------------------
    #
    # Το PathManager γνωρίζει πού βρίσκεται το root του project
    # και πώς είναι οργανωμένος ο data/ φάκελος.
    path_manager = PathManager()

    # -------------------------------------------------------------
    # 3. Filename -> absolute raw-data path
    # -------------------------------------------------------------
    #
    # "ethusd_30m.csv"
    #
    # γίνεται περίπου:
    #
    # <project root>/
    # data/raw/ethusd_30m.csv
    path = path_manager.get_data_path(
        filename,
        section="raw",
    )

    # -------------------------------------------------------------
    # 4. CSV -> DataFrame
    # -------------------------------------------------------------
    df = pd.read_csv(
        path,
        **read_csv_kwargs,
    )

    return df


__all__ = [
    "load_dataset",
]