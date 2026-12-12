"""Επιλογή του αποθηκευμένου mid OHLC ως canonical price basis.

Τα H1 CSV διατηρούν τις απλές ``open/high/low/close`` ως bid prices και
παρέχουν ξεχωριστές ``mid_*`` στήλες. Η μετατροπή εδώ αντιγράφει τις
mid τιμές στις canonical OHLC στήλες χωρίς να μεταβάλει το raw frame.

Η αριθμητική και λογική επικύρωση ανήκει στο ``src.data.validation``:
πρώτα ``BidAskMidValidator`` στο raw frame και έπειτα
``DatasetValidator`` στο αποτέλεσμα της μετατροπής.
"""

from __future__ import annotations

import pandas as pd


_OHLC_FIELDS: tuple[str, ...] = ("open", "high", "low", "close")


def select_mid_ohlc(frame: pd.DataFrame) -> pd.DataFrame:
    """Επιστρέφει αντίγραφο με canonical OHLC από τις ``mid_*`` στήλες.

    Parameters
    ----------
    frame : pd.DataFrame
        Dataset με ``mid_open``, ``mid_high``, ``mid_low`` και
        ``mid_close``. Ο caller πρέπει να έχει επικυρώσει τις τιμές.

    Returns
    -------
    pd.DataFrame
        Αντίγραφο όπου οι ``open/high/low/close`` περιέχουν τις
        αντίστοιχες αποθηκευμένες mid τιμές. Οι bid/ask/mid στήλες και
        το index διατηρούνται.

    Raises
    ------
    TypeError
        Αν το input δεν είναι pandas DataFrame.
    ValueError
        Αν είναι κενό ή λείπουν οι τέσσερις mid στήλες.

    Notes
    -----
    Δεν υπολογίζουμε νέο midpoint από bid/ask, δεν καθαρίζουμε rows
    και δεν γεμίζουμε χρονικά κενά.
    """

    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if frame.empty:
        raise ValueError("The quote dataset is empty.")

    mid_columns = tuple(f"mid_{field}" for field in _OHLC_FIELDS)
    missing = sorted(set(mid_columns) - set(frame.columns))

    if missing:
        raise ValueError(f"Missing mid OHLC columns: {missing}.")

    selected = frame.copy()

    for field in _OHLC_FIELDS:
        selected[field] = frame[f"mid_{field}"]

    return selected


__all__ = ["select_mid_ohlc"]
