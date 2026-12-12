"""Ρητή επιλογή OHLC αναπαράστασης για CSV με BID/ASK στήλες.

Η μετατροπή σχήματος προηγείται του structural validation, επειδή μια
πηγή μπορεί να έχει μόνο bid_open/... και καθόλου canonical OHLC columns.
Δεν διορθώνουμε τιμές: ο DatasetValidator εξετάζει αμέσως μετά την
επιλεγμένη αναπαράσταση. Οι αρχικές στήλες παραμένουν για traceability.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class QuoteOHLCAdapter:
    """Αντιγράφει quote OHLC σε canonical OHLC χωρίς in-place mutation.

    Parameters
    ----------
    price_basis : {"native", "bid", "ask", "mid"}
        Το "native" αφήνει το schema ως έχει. Το "mid" χρησιμοποιεί τις
        ήδη διαθέσιμες mid_* columns, όχι νέο υπολογισμό tick-level mid.
    """

    price_basis: str = "native"

    def __post_init__(self) -> None:
        if self.price_basis not in {"native", "bid", "ask", "mid"}:
            raise ValueError(f"Unsupported price_basis: {self.price_basis!r}")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Επιστρέφει νέο πίνακα με επιλεγμένα open/high/low/close.

        Raises
        ------
        ValueError
            Αν λείπει στήλη της επιλεγμένης quote αναπαράστασης.
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Το input πρέπει να είναι pandas DataFrame.")
        result = df.copy()
        if self.price_basis == "native":
            return result

        columns = ("open", "high", "low", "close")
        required = [f"{self.price_basis}_{column}" for column in columns]
        missing = sorted(set(required) - set(df.columns))
        if missing:
            raise ValueError(f"Missing quote OHLC columns: {missing}")
        # Κάθε canonical στήλη προέρχεται από την ίδια πλευρά τιμολόγησης.
        # Δεν συνδυάζουμε BID open με ASK close.
        for column, source in zip(columns, required):
            result[column] = df[source]
        return result


__all__ = ["QuoteOHLCAdapter"]
