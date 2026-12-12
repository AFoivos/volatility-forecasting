"""
Προσαρμογή feature calculations σε διαφορετικά timeframes.

Σκοπός
------
Το module επιτρέπει σε ένα feature να υπολογιστεί σε χαμηλότερη
χρονική συχνότητα από τη native συχνότητα του prepared dataset.

Παράδειγμα:

    BTCUSD 1-minute OHLC
        ↓
    FeatureTimeframeAdapter(timeframe=30)
        ↓
    BTCUSD 30-minute OHLC
        ↓
    feature calculation
        ↓
    leakage-safe επιστροφή του feature στο 1-minute timeline

Διαχωρισμός ευθυνών
-------------------
Το component δεν υπολογίζει returns, volatility ή άλλα features.

Αναλαμβάνει μόνο:

- validation της σχέσης source/target frequency,
- κλήση του υπάρχοντος OHLCResampler,
- χρονική ευθυγράμμιση των feature outputs,
- προστασία από look-ahead,
- περιορισμό stale feature values.

Το πραγματικό OHLC aggregation παραμένει αποκλειστική ευθύνη του
``src.data.resampling.OHLCResampler``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

from src.data.resampling import OHLCResampler


FeatureAvailability = Literal[
    "bar_open",
    "bar_close",
]

FeatureTimeframe = int | str | None


@dataclass(frozen=True)
class FeatureTimeframeAdapter:
    """
    Προσαρμόζει prepared OHLC data στη συχνότητα ενός feature.

    Παράμετροι
    ----------
    source_frequency : str
        Η native συχνότητα του source dataset, όπως δηλώνεται στο
        ``DatasetMetadata.expected_frequency``.

    timeframe : int | str | None
        Η requested feature frequency.

        ``None`` σημαίνει ότι διατηρείται η native συχνότητα.

        Ακέραιος σημαίνει λεπτά:

            30 -> "30min"

        String μπορεί να είναι οποιαδήποτε σταθερή pandas-compatible
        συχνότητα ακέραιων λεπτών, όπως ``"30min"`` ή ``"1h"``.

    timestamp_column : str
        Η normalized timezone-aware timestamp column.

    Σημειώσεις
    ----------
    Ρητό timeframe πρέπει να είναι αυστηρά μεγαλύτερο από τη source
    frequency και ακέραιο πολλαπλάσιό της.

    Για native calculation χρησιμοποιείται αποκλειστικά ``None``.
    """

    source_frequency: str
    timeframe: FeatureTimeframe
    timestamp_column: str = "timestamp"

    def __post_init__(self) -> None:
        """Ελέγχει ότι το frequency configuration είναι έγκυρο."""

        source_minutes = self._frequency_to_minutes(
            self.source_frequency,
            parameter_name="source_frequency",
        )

        if self.timeframe is None:
            return

        target_minutes = self._frequency_to_minutes(
            self.timeframe,
            parameter_name="timeframe",
        )

        if target_minutes <= source_minutes:
            raise ValueError(
                "Το feature timeframe πρέπει να είναι αυστηρά μεγαλύτερο "
                "από τη source frequency. Χρησιμοποίησε timeframe=None "
                "για native feature calculation."
            )

        if target_minutes % source_minutes != 0:
            raise ValueError(
                "Το feature timeframe πρέπει να είναι ακέραιο "
                "πολλαπλάσιο της source frequency."
            )

    @property
    def source_minutes(self) -> int:
        """Επιστρέφει τη source συχνότητα σε ακέραια λεπτά."""

        return self._frequency_to_minutes(
            self.source_frequency,
            parameter_name="source_frequency",
        )

    @property
    def effective_minutes(self) -> int:
        """Επιστρέφει τη native ή requested feature συχνότητα."""

        if self.timeframe is None:
            return self.source_minutes

        return self._frequency_to_minutes(
            self.timeframe,
            parameter_name="timeframe",
        )

    @property
    def effective_frequency(self) -> str:
        """Επιστρέφει canonical pandas frequency string."""

        return f"{self.effective_minutes}min"

    @property
    def resampled(self) -> bool:
        """Δηλώνει αν απαιτείται πραγματικό OHLC downsampling."""

        return self.timeframe is not None

    @property
    def resampling_ratio(self) -> int:
        """Επιστρέφει πόσα source candles σχηματίζουν target candle."""

        return self.effective_minutes // self.source_minutes

    def prepare_feature_frame(
        self,
        source_frame: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Επιστρέφει native αντίγραφο ή resampled OHLC feature frame.

        Το source DataFrame δεν μεταβάλλεται. Όταν απαιτείται resampling,
        χρησιμοποιείται αποκλειστικά ο υπάρχων ``OHLCResampler``.
        """

        if not isinstance(source_frame, pd.DataFrame):
            raise TypeError(
                "Το source_frame πρέπει να είναι pandas DataFrame."
            )

        if self.timestamp_column not in source_frame.columns:
            raise ValueError(
                "Το source_frame δεν περιέχει την timestamp column "
                f"{self.timestamp_column!r}."
            )

        if not self.resampled:
            return source_frame.copy()

        return OHLCResampler(
            source_frequency=self.source_frequency,
            target_frequency=self.effective_frequency,
            timestamp_column=self.timestamp_column,
        ).resample(source_frame)

    def align_to_source(
        self,
        source_frame: pd.DataFrame,
        feature_frame: pd.DataFrame,
        *,
        feature_columns: tuple[str, ...],
        availability: FeatureAvailability = "bar_close",
    ) -> pd.DataFrame:
        """
        Ευθυγραμμίζει feature outputs πάνω στο source timeline.

        Το ``bar_close`` είναι η προεπιλογή για calculated features.
        Το ``bar_open`` προορίζεται μόνο για πληροφορία που είναι ήδη
        γνωστή στην αρχή του interval.
        """

        self._validate_alignment_inputs(
            source_frame=source_frame,
            feature_frame=feature_frame,
            feature_columns=feature_columns,
            availability=availability,
        )

        source_data = source_frame.drop(
            columns=list(feature_columns),
            errors="ignore",
        ).copy()
        source_data["_feature_source_order"] = range(
            len(source_data)
        )

        feature_data = feature_frame[
            [
                self.timestamp_column,
                *feature_columns,
            ]
        ].copy()

        target_delta = pd.Timedelta(
            minutes=self.effective_minutes
        )

        if availability == "bar_close":
            feature_data["_feature_available_at"] = (
                feature_data[self.timestamp_column]
                + target_delta
            )
        else:
            feature_data["_feature_available_at"] = feature_data[
                self.timestamp_column
            ]

        # Μία τιμή ισχύει μόνο μέχρι το επόμενο αναμενόμενο update.
        # Έτσι ένα missing target candle δεν κρύβεται με απεριόριστο
        # forward propagation παλαιότερης feature value.
        feature_data["_feature_valid_until"] = (
            feature_data["_feature_available_at"]
            + target_delta
        )

        feature_data = (
            feature_data
            .drop(columns=[self.timestamp_column])
            .sort_values("_feature_available_at")
        )
        source_data = source_data.sort_values(
            self.timestamp_column
        )

        aligned = pd.merge_asof(
            source_data,
            feature_data,
            left_on=self.timestamp_column,
            right_on="_feature_available_at",
            direction="backward",
            allow_exact_matches=True,
        )

        expired_mask = (
            aligned[self.timestamp_column]
            >= aligned["_feature_valid_until"]
        )
        aligned.loc[
            expired_mask,
            list(feature_columns),
        ] = pd.NA

        aligned = (
            aligned
            .sort_values("_feature_source_order")
            .drop(
                columns=[
                    "_feature_source_order",
                    "_feature_available_at",
                    "_feature_valid_until",
                ]
            )
        )
        aligned.index = source_frame.index

        return aligned

    def _validate_alignment_inputs(
        self,
        *,
        source_frame: pd.DataFrame,
        feature_frame: pd.DataFrame,
        feature_columns: tuple[str, ...],
        availability: FeatureAvailability,
    ) -> None:
        """Ελέγχει το συμβόλαιο της χρονικής ευθυγράμμισης."""

        if not isinstance(source_frame, pd.DataFrame):
            raise TypeError(
                "Το source_frame πρέπει να είναι pandas DataFrame."
            )

        if not isinstance(feature_frame, pd.DataFrame):
            raise TypeError(
                "Το feature_frame πρέπει να είναι pandas DataFrame."
            )

        if source_frame.empty or feature_frame.empty:
            raise ValueError(
                "Τα source/feature frames δεν μπορούν να είναι κενά."
            )

        if not feature_columns:
            raise ValueError(
                "Το feature_columns δεν μπορεί να είναι κενό."
            )

        if len(set(feature_columns)) != len(feature_columns):
            raise ValueError(
                "Το feature_columns περιέχει διπλότυπα ονόματα."
            )

        if availability not in {"bar_open", "bar_close"}:
            raise ValueError(
                "Το availability πρέπει να είναι "
                "'bar_open' ή 'bar_close'."
            )

        required_source = {
            self.timestamp_column,
        }
        required_feature = {
            self.timestamp_column,
            *feature_columns,
        }

        missing_source = required_source - set(
            source_frame.columns
        )
        missing_feature = required_feature - set(
            feature_frame.columns
        )

        if missing_source:
            raise ValueError(
                "Λείπουν source columns: "
                f"{sorted(missing_source)}."
            )

        if missing_feature:
            raise ValueError(
                "Λείπουν feature columns: "
                f"{sorted(missing_feature)}."
            )

        for frame_name, frame in (
            ("source_frame", source_frame),
            ("feature_frame", feature_frame),
        ):
            timestamp_series = frame[
                self.timestamp_column
            ]

            if not isinstance(
                timestamp_series.dtype,
                pd.DatetimeTZDtype,
            ):
                raise ValueError(
                    f"Το {frame_name} πρέπει να έχει timezone-aware "
                    "datetime timestamps."
                )

            if timestamp_series.duplicated().any():
                raise ValueError(
                    f"Το {frame_name} περιέχει duplicated timestamps."
                )

    @staticmethod
    def _frequency_to_minutes(
        value: int | str,
        *,
        parameter_name: str,
    ) -> int:
        """Μετατρέπει frequency configuration σε ακέραια λεπτά."""

        if isinstance(value, bool):
            raise TypeError(
                f"Το {parameter_name} δεν μπορεί να είναι boolean."
            )

        if isinstance(value, int):
            if value <= 0:
                raise ValueError(
                    f"Το {parameter_name} πρέπει να είναι θετικό."
                )
            return value

        if not isinstance(value, str):
            raise TypeError(
                f"Το {parameter_name} πρέπει να είναι ακέραιος "
                "ή pandas-compatible string."
            )

        try:
            frequency_delta = pd.Timedelta(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Το {parameter_name}={value!r} δεν είναι έγκυρη "
                "σταθερή χρονική συχνότητα."
            ) from exc

        one_minute = pd.Timedelta(minutes=1)

        if (
            frequency_delta <= pd.Timedelta(0)
            or frequency_delta % one_minute != pd.Timedelta(0)
        ):
            raise ValueError(
                f"Το {parameter_name} πρέπει να είναι θετική "
                "συχνότητα ακέραιων λεπτών."
            )

        return int(
            frequency_delta / one_minute
        )


__all__ = [
    "FeatureAvailability",
    "FeatureTimeframe",
    "FeatureTimeframeAdapter",
]
