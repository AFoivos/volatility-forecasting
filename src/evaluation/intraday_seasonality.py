"""
Αξιολόγηση σταθερότητας intraday εποχικότητας μεταβλητότητας.

Το feature layer περιέχει ήδη τον
``IntradayVolatilitySeasonalityCalculator``. Εκεί ανήκει η προσαρμογή
ενός training-only profile και η εφαρμογή των παγωμένων factors.

Το παρόν module έχει διαφορετική ευθύνη. Απαντά αν το fitted profile:

- εμφανίζεται ξανά σε μεταγενέστερο evaluation sample,
- διατηρεί παρόμοια κατάταξη ωρών,
- περιορίζει τη διασπορά μεταβλητότητας μετά την adjustment,
- και ποια slots είναι τα πιο έντονα στο training και στο evaluation.

Η διάκριση είναι σκόπιμη:

    src.features
        -> estimation και transformation

    src.evaluation
        -> out-of-sample diagnostics και research evidence

Το module δεν φορτώνει datasets, δεν επιλέγει train/test boundary, δεν
δημιουργεί directional features και δεν κατασκευάζει trading signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.features import IntradaySeasonalityProfile


@dataclass(frozen=True)
class IntradaySeasonalityDiagnostics:
    """
    Αποτελέσματα out-of-sample αξιολόγησης ενός intraday profile.

    Παράμετροι
    ----------
    slot_table : pandas.DataFrame
        Πίνακας ανά intraday slot με training/evaluation volatility,
        factors, observations, ranks και adjusted evaluation volatility.

    pearson_correlation : float
        Pearson correlation μεταξύ training και evaluation slot volatility.

    spearman_correlation : float
        Spearman rank correlation μεταξύ training και evaluation slots.

    training_max_min_ratio : float
        Λόγος μέγιστης προς ελάχιστη training slot volatility.

    evaluation_max_min_ratio : float
        Αντίστοιχος λόγος στο raw evaluation sample.

    adjusted_evaluation_max_min_ratio : float
        Αντίστοιχος λόγος αφού το evaluation return διαιρεθεί με τον
        παγωμένο training factor του slot.

    evaluation_start : pandas.Timestamp
        Inclusive αρχή του evaluation sample.

    evaluation_end : pandas.Timestamp | None
        Exclusive τέλος του evaluation sample ή ``None`` για όλη την
        διαθέσιμη μεταγενέστερη περίοδο.

    evaluation_observations : int
        Συνολικές valid return observations του evaluation sample.

    evaluation_observed_slots : int
        Πλήθος training slots για τα οποία το evaluation sample διαθέτει
        τουλάχιστον δύο valid returns και επομένως έγκυρη sample volatility.

    missing_evaluation_slots : tuple[int, ...]
        Training slot identifiers χωρίς επαρκή evaluation volatility.
        Τα slots διατηρούνται στον ``slot_table`` με missing evaluation
        metrics αντί να αφαιρούνται σιωπηρά.

    slot_coverage_ratio : float
        Λόγος evaluation-observed προς συνολικά training slots.

    Σημειώσεις
    ----------
    Το ``frozen=True`` αποτρέπει την αντικατάσταση των πεδίων του
    diagnostics object. Η εσωτερική pandas DataFrame παραμένει mutable από
    τη φύση της pandas, γι' αυτό τα public selection methods επιστρέφουν
    αντίγραφα.
    """

    slot_table: pd.DataFrame
    pearson_correlation: float
    spearman_correlation: float
    training_max_min_ratio: float
    evaluation_max_min_ratio: float
    adjusted_evaluation_max_min_ratio: float
    evaluation_start: pd.Timestamp
    evaluation_end: pd.Timestamp | None
    evaluation_observations: int
    evaluation_observed_slots: int
    missing_evaluation_slots: tuple[int, ...]
    slot_coverage_ratio: float

    def select_extreme_slots(
        self,
        *,
        top_n: int = 10,
        period: Literal["training", "evaluation"] = "training",
        direction: Literal["highest", "lowest"] = "highest",
    ) -> pd.DataFrame:
        """
        Επιστρέφει τα υψηλότερα ή χαμηλότερα volatility slots.

        Παράμετροι
        ----------
        top_n : int, default=10
            Πλήθος slots που θα επιστραφούν.

        period : {"training", "evaluation"}
            Περίοδος της οποίας η raw slot volatility καθορίζει την
            κατάταξη.

        direction : {"highest", "lowest"}
            Επιλογή των υψηλότερων ή χαμηλότερων slots.

        Επιστρέφει
        ----------
        pandas.DataFrame
            Αμυντικό αντίγραφο του επιλεγμένου υποπίνακα.
        """

        if isinstance(top_n, bool) or not isinstance(top_n, int):
            raise TypeError(
                "Το top_n πρέπει να είναι ακέραιος."
            )

        if top_n <= 0:
            raise ValueError(
                "Το top_n πρέπει να είναι θετικό."
            )

        if period not in {"training", "evaluation"}:
            raise ValueError(
                "Το period πρέπει να είναι 'training' ή 'evaluation'."
            )

        if direction not in {"highest", "lowest"}:
            raise ValueError(
                "Το direction πρέπει να είναι 'highest' ή 'lowest'."
            )

        volatility_column = (
            f"{period}_slot_volatility"
        )
        ascending = direction == "lowest"

        # Ένα training slot μπορεί να μην έχει επαρκείς observations στο
        # evaluation sample. Για evaluation ranking το slot δεν πρέπει να
        # εμφανιστεί τεχνητά στο τέλος σαν να είχε χαμηλή volatility.
        available_slots = self.slot_table.dropna(
            subset=[volatility_column]
        )

        return (
            available_slots
            .sort_values(
                volatility_column,
                ascending=ascending,
                kind="mergesort",
            )
            .head(top_n)
            .copy()
            .reset_index(drop=True)
        )

    def to_summary_record(
        self,
        *,
        asset: str,
    ) -> dict[str, object]:
        """
        Μετατρέπει τα βασικά diagnostics σε μία cross-asset row.

        Παράμετροι
        ----------
        asset : str
            Αναγνωριστικό asset που παρέχεται από τον experiment caller.

        Επιστρέφει
        ----------
        dict[str, object]
            Record κατάλληλο για ``pandas.DataFrame``.
        """

        if not isinstance(asset, str):
            raise TypeError(
                "Το asset πρέπει να είναι συμβολοσειρά."
            )

        if not asset.strip():
            raise ValueError(
                "Το asset δεν μπορεί να είναι κενό."
            )

        return {
            "asset": asset,
            "evaluation_start": self.evaluation_start,
            "evaluation_end": self.evaluation_end,
            "evaluation_observations": self.evaluation_observations,
            "observed_slots": len(self.slot_table),
            "evaluation_observed_slots": self.evaluation_observed_slots,
            "missing_evaluation_slots": self.missing_evaluation_slots,
            "slot_coverage_ratio": self.slot_coverage_ratio,
            "pearson_correlation": self.pearson_correlation,
            "spearman_correlation": self.spearman_correlation,
            "training_max_min_ratio": self.training_max_min_ratio,
            "evaluation_max_min_ratio": self.evaluation_max_min_ratio,
            "adjusted_evaluation_max_min_ratio": (
                self.adjusted_evaluation_max_min_ratio
            ),
        }


@dataclass(frozen=True)
class IntradayVolatilitySeasonalityEvaluator:
    """
    Αξιολογεί fitted intraday volatility profiles out-of-sample.

    Η class είναι stateless. Ο caller παρέχει:

    - prepared return DataFrame,
    - fitted ``IntradaySeasonalityProfile``,
    - explicit evaluation boundary.

    Το profile πρέπει να έχει προσαρμοστεί με ``fit_before`` ίσο με το
    ``evaluation_start``. Αυτό το fail-closed συμβόλαιο αποτρέπει ένα
    profile που είδε evaluation observations από το να παρουσιαστεί ως
    out-of-sample.
    """

    def evaluate(
        self,
        frame: pd.DataFrame,
        *,
        profile: IntradaySeasonalityProfile,
        evaluation_start: str | pd.Timestamp,
        evaluation_end: str | pd.Timestamp | None = None,
        timestamp_column: str = "timestamp",
        return_column: str = "log_return",
    ) -> IntradaySeasonalityDiagnostics:
        """
        Υπολογίζει train/evaluation intraday stability diagnostics.

        Παράμετροι
        ----------
        frame : pandas.DataFrame
            Prepared frame με timezone-aware timestamps και returns.

        profile : IntradaySeasonalityProfile
            Training-only fitted profile από το feature layer.

        evaluation_start : str | pandas.Timestamp
            Inclusive αρχή evaluation. Πρέπει να είναι ίση με το
            exclusive ``profile.fit_before``.

        evaluation_end : str | pandas.Timestamp | None
            Προαιρετικό exclusive τέλος evaluation.

        timestamp_column : str, default="timestamp"
            Όνομα timestamp column.

        return_column : str, default="log_return"
            Όνομα return column.

        Επιστρέφει
        ----------
        IntradaySeasonalityDiagnostics
            Slot table, correlations και dispersion ratios.

        Εξαιρέσεις
        ----------
        TypeError
            Αν οι containers, οι columns ή οι ρυθμίσεις έχουν λάθος τύπο.

        ValueError
            Αν παραβιάζεται το χρονικό συμβόλαιο, το evaluation sample
            είναι ανεπαρκές ή τα volatility estimates δεν είναι έγκυρα.
        """

        # ---------------------------------------------------------
        # Στάδιο 1: Έλεγχος containers και ονομάτων στηλών
        # ---------------------------------------------------------
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(
                "Το frame πρέπει να είναι pandas DataFrame."
            )

        if frame.empty:
            raise ValueError(
                "Το frame δεν μπορεί να είναι κενό."
            )

        if not isinstance(profile, IntradaySeasonalityProfile):
            raise TypeError(
                "Το profile πρέπει να είναι IntradaySeasonalityProfile."
            )

        for value, parameter_name in (
            (timestamp_column, "timestamp_column"),
            (return_column, "return_column"),
        ):
            if not isinstance(value, str):
                raise TypeError(
                    f"Το {parameter_name} πρέπει να είναι συμβολοσειρά."
                )

            if not value.strip():
                raise ValueError(
                    f"Το {parameter_name} δεν μπορεί να είναι κενό."
                )

            if value not in frame.columns:
                raise ValueError(
                    f"Η απαιτούμενη στήλη {value!r} δεν υπάρχει."
                )

        # ---------------------------------------------------------
        # Στάδιο 2: Έλεγχος timestamp και return representation
        # ---------------------------------------------------------
        timestamps = frame[timestamp_column]

        if not isinstance(timestamps.dtype, pd.DatetimeTZDtype):
            raise TypeError(
                f"Η στήλη {timestamp_column!r} πρέπει να είναι "
                "timezone-aware pandas datetime."
            )

        if timestamps.isna().any():
            raise ValueError(
                f"Η στήλη {timestamp_column!r} δεν επιτρέπεται να έχει NaT."
            )

        if not timestamps.is_monotonic_increasing:
            raise ValueError(
                f"Η στήλη {timestamp_column!r} πρέπει να είναι χρονολογική."
            )

        if not timestamps.is_unique:
            raise ValueError(
                f"Η στήλη {timestamp_column!r} πρέπει να είναι μοναδική."
            )

        returns = frame[return_column]

        if not pd.api.types.is_numeric_dtype(returns):
            raise TypeError(
                f"Η στήλη {return_column!r} πρέπει να είναι αριθμητική."
            )

        non_missing_returns = returns.dropna().to_numpy(
            dtype=float,
            copy=False,
        )

        if not np.isfinite(non_missing_returns).all():
            raise ValueError(
                f"Η στήλη {return_column!r} περιέχει μη πεπερασμένες τιμές."
            )

        # ---------------------------------------------------------
        # Στάδιο 3: Ανάλυση και κλείδωμα evaluation boundaries
        # ---------------------------------------------------------
        resolved_start = self._parse_boundary(
            evaluation_start,
            parameter_name="evaluation_start",
        )
        resolved_end = (
            None
            if evaluation_end is None
            else self._parse_boundary(
                evaluation_end,
                parameter_name="evaluation_end",
            )
        )

        if profile.fit_before is None:
            raise ValueError(
                "Το profile πρέπει να έχει explicit fit_before για "
                "out-of-sample αξιολόγηση."
            )

        if profile.fit_before != resolved_start:
            raise ValueError(
                "Το profile.fit_before πρέπει να είναι ακριβώς ίσο με "
                "το evaluation_start."
            )

        if resolved_end is not None and resolved_end <= resolved_start:
            raise ValueError(
                "Το evaluation_end πρέπει να είναι μεταγενέστερο του "
                "evaluation_start."
            )

        # ---------------------------------------------------------
        # Στάδιο 4: Επιλογή evaluation observations
        # ---------------------------------------------------------
        evaluation_mask = timestamps >= resolved_start

        if resolved_end is not None:
            evaluation_mask &= timestamps < resolved_end

        evaluation_frame = (
            frame.loc[
                evaluation_mask,
                [timestamp_column, return_column],
            ]
            .dropna(subset=[return_column])
            .copy()
        )

        if len(evaluation_frame) < 2:
            raise ValueError(
                "Το evaluation sample χρειάζεται τουλάχιστον δύο valid returns."
            )

        # ---------------------------------------------------------
        # Στάδιο 5: Αντιστοίχιση evaluation timestamps σε slots
        # ---------------------------------------------------------
        evaluation_frame["intraday_slot"] = self._build_slots(
            evaluation_frame[timestamp_column],
            slot_minutes=profile.slot_minutes,
        )

        evaluation_statistics = (
            evaluation_frame
            .groupby("intraday_slot", sort=True)[return_column]
            .agg(
                evaluation_observations="size",
                evaluation_slot_volatility=lambda values: values.std(ddof=1),
            )
        )

        # ---------------------------------------------------------
        # Στάδιο 6: Ευθυγράμμιση training και evaluation slots
        # ---------------------------------------------------------
        training_slots = set(profile.slot_volatility.index)
        factor_slots = set(profile.factors.index)
        evaluation_slots = set(evaluation_statistics.index)
        comparable_evaluation_slots = set(
            evaluation_statistics.index[
                evaluation_statistics[
                    "evaluation_slot_volatility"
                ].notna()
            ]
        )

        if training_slots != factor_slots:
            raise ValueError(
                "Τα profile factors και slot volatilities δεν έχουν τα "
                "ίδια slot identifiers."
            )

        new_in_evaluation = sorted(
            evaluation_slots - training_slots
        )

        if new_in_evaluation:
            raise ValueError(
                "Το evaluation sample περιέχει slots χωρίς παγωμένο "
                f"training factor: {new_in_evaluation}."
            )

        missing_in_evaluation = tuple(
            sorted(
                training_slots
                - comparable_evaluation_slots
            )
        )
        evaluation_observed_slots = len(
            comparable_evaluation_slots
        )
        slot_coverage_ratio = (
            evaluation_observed_slots
            / len(training_slots)
        )

        if evaluation_observed_slots < 2:
            raise ValueError(
                "Η σύγκριση χρειάζεται τουλάχιστον δύο training slots "
                "με έγκυρη evaluation volatility."
            )

        slot_table = pd.DataFrame(
            {
                "training_slot_volatility": profile.slot_volatility,
                "training_factor": profile.factors,
            }
        ).join(
            evaluation_statistics,
            how="left",
            validate="one_to_one",
        )
        slot_table["evaluation_observations"] = (
            slot_table["evaluation_observations"]
            .fillna(0)
            .astype(int)
        )

        # ---------------------------------------------------------
        # Στάδιο 7: Evaluation normalization και adjustment
        # ---------------------------------------------------------
        evaluation_overall_volatility = float(
            evaluation_frame[return_column].std(ddof=1)
        )

        if (
            not np.isfinite(evaluation_overall_volatility)
            or evaluation_overall_volatility <= 0.0
        ):
            raise ValueError(
                "Η συνολική evaluation volatility πρέπει να είναι "
                "θετική και πεπερασμένη."
            )

        slot_table["evaluation_factor"] = (
            slot_table["evaluation_slot_volatility"]
            / evaluation_overall_volatility
        )
        slot_table["adjusted_evaluation_slot_volatility"] = (
            slot_table["evaluation_slot_volatility"]
            / slot_table["training_factor"]
        )

        # ---------------------------------------------------------
        # Στάδιο 8: Ανθρώπινη ώρα και ranks
        # ---------------------------------------------------------
        slot_table = slot_table.reset_index()
        slot_table["time"] = slot_table["intraday_slot"].map(
            lambda slot: self._format_slot_time(
                int(slot),
                slot_minutes=profile.slot_minutes,
            )
        )
        slot_table["training_rank"] = (
            slot_table["training_slot_volatility"]
            .rank(method="min", ascending=False)
            .astype(int)
        )
        slot_table["evaluation_rank"] = (
            slot_table["evaluation_slot_volatility"]
            .rank(method="min", ascending=False)
            .astype("Int64")
        )
        slot_table["rank_change"] = (
            slot_table["evaluation_rank"]
            - slot_table["training_rank"]
        ).astype("Int64")

        slot_table = slot_table[
            [
                "intraday_slot",
                "time",
                "evaluation_observations",
                "training_slot_volatility",
                "evaluation_slot_volatility",
                "training_factor",
                "evaluation_factor",
                "adjusted_evaluation_slot_volatility",
                "training_rank",
                "evaluation_rank",
                "rank_change",
            ]
        ].sort_values("intraday_slot").reset_index(drop=True)

        # ---------------------------------------------------------
        # Στάδιο 9: Cross-slot stability diagnostics
        # ---------------------------------------------------------
        comparable_slot_table = slot_table.dropna(
            subset=["evaluation_slot_volatility"]
        )
        comparable_training_volatility = comparable_slot_table[
            "training_slot_volatility"
        ]
        evaluation_volatility = comparable_slot_table[
            "evaluation_slot_volatility"
        ]

        pearson_correlation = float(
            comparable_training_volatility.corr(evaluation_volatility)
        )
        spearman_correlation = float(
            comparable_training_volatility.rank(method="average").corr(
                evaluation_volatility.rank(method="average")
            )
        )

        if not np.isfinite(
            [pearson_correlation, spearman_correlation]
        ).all():
            raise ValueError(
                "Οι train/evaluation correlations δεν μπορούν να "
                "εκτιμηθούν ως πεπερασμένες τιμές."
            )

        training_ratio = self._max_min_ratio(
            slot_table["training_slot_volatility"]
        )
        evaluation_ratio = self._max_min_ratio(evaluation_volatility)
        adjusted_evaluation_ratio = self._max_min_ratio(
            comparable_slot_table[
                "adjusted_evaluation_slot_volatility"
            ]
        )

        return IntradaySeasonalityDiagnostics(
            slot_table=slot_table.copy(),
            pearson_correlation=pearson_correlation,
            spearman_correlation=spearman_correlation,
            training_max_min_ratio=training_ratio,
            evaluation_max_min_ratio=evaluation_ratio,
            adjusted_evaluation_max_min_ratio=(
                adjusted_evaluation_ratio
            ),
            evaluation_start=resolved_start,
            evaluation_end=resolved_end,
            evaluation_observations=len(evaluation_frame),
            evaluation_observed_slots=evaluation_observed_slots,
            missing_evaluation_slots=missing_in_evaluation,
            slot_coverage_ratio=slot_coverage_ratio,
        )

    @staticmethod
    def _parse_boundary(
        value: str | pd.Timestamp,
        *,
        parameter_name: str,
    ) -> pd.Timestamp:
        """Μετατρέπει και ελέγχει ένα explicit χρονικό boundary."""

        if not isinstance(value, (str, pd.Timestamp)):
            raise TypeError(
                f"Το {parameter_name} πρέπει να είναι str ή pandas Timestamp."
            )

        try:
            parsed = pd.Timestamp(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Το {parameter_name} δεν μπορεί να μετατραπεί σε timestamp."
            ) from exc

        if parsed.tzinfo is None:
            raise ValueError(
                f"Το {parameter_name} πρέπει να είναι timezone-aware."
            )

        return parsed

    @staticmethod
    def _build_slots(
        timestamps: pd.Series,
        *,
        slot_minutes: int,
    ) -> pd.Series:
        """Μετατρέπει timezone-aware timestamps σε intraday slot ids."""

        minutes_since_midnight = (
            timestamps.dt.hour * 60
            + timestamps.dt.minute
        )
        aligned = (
            (minutes_since_midnight % slot_minutes == 0)
            & (timestamps.dt.second == 0)
            & (timestamps.dt.microsecond == 0)
        )

        if not aligned.all():
            examples = timestamps.loc[~aligned].head(5).tolist()
            raise ValueError(
                "Κάποια timestamps δεν ευθυγραμμίζονται με το "
                f"{slot_minutes}-minute grid: {examples}."
            )

        return (
            minutes_since_midnight
            // slot_minutes
        ).astype(int)

    @staticmethod
    def _format_slot_time(
        slot: int,
        *,
        slot_minutes: int,
    ) -> str:
        """Μετατρέπει slot id σε αναγνώσιμη ώρα ``HH:MM``."""

        total_minutes = slot * slot_minutes
        hours, minutes = divmod(total_minutes, 60)
        return f"{hours:02d}:{minutes:02d}"

    @staticmethod
    def _max_min_ratio(values: pd.Series) -> float:
        """Υπολογίζει ασφαλώς τον λόγο μέγιστης προς ελάχιστη τιμή."""

        minimum = float(values.min())
        maximum = float(values.max())

        if (
            not np.isfinite([minimum, maximum]).all()
            or minimum <= 0.0
        ):
            raise ValueError(
                "Ο max/min ratio απαιτεί θετικές πεπερασμένες τιμές."
            )

        return maximum / minimum


__all__ = [
    "IntradaySeasonalityDiagnostics",
    "IntradayVolatilitySeasonalityEvaluator",
]
