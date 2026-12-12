"""
Αμετάβλητο καθολικό walk-forward προβλέψεων μεταβλητότητας.

Το module μετατρέπει τα observation-level forecast DataFrames των
ερευνητικών notebooks σε ένα κοινό, αυστηρά επικυρωμένο και
μηχαναγνώσιμο artifact.

Η βασική ροή είναι:

    walk-forward fold outputs
            |
            v
    wide forecast DataFrame
            |
            v
    build_forecast_ledger()
            |
            v
    long-format forecast ledger
            |
            v
    validate_forecast_ledger()
            |
            v
    deterministic CSV artifact

Γιατί χρειάζεται ledger;
-----------------------
Ένα forecasting αποτέλεσμα δεν είναι μόνο μία αριθμητική τιμή. Πρέπει να
γνωρίζουμε:

- σε ποιο asset ανήκει,
- πότε δημιουργήθηκε η πρόβλεψη,
- ποιο ήταν το όριο επανεκτίμησης του μοντέλου,
- πότε ολοκληρώθηκε ο μελλοντικός στόχος,
- ποιο μοντέλο παρήγαγε το forecast,
- ποια ακριβώς specification χρησιμοποιήθηκε,
- τι πραγματοποιήθηκε μετά,
- και ποιο observation-level loss προέκυψε.

Το ledger παγώνει αυτές τις πληροφορίες σε μία γραμμή ανά:

    asset
        x
    specification
        x
    forecast origin
        x
    model

Έτσι τα επόμενα notebooks μπορούν να καταναλώνουν το ίδιο αποδεικτικό
υλικό χωρίς να ξανατρέχουν ή να επανερμηνεύουν σιωπηρά το αρχικό
walk-forward experiment.

Ευθύνες
-------
Το module είναι υπεύθυνο για:

1. Τη μετατροπή ενός wide forecast DataFrame σε σταθερό long schema.
2. Την αυστηρή επικύρωση χρονικής και αριθμητικής ακεραιότητας.
3. Τον επανυπολογισμό observation-level QLIKE κατά την κατασκευή.
4. Την deterministic αποθήκευση CSV χωρίς σιωπηρή αντικατάσταση
   διαφορετικού artifact.
5. Την ασφαλή φόρτωση και συνένωση πολλών ledger artifacts.
6. Τον υπολογισμό SHA-256 fingerprint για traceability.

Ευθύνες που δεν ανήκουν εδώ
---------------------------
Το module σκόπιμα δεν:

- προσαρμόζει HAR ή GARCH models,
- κατασκευάζει walk-forward folds,
- επιλέγει νικητή μοντέλο,
- υπολογίζει trading positions,
- εκτελεί backtest,
- αποφασίζει αν ένα αποτέλεσμα είναι οικονομικά χρήσιμο.

Αυτές οι αποφάσεις ανήκουν στα αντίστοιχα model, research, risk και
backtesting layers.
"""

from __future__ import annotations

import hashlib
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import qlike_loss


FORECAST_LEDGER_COLUMNS: tuple[str, ...] = (
    "asset",
    "specification_id",
    "model",
    "forecast_origin",
    "evaluation_month",
    "refit_cutoff",
    "target_end",
    "horizon",
    "forecast_volatility",
    "realized_volatility",
    "qlike_loss",
)


DEFAULT_VOLATILITY_MODEL_COLUMNS: tuple[str, ...] = (
    "HAR",
    "GARCH_student_t",
    "rolling_48",
    "rolling_240",
    "rolling_960",
)


_WIDE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "evaluation_month",
    "fold_start",
    "target_end_timestamp",
    "realized_raw_volatility",
)


_LEDGER_TIMESTAMP_COLUMNS: tuple[str, ...] = (
    "forecast_origin",
    "refit_cutoff",
    "target_end",
)


def _require_non_empty_string(
    value: str,
    *,
    parameter_name: str,
) -> None:
    """
    Ελέγχει ότι μία συμβολοσειρά ταυτότητας είναι πραγματικά ορισμένη.

    Η κενή συμβολοσειρά δεν είναι χρήσιμο identifier. Επίσης δεν
    αφαιρούμε σιωπηρά whitespace από το αποθηκευμένο identifier, επειδή
    αυτό θα μπορούσε να συγχωνεύσει κατά λάθος δύο διαφορετικές εισόδους.
    """

    if not isinstance(value, str):
        raise TypeError(
            f"Το {parameter_name} πρέπει να είναι συμβολοσειρά."
        )

    if not value.strip():
        raise ValueError(
            f"Το {parameter_name} δεν μπορεί να είναι κενό."
        )


def _is_timezone_aware_datetime_series(
    series: pd.Series,
) -> bool:
    """Επιστρέφει αν μία Series έχει ενιαίο timezone-aware datetime dtype."""

    return isinstance(
        series.dtype,
        pd.DatetimeTZDtype,
    )


def _sorted_ledger(
    ledger: pd.DataFrame,
) -> pd.DataFrame:
    """Επιστρέφει deterministic σειρά γραμμών για σύγκριση και αποθήκευση."""

    return (
        ledger
        .sort_values(
            [
                "asset",
                "specification_id",
                "forecast_origin",
                "model",
            ],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


def build_forecast_ledger(
    forecast_frame: pd.DataFrame,
    *,
    asset: str,
    forecast_horizon: int,
    specification_id: str,
    model_columns: Sequence[str] = DEFAULT_VOLATILITY_MODEL_COLUMNS,
) -> pd.DataFrame:
    """
    Μετατρέπει wide walk-forward forecasts σε long-format ledger.

    Παράμετροι
    ----------
    forecast_frame : pandas.DataFrame
        Observation-level wide DataFrame με timezone-aware
        ``DatetimeIndex``. Κάθε γραμμή αντιστοιχεί σε ένα forecast origin.

        Απαιτούνται οι metadata στήλες:

        ``evaluation_month``
            Το ημερολογιακό walk-forward fold.

        ``fold_start``
            Το αποκλειστικό όριο πληροφορίας για την επανεκτίμηση των
            παραμέτρων. Τα training targets πρέπει να έχουν ολοκληρωθεί
            πριν από αυτό το timestamp.

        ``target_end_timestamp``
            Το timestamp στο οποίο ολοκληρώνεται ο μελλοντικός στόχος.

        ``realized_raw_volatility``
            Η πραγματοποιημένη μεταβλητότητα του μελλοντικού ορίζοντα.

        Επιπλέον πρέπει να υπάρχουν όλες οι στήλες του ``model_columns``.

    asset : str
        Λογικό όνομα του asset, για παράδειγμα ``"EURUSD"``.

    forecast_horizon : int
        Πλήθος έγκυρων παρατηρήσεων του μελλοντικού στόχου.

    specification_id : str
        Σταθερό identifier της παγωμένης ερευνητικής προδιαγραφής.

    model_columns : Sequence[str]
        Ονόματα των forecast στηλών που θα μετατραπούν σε γραμμές ledger.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Επικυρωμένο ledger με τις στήλες του
        ``FORECAST_LEDGER_COLUMNS``.

    Εξαιρέσεις
    ---------
    TypeError
        Αν οι είσοδοι έχουν λανθασμένο τύπο.

    ValueError
        Αν λείπουν στήλες, timestamps ή έγκυρες αριθμητικές τιμές, αν το
        index δεν είναι μοναδικό/χρονολογικό/timezone-aware ή αν κάποιο
        χρονικό συμβόλαιο παραβιάζεται.

    Σημειώσεις
    ----------
    Το QLIKE υπολογίζεται ξανά από το κοινό evaluation API. Δεν
    αντιγράφεται από παλιό aggregate table, επειδή το ledger πρέπει να
    περιέχει observation-level loss που αναπαράγεται από τα δικά του
    realized/forecast πεδία.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Έλεγχος των scalar identifiers
    # -------------------------------------------------------------
    _require_non_empty_string(
        asset,
        parameter_name="asset",
    )

    _require_non_empty_string(
        specification_id,
        parameter_name="specification_id",
    )

    if (
        isinstance(forecast_horizon, bool)
        or not isinstance(forecast_horizon, int)
    ):
        raise TypeError(
            "Το forecast_horizon πρέπει να είναι ακέραιος."
        )

    if forecast_horizon <= 0:
        raise ValueError(
            "Το forecast_horizon πρέπει να είναι θετικό."
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Έλεγχος του wide forecast DataFrame
    # -------------------------------------------------------------
    if not isinstance(forecast_frame, pd.DataFrame):
        raise TypeError(
            "Το forecast_frame πρέπει να είναι pandas DataFrame."
        )

    if forecast_frame.empty:
        raise ValueError(
            "Το forecast_frame δεν μπορεί να είναι κενό."
        )

    if not isinstance(forecast_frame.index, pd.DatetimeIndex):
        raise TypeError(
            "Το forecast_frame πρέπει να έχει DatetimeIndex."
        )

    if forecast_frame.index.tz is None:
        raise ValueError(
            "Το forecast_frame index πρέπει να είναι timezone-aware."
        )

    if not forecast_frame.index.is_unique:
        raise ValueError(
            "Το forecast_frame περιέχει διπλά forecast origins."
        )

    if not forecast_frame.index.is_monotonic_increasing:
        raise ValueError(
            "Το forecast_frame πρέπει να είναι σε χρονολογική σειρά."
        )

    # -------------------------------------------------------------
    # Στάδιο 3: Πάγωμα και έλεγχος του model schema
    # -------------------------------------------------------------
    if isinstance(model_columns, (str, bytes)):
        raise TypeError(
            "Το model_columns πρέπει να είναι ακολουθία ονομάτων στηλών."
        )

    normalized_model_columns = tuple(model_columns)

    if not normalized_model_columns:
        raise ValueError(
            "Το model_columns πρέπει να περιέχει τουλάχιστον ένα μοντέλο."
        )

    if len(set(normalized_model_columns)) != len(normalized_model_columns):
        raise ValueError(
            "Το model_columns περιέχει διπλότυπα ονόματα μοντέλων."
        )

    for model_name in normalized_model_columns:
        _require_non_empty_string(
            model_name,
            parameter_name="όνομα μοντέλου",
        )

    required_columns = (
        *_WIDE_REQUIRED_COLUMNS,
        *normalized_model_columns,
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in forecast_frame.columns
    ]

    if missing_columns:
        raise ValueError(
            "Λείπουν απαιτούμενες στήλες από το forecast_frame: "
            f"{missing_columns}."
        )

    # -------------------------------------------------------------
    # Στάδιο 4: Κανονικοποίηση χρονικών metadata σε UTC
    # -------------------------------------------------------------
    working_frame = forecast_frame.loc[
        :,
        list(required_columns),
    ].copy()

    working_frame.index = working_frame.index.tz_convert("UTC")
    working_frame.index.name = "forecast_origin"

    for timestamp_column in (
        "fold_start",
        "target_end_timestamp",
    ):
        try:
            working_frame[timestamp_column] = pd.to_datetime(
                working_frame[timestamp_column],
                utc=True,
                errors="raise",
            )
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Η στήλη {timestamp_column!r} δεν περιέχει έγκυρα timestamps."
            ) from exc

    if working_frame[
        [
            "evaluation_month",
            "fold_start",
            "target_end_timestamp",
            "realized_raw_volatility",
            *normalized_model_columns,
        ]
    ].isna().any().any():
        raise ValueError(
            "Το forecast_frame περιέχει missing metadata ή forecasts."
        )

    # -------------------------------------------------------------
    # Στάδιο 5: Χρονικά συμβόλαια χωρίς look-ahead
    # -------------------------------------------------------------
    forecast_origins = pd.Series(
        working_frame.index,
        index=working_frame.index,
    )

    if (
        working_frame["fold_start"]
        > forecast_origins
    ).any():
        raise ValueError(
            "Βρέθηκε forecast origin πριν από το fold_start του."
        )

    if (
        working_frame["target_end_timestamp"]
        <= forecast_origins
    ).any():
        raise ValueError(
            "Κάθε target_end_timestamp πρέπει να είναι μετά από το "
            "forecast origin."
        )

    # -------------------------------------------------------------
    # Στάδιο 6: Δημιουργία μίας ledger ενότητας ανά μοντέλο
    # -------------------------------------------------------------
    realized_volatility = working_frame[
        "realized_raw_volatility"
    ].astype(float)

    ledger_parts: list[pd.DataFrame] = []

    for model_name in normalized_model_columns:
        forecast_volatility = working_frame[
            model_name
        ].astype(float)

        observation_losses = qlike_loss(
            realized_volatility=realized_volatility,
            forecast_volatility=forecast_volatility,
        )

        model_ledger = pd.DataFrame(
            {
                "asset": asset,
                "specification_id": specification_id,
                "model": model_name,
                "forecast_origin": working_frame.index,
                "evaluation_month": (
                    working_frame["evaluation_month"].astype(str).to_numpy()
                ),
                "refit_cutoff": working_frame["fold_start"].to_numpy(),
                "target_end": (
                    working_frame["target_end_timestamp"].to_numpy()
                ),
                "horizon": forecast_horizon,
                "forecast_volatility": forecast_volatility.to_numpy(),
                "realized_volatility": realized_volatility.to_numpy(),
                "qlike_loss": observation_losses.to_numpy(),
            }
        )

        # Η κατασκευή DataFrame από timezone-aware Series μέσω to_numpy()
        # μπορεί να διατηρήσει object dtype. Η ρητή μετατροπή σε UTC
        # παγώνει ενιαία σημασιολογία πριν από το validation.
        model_ledger["refit_cutoff"] = pd.to_datetime(
            model_ledger["refit_cutoff"],
            utc=True,
        )
        model_ledger["target_end"] = pd.to_datetime(
            model_ledger["target_end"],
            utc=True,
        )

        ledger_parts.append(model_ledger)

    ledger = _sorted_ledger(
        pd.concat(
            ledger_parts,
            axis=0,
            ignore_index=True,
        )
    )

    validate_forecast_ledger(ledger)

    return ledger


def validate_forecast_ledger(
    ledger: pd.DataFrame,
) -> None:
    """
    Επικυρώνει ολόκληρο το schema και τα συμβόλαια ενός forecast ledger.

    Παράμετροι
    ----------
    ledger : pandas.DataFrame
        Ledger που πρέπει να ακολουθεί ακριβώς το
        ``FORECAST_LEDGER_COLUMNS``.

    Επιστρέφει
    ----------
    None
        Η συνάρτηση δεν τροποποιεί το DataFrame.

    Εξαιρέσεις
    ---------
    TypeError
        Αν το input ή κάποιο βασικό πεδίο έχει ακατάλληλο τύπο.

    ValueError
        Αν παραβιάζεται το schema, η αριθμητική εγκυρότητα, η χρονική
        σειρά, η μοναδικότητα, η κοινή κάλυψη μοντέλων ή η αναπαραγωγή
        του QLIKE.

    Σημειώσεις
    ----------
    Η επικύρωση είναι fail-closed. Δεν αφαιρεί missing γραμμές, δεν
    ταξινομεί σιωπηρά και δεν διορθώνει identifiers. Ένα artifact που δεν
    ικανοποιεί το συμβόλαιο πρέπει να απορρίπτεται πριν χρησιμοποιηθεί σε
    επόμενο research στάδιο.
    """

    # -------------------------------------------------------------
    # Στάδιο 1: Ακριβές δημόσιο schema
    # -------------------------------------------------------------
    if not isinstance(ledger, pd.DataFrame):
        raise TypeError(
            "Το ledger πρέπει να είναι pandas DataFrame."
        )

    if ledger.empty:
        raise ValueError(
            "Το ledger δεν μπορεί να είναι κενό."
        )

    if tuple(ledger.columns) != FORECAST_LEDGER_COLUMNS:
        raise ValueError(
            "Το ledger πρέπει να έχει ακριβώς τις στήλες "
            f"{FORECAST_LEDGER_COLUMNS}."
        )

    if ledger.isna().any().any():
        raise ValueError(
            "Το ledger δεν επιτρέπεται να περιέχει missing τιμές."
        )

    # -------------------------------------------------------------
    # Στάδιο 2: Μη κενά identifiers
    # -------------------------------------------------------------
    for identifier_column in (
        "asset",
        "specification_id",
        "model",
        "evaluation_month",
    ):
        if not pd.api.types.is_string_dtype(
            ledger[identifier_column]
        ):
            raise TypeError(
                f"Η στήλη {identifier_column!r} πρέπει να περιέχει strings."
            )

        if (
            ledger[identifier_column]
            .str.strip()
            .eq("")
            .any()
        ):
            raise ValueError(
                f"Η στήλη {identifier_column!r} περιέχει κενό identifier."
            )

    # -------------------------------------------------------------
    # Στάδιο 3: Timezone-aware χρονικές στήλες
    # -------------------------------------------------------------
    for timestamp_column in _LEDGER_TIMESTAMP_COLUMNS:
        if not _is_timezone_aware_datetime_series(
            ledger[timestamp_column]
        ):
            raise TypeError(
                f"Η στήλη {timestamp_column!r} πρέπει να είναι "
                "timezone-aware datetime Series."
            )

    if (
        ledger["refit_cutoff"]
        > ledger["forecast_origin"]
    ).any():
        raise ValueError(
            "Το refit_cutoff δεν μπορεί να είναι μετά από το forecast_origin."
        )

    if (
        ledger["target_end"]
        <= ledger["forecast_origin"]
    ).any():
        raise ValueError(
            "Το target_end πρέπει να είναι μετά από το forecast_origin."
        )

    # -------------------------------------------------------------
    # Στάδιο 4: Ορίζοντας και αριθμητικές στήλες
    # -------------------------------------------------------------
    horizon_values = ledger["horizon"].to_numpy()

    if not np.issubdtype(horizon_values.dtype, np.integer):
        raise TypeError(
            "Η στήλη 'horizon' πρέπει να περιέχει ακεραίους."
        )

    if (horizon_values <= 0).any():
        raise ValueError(
            "Όλες οι τιμές horizon πρέπει να είναι θετικές."
        )

    numeric_columns = (
        "forecast_volatility",
        "realized_volatility",
        "qlike_loss",
    )

    for numeric_column in numeric_columns:
        try:
            numeric_values = ledger[numeric_column].to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"Η στήλη {numeric_column!r} πρέπει να είναι αριθμητική."
            ) from exc

        if not np.isfinite(numeric_values).all():
            raise ValueError(
                f"Η στήλη {numeric_column!r} περιέχει μη πεπερασμένες τιμές."
            )

    if (
        ledger["forecast_volatility"].to_numpy(dtype=float)
        <= 0
    ).any():
        raise ValueError(
            "Η forecast_volatility πρέπει να είναι αυστηρά θετική."
        )

    if (
        ledger["realized_volatility"].to_numpy(dtype=float)
        < 0
    ).any():
        raise ValueError(
            "Η realized_volatility δεν μπορεί να είναι αρνητική."
        )

    # -------------------------------------------------------------
    # Στάδιο 5: Μοναδικότητα observation-model κλειδιού
    # -------------------------------------------------------------
    key_columns = [
        "asset",
        "specification_id",
        "model",
        "forecast_origin",
    ]

    if ledger.duplicated(
        subset=key_columns,
        keep=False,
    ).any():
        raise ValueError(
            "Το ledger περιέχει διπλότυπο asset/specification/model/origin."
        )

    # -------------------------------------------------------------
    # Στάδιο 6: Ίδια realized metadata για όλα τα μοντέλα ενός origin
    # -------------------------------------------------------------
    origin_group_columns = [
        "asset",
        "specification_id",
        "forecast_origin",
    ]

    shared_origin_columns = [
        "evaluation_month",
        "refit_cutoff",
        "target_end",
        "horizon",
        "realized_volatility",
    ]

    origin_uniqueness = (
        ledger
        .groupby(
            origin_group_columns,
            sort=False,
        )[shared_origin_columns]
        .nunique(dropna=False)
    )

    if (
        origin_uniqueness
        > 1
    ).any().any():
        raise ValueError(
            "Τα μοντέλα του ίδιου forecast origin δεν μοιράζονται "
            "ακριβώς τα ίδια realized metadata."
        )

    # -------------------------------------------------------------
    # Στάδιο 7: Ίδιο model coverage σε κάθε origin ενός experiment
    # -------------------------------------------------------------
    model_coverage = (
        ledger
        .groupby(
            origin_group_columns,
            sort=False,
        )["model"]
        .agg(
            lambda values: tuple(sorted(values))
        )
        .reset_index(name="model_set")
    )

    coverage_variants = (
        model_coverage
        .groupby(
            [
                "asset",
                "specification_id",
            ],
            sort=False,
        )["model_set"]
        .nunique()
    )

    if (coverage_variants != 1).any():
        raise ValueError(
            "Δεν υπάρχει ίδιο model coverage σε όλα τα forecast origins."
        )

    # -------------------------------------------------------------
    # Στάδιο 8: Χρονολογική σειρά μέσα σε κάθε asset/model
    # -------------------------------------------------------------
    for _, model_group in ledger.groupby(
        [
            "asset",
            "specification_id",
            "model",
        ],
        sort=False,
    ):
        if not model_group[
            "forecast_origin"
        ].is_monotonic_increasing:
            raise ValueError(
                "Τα forecast origins πρέπει να είναι χρονολογικά μέσα "
                "σε κάθε asset/specification/model."
            )

    # -------------------------------------------------------------
    # Στάδιο 9: Ανεξάρτητη αναπαραγωγή του observation-level QLIKE
    # -------------------------------------------------------------
    forecast_variance = (
        ledger["forecast_volatility"].to_numpy(dtype=float)
        ** 2
    )

    realized_variance = (
        ledger["realized_volatility"].to_numpy(dtype=float)
        ** 2
    )

    expected_qlike = (
        np.log(forecast_variance)
        + realized_variance / forecast_variance
    )

    if not np.allclose(
        ledger["qlike_loss"].to_numpy(dtype=float),
        expected_qlike,
        rtol=1e-12,
        atol=1e-12,
    ):
        raise ValueError(
            "Το αποθηκευμένο qlike_loss δεν αναπαράγεται από τα "
            "realized/forecast volatility πεδία."
        )


def write_forecast_ledger(
    ledger: pd.DataFrame,
    path: str | Path,
    *,
    allow_overwrite: bool = False,
) -> Path:
    """
    Αποθηκεύει deterministic CSV χωρίς σιωπηρή αλλαγή υπάρχοντος artifact.

    Αν το αρχείο υπάρχει ήδη και το νέο περιεχόμενο είναι byte-for-byte
    ίδιο, η συνάρτηση επιστρέφει επιτυχώς. Αν διαφέρει, αποτυγχάνει εκτός
    αν ο caller δώσει ρητά ``allow_overwrite=True``.

    Η συμπεριφορά αυτή επιτρέπει ασφαλές ``Run All`` όταν το experiment
    είναι αναπαραγώγιμο, αλλά αποτρέπει τη σιωπηρή αντικατάσταση ενός
    παγωμένου research artifact από διαφορετικά αποτελέσματα.
    """

    validate_forecast_ledger(ledger)

    if not isinstance(allow_overwrite, bool):
        raise TypeError(
            "Το allow_overwrite πρέπει να είναι boolean."
        )

    output_path = Path(path)

    if output_path.suffix.lower() != ".csv":
        raise ValueError(
            "Το forecast ledger πρέπει να αποθηκεύεται ως αρχείο .csv."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    normalized_ledger = _sorted_ledger(ledger)

    csv_content = normalized_ledger.to_csv(
        index=False,
        lineterminator="\n",
        float_format="%.17g",
        date_format="%Y-%m-%dT%H:%M:%S%z",
    )

    if output_path.exists():
        existing_content = output_path.read_text(
            encoding="utf-8"
        )

        if existing_content == csv_content:
            return output_path

        if not allow_overwrite:
            raise FileExistsError(
                "Υπάρχει ήδη διαφορετικό forecast ledger στο "
                f"{output_path}. Η αντικατάσταση απαιτεί ρητό "
                "allow_overwrite=True."
            )

    temporary_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_file.write(csv_content)
            temporary_path = Path(temporary_file.name)

        temporary_path.replace(output_path)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return output_path


def read_forecast_ledger(
    path: str | Path,
) -> pd.DataFrame:
    """Φορτώνει CSV ledger, επαναφέρει UTC timestamps και το επικυρώνει."""

    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Δεν βρέθηκε forecast ledger: {input_path}"
        )

    if input_path.suffix.lower() != ".csv":
        raise ValueError(
            "Το forecast ledger πρέπει να είναι αρχείο .csv."
        )

    ledger = pd.read_csv(
        input_path,
        # Το writer αποθηκεύει 17 σημαντικά ψηφία, αρκετά για ακριβές
        # round-trip ενός IEEE-754 float64. Ο προεπιλεγμένος CSV parser
        # μπορεί να επιλέξει γρηγορότερη δεκαδική μετατροπή που αλλάζει
        # τα τελευταία bits ορισμένων τιμών. Αυτό αρκεί για να αποτύχει ο
        # αυστηρός ανεξάρτητος επανυπολογισμός του observation-level QLIKE,
        # παρότι το ίδιο το CSV είναι σωστό.
        #
        # Το ``float_precision="round_trip"`` ζητά από τον C parser να
        # ανακατασκευάσει ακριβώς τα αποθηκευμένα float64 values.
        float_precision="round_trip",
        dtype={
            "asset": "string",
            "specification_id": "string",
            "model": "string",
            "evaluation_month": "string",
        },
    )

    for timestamp_column in _LEDGER_TIMESTAMP_COLUMNS:
        ledger[timestamp_column] = pd.to_datetime(
            ledger[timestamp_column],
            utc=True,
            errors="raise",
        )

    ledger["horizon"] = ledger["horizon"].astype(int)

    # Το pandas StringDtype είναι κατάλληλο για analysis, αλλά το δημόσιο
    # artifact contract χρησιμοποιεί απλές string values. Η astype(str)
    # διατηρεί τις τιμές και κάνει τη συμπεριφορά σταθερή ανά έκδοση pandas.
    for identifier_column in (
        "asset",
        "specification_id",
        "model",
        "evaluation_month",
    ):
        ledger[identifier_column] = ledger[
            identifier_column
        ].astype(str)

    ledger = _sorted_ledger(ledger)

    validate_forecast_ledger(ledger)

    return ledger


def combine_forecast_ledgers(
    ledgers: Sequence[pd.DataFrame],
) -> pd.DataFrame:
    """Συνενώνει πολλά ήδη επικυρωμένα ledgers και ελέγχει το σύνολο."""

    if isinstance(ledgers, (str, bytes)):
        raise TypeError(
            "Το ledgers πρέπει να είναι ακολουθία από DataFrames."
        )

    ledger_list = list(ledgers)

    if not ledger_list:
        raise ValueError(
            "Απαιτείται τουλάχιστον ένα forecast ledger."
        )

    for ledger in ledger_list:
        validate_forecast_ledger(ledger)

    combined = _sorted_ledger(
        pd.concat(
            ledger_list,
            axis=0,
            ignore_index=True,
        )
    )

    validate_forecast_ledger(combined)

    return combined


def compute_forecast_ledger_sha256(
    path: str | Path,
) -> str:
    """Υπολογίζει SHA-256 fingerprint του ακριβούς ledger αρχείου."""

    input_path = Path(path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Δεν βρέθηκε forecast ledger: {input_path}"
        )

    digest = hashlib.sha256()

    with input_path.open("rb") as ledger_file:
        for block in iter(
            lambda: ledger_file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


__all__ = [
    "DEFAULT_VOLATILITY_MODEL_COLUMNS",
    "FORECAST_LEDGER_COLUMNS",
    "build_forecast_ledger",
    "combine_forecast_ledgers",
    "compute_forecast_ledger_sha256",
    "read_forecast_ledger",
    "validate_forecast_ledger",
    "write_forecast_ledger",
]
