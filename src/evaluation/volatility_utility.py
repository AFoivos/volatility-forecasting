"""
Αξιολόγηση calibration και χρησιμότητας forecast μεταβλητότητας.

Το module απαντά σε μία ερώτηση διαφορετική από το συνηθισμένο model
ranking:

    Είναι το forecast μεταβλητότητας αρκετά καλά βαθμονομημένο ώστε
    να χρησιμοποιηθεί ως είσοδος διαχείρισης κινδύνου;

Η ανάλυση παραμένει πριν από το strategy/backtesting layer. Δεν
δημιουργεί κατεύθυνση αγοράς ή πώλησης και δεν υπολογίζει PnL.

Χρησιμοποιεί δύο συμπληρωματικές οπτικές:

1. Calibration ανά ποσοστημοριακή κατηγορία forecast.
2. Κανονικοποιημένη απόκλιση πραγματοποιημένου κινδύνου από τον στόχο.

Κανονικοποιημένος κίνδυνος
--------------------------
Αν μία θέση κλιμακωνόταν αντιστρόφως ανάλογα με το forecast:

    exposure_t
        =
    target_volatility / forecast_volatility_t

τότε η πραγματοποιημένη μεταβλητότητα της κλιμακωμένης έκθεσης θα ήταν:

    scaled_realized_t
        =
    target_volatility
        *
    realized_volatility_t / forecast_volatility_t

Διαιρώντας με τον αυθαίρετο στόχο παίρνουμε:

    normalized_realized_risk_t
        =
    realized_volatility_t / forecast_volatility_t

Η ιδανική τιμή είναι 1. Επομένως η απόλυτη απόκλιση:

    abs(normalized_realized_risk_t - 1)

είναι model-agnostic loss για την αξιολόγηση risk targeting χωρίς να
χρειάζεται να επιλέξουμε ακόμη συγκεκριμένο κεφάλαιο, μόχλευση ή
directional signal.

Περιορισμός ερμηνείας
---------------------
Η καλή επίδοση εδώ δεν αποδεικνύει κερδοφόρα στρατηγική. Δείχνει μόνο ότι
το forecast είναι υποψήφια χρήσιμη είσοδος position sizing. Πριν από live
ή backtest χρήση θα χρειαστούν ρητοί κανόνες εκτέλεσης, όρια μόχλευσης,
turnover και κόστη συναλλαγών.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.evaluation.forecast_ledger import validate_forecast_ledger
from src.evaluation.statistics import compare_paired_losses_hac


def _validate_positive_integer(
    value: int,
    *,
    parameter_name: str,
) -> None:
    """Ελέγχει έναν θετικό ακέραιο, απορρίπτοντας ρητά boolean τιμές."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"Το {parameter_name} πρέπει να είναι ακέραιος."
        )

    if value <= 0:
        raise ValueError(
            f"Το {parameter_name} πρέπει να είναι θετικό."
        )


def _validate_ratio_threshold(
    value: float,
    *,
    parameter_name: str,
    lower_bound: float,
) -> None:
    """Ελέγχει πεπερασμένο ratio threshold πάνω από καθορισμένο όριο."""

    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise TypeError(
            f"Το {parameter_name} πρέπει να είναι αριθμός."
        )

    if not np.isfinite(float(value)):
        raise ValueError(
            f"Το {parameter_name} πρέπει να είναι πεπερασμένο."
        )

    if float(value) <= lower_bound:
        raise ValueError(
            f"Το {parameter_name} πρέπει να είναι μεγαλύτερο από "
            f"{lower_bound}."
        )


def summarize_calibration_by_quantile(
    ledger: pd.DataFrame,
    *,
    n_bins: int = 5,
) -> pd.DataFrame:
    """
    Συνοψίζει forecast και realized volatility ανά quantile κατηγορία.

    Παράμετροι
    ----------
    ledger : pandas.DataFrame
        Επικυρωμένο long-format forecast ledger.

    n_bins : int, default=5
        Πλήθος κατηγοριών ίσου περίπου μεγέθους μέσα σε κάθε
        asset/specification/model.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Μία γραμμή ανά asset, specification, model και forecast bin με:

        - πλήθος παρατηρήσεων,
        - ελάχιστο/μέγιστο/μέσο forecast,
        - μέση και διάμεση πραγματοποιημένη μεταβλητότητα,
        - λόγο μέσης πραγματοποιημένης προς μέση προβλεπόμενη.

    Σημειώσεις
    ----------
    Χρησιμοποιείται πρώτα ``rank(method="first")`` και μετά ``qcut``.
    Έτσι ακόμη και όταν πολλές forecast τιμές είναι ίδιες, οι κατηγορίες
    παραμένουν καθορισμένες χωρίς σιωπηρή μείωση του ζητούμενου πλήθους.

    Η κατανομή σε bins γίνεται ξεχωριστά ανά asset και model. Δεν
    συγκρίνουμε άμεσα το απόλυτο επίπεδο μεταβλητότητας διαφορετικών
    αγορών.
    """

    validate_forecast_ledger(ledger)
    _validate_positive_integer(
        n_bins,
        parameter_name="n_bins",
    )

    if n_bins < 2:
        raise ValueError(
            "Το n_bins πρέπει να είναι τουλάχιστον 2."
        )

    group_columns = [
        "asset",
        "specification_id",
        "model",
    ]

    summary_parts: list[pd.DataFrame] = []

    for group_key, group in ledger.groupby(
        group_columns,
        sort=True,
    ):
        ordered_group = group.sort_values(
            "forecast_origin"
        ).copy()

        if len(ordered_group) < n_bins:
            raise ValueError(
                "Δεν υπάρχουν αρκετές παρατηρήσεις για "
                f"{n_bins} calibration bins στο group {group_key}."
            )

        forecast_ranks = ordered_group[
            "forecast_volatility"
        ].rank(
            method="first"
        )

        ordered_group["forecast_bin"] = (
            pd.qcut(
                forecast_ranks,
                q=n_bins,
                labels=False,
            )
            .astype(int)
            + 1
        )

        group_summary = (
            ordered_group
            .groupby(
                "forecast_bin",
                sort=True,
                observed=True,
            )
            .agg(
                observations=(
                    "forecast_origin",
                    "size",
                ),
                minimum_forecast=(
                    "forecast_volatility",
                    "min",
                ),
                mean_forecast=(
                    "forecast_volatility",
                    "mean",
                ),
                maximum_forecast=(
                    "forecast_volatility",
                    "max",
                ),
                mean_realized=(
                    "realized_volatility",
                    "mean",
                ),
                median_realized=(
                    "realized_volatility",
                    "median",
                ),
            )
            .reset_index()
        )

        group_summary["realized_to_forecast"] = (
            group_summary["mean_realized"]
            / group_summary["mean_forecast"]
        )

        asset, specification_id, model = group_key

        group_summary.insert(
            0,
            "model",
            model,
        )
        group_summary.insert(
            0,
            "specification_id",
            specification_id,
        )
        group_summary.insert(
            0,
            "asset",
            asset,
        )

        summary_parts.append(group_summary)

    return (
        pd.concat(
            summary_parts,
            axis=0,
            ignore_index=True,
        )
        .sort_values(
            [
                "asset",
                "specification_id",
                "model",
                "forecast_bin",
            ],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )


def assess_calibration_monotonicity(
    calibration_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Ελέγχει αν υψηλότερα forecast bins αντιστοιχούν σε υψηλότερο realized.

    Η συνάρτηση δεν εκτελεί hypothesis test. Παράγει ένα περιγραφικό gate:

    - ``mean_realized_monotonic`` για τους μέσους,
    - ``median_realized_monotonic`` για τις διαμέσους,
    - Spearman συσχέτιση μεταξύ σειράς bin και realized σύνοψης.

    Η ταυτόχρονη χρήση μέσου και διαμέσου μειώνει τον κίνδυνο ένα μικρό
    πλήθος ακραίων παρατηρήσεων να δημιουργήσει τεχνητή μονοτονία.
    """

    if not isinstance(calibration_summary, pd.DataFrame):
        raise TypeError(
            "Το calibration_summary πρέπει να είναι pandas DataFrame."
        )

    required_columns = {
        "asset",
        "specification_id",
        "model",
        "forecast_bin",
        "mean_realized",
        "median_realized",
    }

    missing_columns = required_columns.difference(
        calibration_summary.columns
    )

    if missing_columns:
        raise ValueError(
            "Λείπουν στήλες από το calibration_summary: "
            f"{sorted(missing_columns)}."
        )

    if calibration_summary.empty:
        raise ValueError(
            "Το calibration_summary δεν μπορεί να είναι κενό."
        )

    result_rows: list[dict[str, object]] = []

    for group_key, group in calibration_summary.groupby(
        [
            "asset",
            "specification_id",
            "model",
        ],
        sort=True,
    ):
        ordered_group = group.sort_values(
            "forecast_bin"
        )

        if ordered_group["forecast_bin"].duplicated().any():
            raise ValueError(
                f"Υπάρχουν διπλότυπα forecast bins στο group {group_key}."
            )

        mean_realized = ordered_group[
            "mean_realized"
        ]
        median_realized = ordered_group[
            "median_realized"
        ]

        asset, specification_id, model = group_key

        result_rows.append(
            {
                "asset": asset,
                "specification_id": specification_id,
                "model": model,
                "bins": len(ordered_group),
                "mean_realized_monotonic": bool(
                    mean_realized.is_monotonic_increasing
                ),
                "median_realized_monotonic": bool(
                    median_realized.is_monotonic_increasing
                ),
                "mean_bin_spearman": float(
                    ordered_group["forecast_bin"].corr(
                        mean_realized,
                        method="spearman",
                    )
                ),
                "median_bin_spearman": float(
                    ordered_group["forecast_bin"].corr(
                        median_realized,
                        method="spearman",
                    )
                ),
            }
        )

    return pd.DataFrame(result_rows)


def evaluate_non_overlapping_risk_targeting(
    ledger: pd.DataFrame,
    *,
    decision_stride: int,
    breach_ratio: float = 1.25,
    severe_breach_ratio: float = 1.50,
) -> pd.DataFrame:
    """
    Αξιολογεί όλες τις μη επικαλυπτόμενες φάσεις risk targeting.

    Παράμετροι
    ----------
    ledger : pandas.DataFrame
        Επικυρωμένο forecast ledger.

    decision_stride : int
        Απόσταση forecast origins μεταξύ δύο διαδοχικών αποφάσεων της
        ίδιας φάσης. Για horizon 48 χρησιμοποιούμε ``decision_stride=48``.

    breach_ratio : float, default=1.25
        Όριο μέτριας υποεκτίμησης κινδύνου. Τιμή 1.25 σημαίνει ότι ο
        πραγματοποιημένος κίνδυνος ήταν πάνω από 125% του forecast.

    severe_breach_ratio : float, default=1.50
        Όριο σοβαρής υποεκτίμησης κινδύνου.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Μία γραμμή ανά asset/specification/model/phase.

    Σημειώσεις
    ----------
    Για horizon ``H`` υπάρχουν ``H`` δυνατές μη επικαλυπτόμενες φάσεις:

        phase 0: 0, H, 2H, ...
        phase 1: 1, H+1, 2H+1, ...
        ...

    Η χρήση όλων των φάσεων αποφεύγει να στηρίξουμε το συμπέρασμα σε μία
    αυθαίρετη αρχική θέση.

    Το ``mean_absolute_log_forecast_change`` είναι proxy αστάθειας του
    position sizing. Δεν είναι turnover σε χρηματικές μονάδες και δεν
    περιλαμβάνει κόστος συναλλαγών.
    """

    validate_forecast_ledger(ledger)
    _validate_positive_integer(
        decision_stride,
        parameter_name="decision_stride",
    )
    _validate_ratio_threshold(
        breach_ratio,
        parameter_name="breach_ratio",
        lower_bound=1.0,
    )
    _validate_ratio_threshold(
        severe_breach_ratio,
        parameter_name="severe_breach_ratio",
        lower_bound=float(breach_ratio),
    )

    # -------------------------------------------------------------
    # Στάδιο 1: Το stride πρέπει να συμφωνεί με τον παγωμένο ορίζοντα
    # -------------------------------------------------------------
    #
    # Η ονομασία «μη επικαλυπτόμενες φάσεις» είναι έγκυρη μόνο όταν η
    # απόσταση των origins ισούται με το μήκος του μελλοντικού στόχου.
    # Διαφορετικά θα παρουσιάζαμε λανθασμένα μία επικαλυπτόμενη ή υπερβολικά
    # αραιή ανάλυση ως ακριβή phase decomposition.
    #
    ledger_horizons = set(
        ledger["horizon"].astype(int)
    )

    if ledger_horizons != {decision_stride}:
        raise ValueError(
            "Το decision_stride πρέπει να ισούται με τον μοναδικό "
            "forecast horizon του ledger. "
            f"Βρέθηκαν horizons {sorted(ledger_horizons)} και stride "
            f"{decision_stride}."
        )

    result_rows: list[dict[str, object]] = []

    for group_key, group in ledger.groupby(
        [
            "asset",
            "specification_id",
            "model",
        ],
        sort=True,
    ):
        ordered_group = group.sort_values(
            "forecast_origin"
        ).reset_index(drop=True)

        if len(ordered_group) < 2 * decision_stride:
            raise ValueError(
                "Χρειάζονται τουλάχιστον δύο αποφάσεις σε κάθε phase. "
                f"Το group {group_key} έχει {len(ordered_group)} γραμμές "
                f"για stride {decision_stride}."
            )

        asset, specification_id, model = group_key

        for phase in range(decision_stride):
            phase_sample = ordered_group.iloc[
                phase::decision_stride
            ].copy()

            normalized_realized_risk = (
                phase_sample["realized_volatility"].to_numpy(dtype=float)
                / phase_sample["forecast_volatility"].to_numpy(dtype=float)
            )

            target_error = normalized_realized_risk - 1.0

            log_forecast = np.log(
                phase_sample["forecast_volatility"].to_numpy(dtype=float)
            )

            result_rows.append(
                {
                    "asset": asset,
                    "specification_id": specification_id,
                    "model": model,
                    "phase": phase,
                    "observations": len(phase_sample),
                    "mean_realized_to_forecast": float(
                        normalized_realized_risk.mean()
                    ),
                    "median_realized_to_forecast": float(
                        np.median(normalized_realized_risk)
                    ),
                    "mean_absolute_target_error": float(
                        np.abs(target_error).mean()
                    ),
                    "root_mean_squared_target_error": float(
                        np.sqrt(np.mean(target_error**2))
                    ),
                    "breach_rate": float(
                        np.mean(normalized_realized_risk > breach_ratio)
                    ),
                    "severe_breach_rate": float(
                        np.mean(
                            normalized_realized_risk
                            > severe_breach_ratio
                        )
                    ),
                    "mean_absolute_log_forecast_change": float(
                        np.abs(np.diff(log_forecast)).mean()
                    ),
                }
            )

    return pd.DataFrame(result_rows)


def compare_normalized_risk_targeting_hac(
    ledger: pd.DataFrame,
    *,
    benchmark_model: str,
    candidate_models: Sequence[str],
    maxlags: int,
) -> pd.DataFrame:
    """
    Συγκρίνει paired normalized-risk losses με HAC συμπερασματολογία.

    Για κάθε μοντέλο και forecast origin ορίζεται:

        risk_loss_t
            =
        abs(realized_volatility_t / forecast_volatility_t - 1)

    Στη συνέχεια συγκρίνεται:

        candidate risk loss
            -
        benchmark risk loss

    Αρνητική μέση διαφορά ευνοεί το υποψήφιο μοντέλο.

    Η συνάρτηση χρησιμοποιεί όλα τα overlapping origins και διορθώνει την
    αβεβαιότητα μέσω του κοινού paired HAC API. Η μη επικαλυπτόμενη
    ανάλυση φάσεων παραμένει ξεχωριστό robustness diagnostic.
    """

    validate_forecast_ledger(ledger)

    if not isinstance(benchmark_model, str) or not benchmark_model.strip():
        raise ValueError(
            "Το benchmark_model πρέπει να είναι μη κενή συμβολοσειρά."
        )

    if isinstance(candidate_models, (str, bytes)):
        raise TypeError(
            "Το candidate_models πρέπει να είναι ακολουθία μοντέλων."
        )

    normalized_candidates = tuple(candidate_models)

    if not normalized_candidates:
        raise ValueError(
            "Απαιτείται τουλάχιστον ένα candidate model."
        )

    if len(set(normalized_candidates)) != len(normalized_candidates):
        raise ValueError(
            "Το candidate_models περιέχει διπλότυπα."
        )

    if benchmark_model in normalized_candidates:
        raise ValueError(
            "Το benchmark_model δεν μπορεί να είναι και candidate."
        )

    for candidate_model in normalized_candidates:
        if not isinstance(candidate_model, str) or not candidate_model.strip():
            raise ValueError(
                "Κάθε candidate model πρέπει να είναι μη κενή συμβολοσειρά."
            )

    if isinstance(maxlags, bool) or not isinstance(maxlags, int):
        raise TypeError(
            "Το maxlags πρέπει να είναι ακέραιος."
        )

    if maxlags < 0:
        raise ValueError(
            "Το maxlags δεν μπορεί να είναι αρνητικό."
        )

    result_rows: list[dict[str, object]] = []

    for group_key, experiment_group in ledger.groupby(
        [
            "asset",
            "specification_id",
        ],
        sort=True,
    ):
        asset, specification_id = group_key

        forecast_matrix = experiment_group.pivot(
            index="forecast_origin",
            columns="model",
            values="forecast_volatility",
        ).sort_index()

        required_models = {
            benchmark_model,
            *normalized_candidates,
        }

        missing_models = required_models.difference(
            forecast_matrix.columns
        )

        if missing_models:
            raise ValueError(
                f"Λείπουν μοντέλα από το {asset}: {sorted(missing_models)}."
            )

        realized = (
            experiment_group
            .drop_duplicates(
                subset="forecast_origin"
            )
            .set_index("forecast_origin")[
                "realized_volatility"
            ]
            .sort_index()
        )

        benchmark_loss = (
            realized
            / forecast_matrix[benchmark_model]
            - 1.0
        ).abs()

        benchmark_loss.name = (
            f"{benchmark_model}_normalized_risk_loss"
        )

        for candidate_model in normalized_candidates:
            candidate_loss = (
                realized
                / forecast_matrix[candidate_model]
                - 1.0
            ).abs()

            candidate_loss.name = (
                f"{candidate_model}_normalized_risk_loss"
            )

            comparison = compare_paired_losses_hac(
                loss_a=candidate_loss,
                loss_b=benchmark_loss,
                maxlags=maxlags,
            )

            result_rows.append(
                {
                    "asset": asset,
                    "specification_id": specification_id,
                    "candidate_model": candidate_model,
                    "benchmark_model": benchmark_model,
                    "mean_risk_loss_difference": comparison[
                        "mean_loss_difference"
                    ],
                    "hac_standard_error": comparison[
                        "hac_standard_error"
                    ],
                    "t_statistic": comparison[
                        "t_statistic"
                    ],
                    "p_value": comparison[
                        "p_value"
                    ],
                    "candidate_lower_loss_rate": comparison[
                        "model_a_lower_loss_rate"
                    ],
                    "n_observations": comparison[
                        "n_observations"
                    ],
                }
            )

    return pd.DataFrame(result_rows)


__all__ = [
    "assess_calibration_monotonicity",
    "compare_normalized_risk_targeting_hac",
    "evaluate_non_overlapping_risk_targeting",
    "summarize_calibration_by_quantile",
]
