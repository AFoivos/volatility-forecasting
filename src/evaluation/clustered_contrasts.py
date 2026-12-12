"""Περιγραφικές αντιθέσεις με κοινά ημερολογιακά blocks για όλα τα assets.

Το αποτέλεσμα είναι συσχέτιση σε εκτεθειμένα δεδομένα, όχι classifier.
Κάθε asset έχει ίσο βάρος. Η έλλειψη κάλυψης δεν μικραίνει σιωπηρά
το δηλωμένο universe και δεν αντιμετωπίζεται ως μηδενικό αποτέλεσμα.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONTRASTS = ("trend_balance", "pullback_minus_continuation", "compression_in_pullback")


def structure_contrast(
    frame: pd.DataFrame,
    *,
    assets: tuple[str, ...],
    outcome: str,
    contrast: str,
    calendar: pd.DatetimeIndex,
    seed: int = 19,
    draws: int = 4999,
    block_days: int = 7,
) -> tuple[dict[str, object], pd.DataFrame]:
    """Υπολογίζει ισοβαρή per-asset αντίθεση και calendar-block bootstrap.

    Παράμετροι
    ----------
    frame : pandas.DataFrame
        Ένα gate/role/horizon, ήδη φιλτραρισμένο στην κοινή κάλυψη.
    assets : tuple[str, ...]
        Όλο το κλειδωμένο universe, όχι μόνο όσα assets επέζησαν φίλτρων.
    outcome : str
        Η πεπερασμένη μεταβλητή αξιολόγησης, συνήθως balance_h.
    contrast : str
        Μία από τις τρεις προδηλωμένες αντιθέσεις.
    calendar : pandas.DatetimeIndex
        Πλήρες UTC ημερολόγιο του χρονικού segment, μαζί με κενές ημέρες.
    seed, draws, block_days : int
        Ρητή αναπαραγωγιμότητα, πλήθος επαναδειγματοληψιών και μήκος block.

    Επιστρέφει
    ----------
    tuple
        Σύνοψη και per-asset effects/κάλυψη. Ανεπαρκές δείγμα δίνει
        p_value=NaN και σαφές status, όχι αρνητικό ερευνητικό εύρημα.

    Σημειώσεις
    ----------
    Κάθε bootstrap draw επαναχρησιμοποιεί τα ίδια 7ήμερα ημερολογιακά
    blocks σε όλα τα assets και arms. Διατηρούνται ενδοημερήσια γεγονότα,
    cross-asset συσχετίσεις και τοπική χρονική εξάρτηση. Το bootstrap
    είναι προσεγγιστικό και δεν θεραπεύει μη στασιμότητα ή προηγούμενη
    εξερευνητική επιλογή. Τα διαστήματα είναι pointwise, όχι simultaneous.
    """
    if contrast not in CONTRASTS:
        raise ValueError("Άγνωστη αντίθεση.")
    if not assets or len(set(assets)) != len(assets):
        raise ValueError("Απαιτείται μη κενό, μοναδικό universe.")
    if draws < 99 or block_days < 1:
        raise ValueError("Μη έγκυρες bootstrap ρυθμίσεις.")
    expected_calendar = pd.date_range(
        calendar.min(), calendar.max(), freq="D",
    )
    if (
        calendar.tz is None or str(calendar.tz) != "UTC"
        or not calendar.equals(expected_calendar)
        or len(calendar) < block_days
    ):
        raise ValueError("Απαιτείται πλήρες, διαδοχικό UTC ημερολόγιο.")
    if not set(frame.asset).issubset(assets):
        raise ValueError("Το δείγμα περιέχει asset εκτός universe.")
    if frame.duplicated(["asset", "event_timestamp"]).any():
        raise ValueError("Διπλότυπα γεγονότα.")
    if not np.isfinite(frame[outcome].to_numpy(dtype=float)).all():
        raise ValueError("Μη πεπερασμένοι στόχοι.")
    if not frame.event_day.isin(calendar).all():
        raise ValueError("Γεγονότα εκτός ημερολογίου.")

    s = frame.structure_state
    if contrast == "trend_balance":
        arms = [pd.Series(True, index=frame.index)]
    elif contrast == "pullback_minus_continuation":
        arms = [s.eq("pullback"), s.eq("continuation")]
    else:
        arms = [s.eq("pullback") & frame.compressed,
                s.eq("pullback") & ~frame.compressed]

    count = np.zeros((len(calendar), len(assets), len(arms)), dtype=float)
    total = np.zeros_like(count)
    per_asset = []
    for ai, asset in enumerate(assets):
        item = {"asset": asset}
        for arm, selection in enumerate(arms):
            part = frame.loc[selection & frame.asset.eq(asset)]
            grouped = part.groupby("event_day")[outcome].agg(["sum", "count"])
            positions = calendar.get_indexer(grouped.index)
            total[positions, ai, arm] = grouped["sum"].to_numpy()
            count[positions, ai, arm] = grouped["count"].to_numpy()
            item[f"events_{arm}"] = len(part)
            item[f"days_{arm}"] = part.event_day.nunique()
            item[f"mean_{arm}"] = part[outcome].mean()
        item["effect"] = item["mean_0"] - (item["mean_1"] if len(arms) == 2 else 0)
        per_asset.append(item)
    effects = pd.DataFrame(per_asset)
    covered = all(
        effects[f"events_{arm}"].ge(20).all()
        and effects[f"days_{arm}"].ge(10).all()
        for arm in range(len(arms))
    )
    effect = float(effects.effect.mean()) if effects.effect.notna().all() else np.nan
    summary = {
        "effect": effect, "p_value": np.nan,
        "ci_low": np.nan, "ci_high": np.nan,
        "status": "INSUFFICIENT_COVERAGE",
        "assets": len(assets), "observed_days": frame.event_day.nunique(),
        "valid_bootstrap_draws": 0,
    }
    if not covered or len(frame) < 100 or frame.event_day.nunique() < 30:
        return summary, effects

    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(draws):
        starts = rng.integers(
            0, len(calendar) - block_days + 1,
            size=int(np.ceil(len(calendar) / block_days)),
        )
        positions = (starts[:, None] + np.arange(block_days)).ravel()[:len(calendar)]
        denominator = count[positions].sum(axis=0)
        if (denominator == 0).any():
            # Δεν αλλάζουμε το universe σε bootstrap draw.
            continue
        means = total[positions].sum(axis=0) / denominator
        difference = means[:, 0] - (means[:, 1] if len(arms) == 2 else 0)
        replicates.append(float(difference.mean()))
    summary["valid_bootstrap_draws"] = len(replicates)
    if len(replicates) != draws:
        summary["status"] = "INSUFFICIENT_BOOTSTRAP_SUPPORT"
        return summary, effects

    centered = np.asarray(replicates) - effect
    summary.update(
        status="EXPLORATORY_ESTIMATE",
        p_value=float((1 + (np.abs(centered) >= abs(effect)).sum()) / (draws + 1)),
        ci_low=float(effect - np.quantile(centered, .975)),
        ci_high=float(effect - np.quantile(centered, .025)),
    )
    return summary, effects


__all__ = ["CONTRASTS", "structure_contrast"]
