"""Χρονικό και πληθυσμιακό συμβόλαιο μελέτης δομής τιμής.

Δεν φορτώνει δεδομένα, δεν επανεκτιμά forecasts και δεν παράγει σήματα.
Ο caller παρέχει 30λεπτα features με UTC labels αρχής κεριού.
Τα παλιά valid-observation semantics παραμένουν ανέπαφα.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import FixedFrequencyTransitionPolicy
from src.evaluation.conditional_moves import (
    build_price_move_targets,
    classify_expanding_forecast_state,
)
from src.evaluation.forecast_ledger import validate_forecast_ledger
from src.features import IntradayVolatilitySeasonalityCalculator

STRUCTURE_COLUMNS = (
    "trend_return", "trend_efficiency", "pullback_depth",
    "range_compression", "prior_range_position", "close_location_value",
)
GATES = ("har_high", "intraday_hot", "both")
HORIZONS = (1, 2)
BAR = pd.Timedelta("30min")


def build_structure_events(
    features: pd.DataFrame,
    ledger: pd.DataFrame,
    *,
    train_end: pd.Timestamp,
    validation_end: pd.Timestamp,
) -> pd.DataFrame:
    """Συναρμολογεί γεγονότα, διαθεσιμότητα και ακριβείς 30/60λεπτους στόχους.

    Παράμετροι
    ----------
    features : pandas.DataFrame
        Πλήρες 30λεπτο timeline, OHLC, log_return και έξι structure columns.
        Τα κενά δεν έχουν αφαιρεθεί από τους rolling υπολογισμούς.
    ledger : pandas.DataFrame
        Επικυρωμένο ledger ενός asset. Ο caller ελέγχει επιπλέον το SHA-256.
    train_end, validation_end : pandas.Timestamp
        UTC, αποκλειστικά άνω όρια. Δεν μεταβάλλονται από αποτελέσματα.

    Επιστρέφει
    ----------
    pandas.DataFrame
        Όλα τα HAR origins, ακόμη και όταν features/gates/στόχοι λείπουν.
        Κάθε target έχει δικό του πραγματικό χρόνο ολοκλήρωσης.

    Εξαιρέσεις
    ----------
    ValueError, KeyError
        Μη συμβατό timeline, ανεπαρκές training ή ελλιπής σύνδεση.

    Σημειώσεις
    ----------
    Το profile παγώνει πριν από το πρώτο refit cutoff. Τα HAR thresholds
    είναι expanding στο development και παγώνουν στο train_end.
    Άγνωστο intraday slot παραμένει άγνωστο, όχι αυθαίρετα μη-hot.
    """
    validate_forecast_ledger(ledger)
    if ledger.asset.nunique() != 1:
        raise ValueError("Απαιτείται ledger ακριβώς ενός asset.")
    if not train_end < validation_end:
        raise ValueError("Απαιτούνται διαδοχικά χρονικά όρια.")
    for boundary in (train_end, validation_end):
        if boundary.tz is None or str(boundary.tz) != "UTC":
            raise ValueError("Τα χρονικά όρια πρέπει να είναι UTC.")

    f = features.copy()
    t = f["timestamp"]
    if (
        not isinstance(t.dtype, pd.DatetimeTZDtype)
        or str(t.dt.tz) != "UTC"
        or t.isna().any()
        or not t.is_unique
        or not t.is_monotonic_increasing
        or not t.eq(t.dt.floor("30min")).all()
    ):
        raise ValueError("Απαιτείται μοναδικό, χρονολογικό UTC 30m timeline.")
    values = f[list(STRUCTURE_COLUMNS)].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Μη πεπερασμένο feature.")
    mask = FixedFrequencyTransitionPolicy(
        expected_frequency="30min",
    ).build_mask(f)
    f["log_return"] = f.log_return.where(mask)

    # Το υπάρχον API μετρά valid observations. Κρατάμε μόνο όσους
    # στόχους τελειώνουν ακριβώς h πραγματικά 30λεπτα αργότερα.
    target = build_price_move_targets(f, horizons=HORIZONS)
    target = target[[
        "timestamp",
        *[name for h in HORIZONS for name in (
            f"future_return_{h}", f"future_end_timestamp_{h}",
        )],
    ]].copy()
    for h in HORIZONS:
        end = f"future_end_timestamp_{h}"
        good = target[end].sub(target.timestamp).eq(h * BAR)
        target[f"future_return_{h}"] = target[f"future_return_{h}"].where(good)
        target[end] = (target[end] + BAR).where(good)

    feature_rows = f[["timestamp", *STRUCTURE_COLUMNS]].merge(
        target, on="timestamp", how="left", validate="one_to_one",
    ).rename(columns={"timestamp": "forecast_origin"})
    har = ledger.loc[ledger.model.eq("HAR"), [
        "asset", "forecast_origin", "refit_cutoff", "forecast_volatility",
    ]].sort_values("forecast_origin").copy()
    if har.empty:
        raise ValueError("Λείπουν HAR forecasts.")
    garch = ledger.loc[ledger.model.eq("GARCH_student_t"), [
        "forecast_origin", "forecast_volatility",
    ]].rename(columns={"forecast_volatility": "garch_forecast"})
    har = har.merge(garch, on="forecast_origin", validate="one_to_one")
    if len(har) != ledger.loc[ledger.model.eq("HAR")].shape[0]:
        raise ValueError("Ελλιπής GARCH κάλυψη.")
    har["event_timestamp"] = har.forecast_origin + BAR
    historical = har.event_timestamp.lt(train_end)
    if historical.sum() < 240:
        raise ValueError("Λιγότερα από 240 training HAR forecasts.")

    state = classify_expanding_forecast_state(
        har.set_index("event_timestamp").forecast_volatility,
        lower_quantile=.20, upper_quantile=.80, min_history=240,
    )
    threshold = state.upper_threshold.copy()
    threshold.loc[threshold.index >= train_end] = (
        har.loc[historical, "forecast_volatility"].quantile(.80)
    )
    har["har_threshold"] = threshold.to_numpy()
    har["state_ready"] = har.har_threshold.notna()
    har["har_high"] = har.forecast_volatility.ge(har.har_threshold)

    cutoff = har.refit_cutoff.min()
    profile = IntradayVolatilitySeasonalityCalculator().fit_profile(
        f.loc[f.timestamp.add(BAR).lt(cutoff)],
        return_column="log_return", slot_minutes=30, fit_before=cutoff,
    )
    slot = (har.event_timestamp.dt.hour * 60 + har.event_timestamp.dt.minute) // 30
    har["intraday_factor"] = slot.map(profile.factors)
    har["intraday_threshold"] = float(profile.factors.quantile(.80))
    har["intraday_hot"] = har.intraday_factor.ge(har.intraday_threshold)
    har["profile_fit_before"] = cutoff
    har["profile_training_last_available_at"] = (
        f.loc[f.timestamp.add(BAR).lt(cutoff) & f.log_return.notna(), "timestamp"].max()
        + BAR
    )

    e = har.merge(
        feature_rows, on="forecast_origin", how="left",
        validate="one_to_one", indicator=True,
    )
    if not e["_merge"].eq("both").all():
        raise ValueError("Υπάρχουν HAR origins χωρίς market row.")
    e = e.drop(columns="_merge")
    e["feature_available_at"] = e.forecast_origin + BAR
    e["forecast_available_at"] = e.forecast_origin + BAR
    e["event_day"] = e.event_timestamp.dt.normalize()
    e["role"] = np.select(
        [e.event_timestamp.lt(train_end), e.event_timestamp.lt(validation_end)],
        ["development", "exposed_validation"], default="exposed_audit",
    )
    e["gate_eligible"] = e.state_ready & e.intraday_factor.notna()
    e["both"] = e.har_high & e.intraday_hot
    e["common_features"] = e[list(STRUCTURE_COLUMNS)].notna().all(axis=1)
    depth = e.pullback_depth
    e["structure_state"] = np.select(
        [depth.lt(0), depth.eq(0), depth.gt(0) & depth.lt(1), depth.ge(1)],
        ["continuation", "flat", "pullback", "erased"], default="undefined",
    )
    e["compressed"] = e.range_compression.lt(1)
    for h in HORIZONS:
        end = e[f"future_end_timestamp_{h}"]
        purged = (
            (~e.role.eq("development") | end.lt(train_end))
            & (~e.role.eq("exposed_validation") | end.lt(validation_end))
        )
        e[f"eligible_{h}"] = (
            e.gate_eligible & e.common_features
            & e[f"future_return_{h}"].notna() & purged
        )
        aligned = np.sign(e.trend_return) * e[f"future_return_{h}"]
        e[f"aligned_return_{h}"] = aligned
        # +1: υπέρ τάσης, -1: αντίθετα, 0: ακριβώς μηδενική απόδοση.
        e[f"balance_{h}"] = np.sign(aligned)
    return e


def summarize_structure_coverage(events: pd.DataFrame) -> pd.DataFrame:
    """Μετρά χωριστά denominators, feature missingness και purged κάλυψη."""
    rows = []
    for (asset, role), part in events.groupby(["asset", "role"], sort=True):
        for gate in GATES:
            group = part.loc[part.gate_eligible & part[gate]]
            row = {
                "asset": asset, "role": role, "gate": gate,
                "all_origins": len(part),
                "unknown_slot": int(part.intraday_factor.isna().sum()),
                "gate_events": len(group),
                **{c: int(group[c].notna().sum()) for c in STRUCTURE_COLUMNS},
                "common_features": int(group.common_features.sum()),
            }
            for h in HORIZONS:
                eligible = group.loc[group[f"eligible_{h}"]]
                row[f"events_{h}"] = len(eligible)
                row[f"days_{h}"] = eligible.event_day.nunique()
            rows.append(row)
    return pd.DataFrame(rows)


__all__ = [
    "STRUCTURE_COLUMNS", "GATES", "HORIZONS",
    "build_structure_events", "summarize_structure_coverage",
]
