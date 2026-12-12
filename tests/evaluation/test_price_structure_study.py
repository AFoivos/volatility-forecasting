"""Συνθετικοί έλεγχοι χωρίς market CSV, notebook execution ή εγγραφές."""

import numpy as np
import pandas as pd

from src.evaluation import build_forecast_ledger
from src.evaluation.price_structure_events import build_structure_events
from src.evaluation.clustered_contrasts import structure_contrast


def _inputs():
    """Κατασκευάζει μη εκφυλισμένο ιστορικό και ήδη εκδομένα forecasts."""
    t = pd.date_range("2025-01-01", periods=1200, freq="30min", tz="UTC")
    f = pd.DataFrame({
        "timestamp": t, "log_return": .001 * np.sin(np.arange(1200)),
        "trend_return": .02, "trend_efficiency": .8, "pullback_depth": .25,
        "range_compression": .8, "prior_range_position": .6,
        "close_location_value": .2,
    })
    index = t[600:]
    wide = pd.DataFrame({
        "evaluation_month": index.strftime("%Y-%m"),
        "fold_start": t[600], "target_end_timestamp": index + pd.Timedelta("24h"),
        "realized_raw_volatility": .01,
        "HAR": .01 + np.arange(len(index)) * .00001,
        "GARCH_student_t": .01,
    }, index=index)
    ledger = build_forecast_ledger(
        wide, asset="TEST", forecast_horizon=48, specification_id="test",
        model_columns=("HAR", "GARCH_student_t"),
    )
    return f, ledger, t[950], t[1100]


def test_availability_exact_targets_and_purge():
    """Labels αρχής, διαθεσιμότητα κλεισίματος και αυστηρό boundary purge."""
    f, ledger, train, validation = _inputs()
    before = f.copy(deep=True)
    e = build_structure_events(f, ledger, train_end=train, validation_end=validation)
    delta = pd.Timedelta("30min")
    assert e.feature_available_at.eq(e.forecast_origin + delta).all()
    assert e.forecast_available_at.eq(e.event_timestamp).all()
    row = e.loc[e.forecast_origin.eq(f.timestamp.iloc[900])].iloc[0]
    assert np.isclose(row.future_return_2, f.log_return.iloc[901:903].sum())
    assert row.future_end_timestamp_2 == row.event_timestamp + 2 * delta
    boundary = e.loc[e.forecast_origin.eq(f.timestamp.iloc[948])].iloc[0]
    assert boundary.role == "development"
    assert not boundary.eligible_1
    assert e.profile_training_last_available_at.lt(e.profile_fit_before).all()
    pd.testing.assert_frame_equal(f, before)


def test_gap_is_not_compressed():
    """Το επόμενο valid return μετά από gap δεν βαφτίζεται 30λεπτο."""
    f, ledger, train, validation = _inputs()
    missing = f.timestamp.iloc[980]
    f = f.drop(index=980)
    ledger = ledger.loc[~ledger.forecast_origin.eq(missing)]
    e = build_structure_events(f, ledger, train_end=train, validation_end=validation)
    row = e.loc[e.forecast_origin.eq(missing - pd.Timedelta("30min"))].iloc[0]
    assert pd.isna(row.future_return_1)
    assert pd.isna(row.future_end_timestamp_1)
    assert not row.eligible_1


def test_future_changes_and_nonapplicable_pullback():
    """Μελλοντικά returns δεν αλλάζουν gates ή συμπληρώνουν άγνωστο depth."""
    f, ledger, train, validation = _inputs()
    baseline = build_structure_events(f, ledger, train_end=train, validation_end=validation)
    f.loc[f.timestamp.ge(train), "log_return"] *= 7
    f.loc[f.timestamp.ge(train), "pullback_depth"] = np.nan
    changed = build_structure_events(f, ledger, train_end=train, validation_end=validation)
    columns = ["event_timestamp", "har_threshold", "intraday_factor", "intraday_hot"]
    pd.testing.assert_frame_equal(baseline[columns], changed[columns])
    assert changed.loc[changed.forecast_origin.ge(train), "pullback_depth"].isna().all()
    assert not changed.loc[changed.forecast_origin.ge(train), "common_features"].any()


def test_unseen_static_slot_remains_unknown():
    """Ένα slot που δεν εκτιμήθηκε δεν θεωρείται αυθαίρετα μη-hot."""
    f, ledger, train, validation = _inputs()
    cutoff = ledger.refit_cutoff.min()
    f = f.loc[~(f.timestamp.lt(cutoff) & f.timestamp.dt.hour.eq(0)
                & f.timestamp.dt.minute.eq(0))]
    e = build_structure_events(f, ledger, train_end=train, validation_end=validation)
    midnight = e.event_timestamp.dt.hour.eq(0) & e.event_timestamp.dt.minute.eq(0)
    assert e.loc[midnight, "intraday_factor"].isna().all()
    assert not e.loc[midnight, "gate_eligible"].any()


def _panel():
    """Δύο assets και δύο arms στις ίδιες ημερολογιακές ημέρες."""
    calendar = pd.date_range("2025-01-01", periods=80, freq="D", tz="UTC")
    rows = []
    for i, day in enumerate(calendar):
        for asset in ("A", "B"):
            for arm, state in enumerate(("pullback", "continuation")):
                rows.append({
                    "asset": asset, "event_day": day,
                    "event_timestamp": day + pd.Timedelta(hours=arm),
                    "structure_state": state, "compressed": bool(i % 2),
                    "y": np.sin(i) + (1 if arm == 0 else 0),
                })
    return pd.DataFrame(rows), calendar


def test_bootstrap_equal_asset_effect_and_reproducibility():
    """Κοινά blocks διατηρούν μια γνωστή σταθερή αντίθεση ίση με 1."""
    panel, calendar = _panel()
    kwargs = dict(assets=("A", "B"), outcome="y",
                  contrast="pullback_minus_continuation", calendar=calendar, draws=99)
    first, effects = structure_contrast(panel, **kwargs)
    second, _ = structure_contrast(panel, **kwargs)
    assert first == second
    assert first["status"] == "EXPLORATORY_ESTIMATE"
    assert np.isclose(first["effect"], 1)
    assert np.allclose(effects.effect, 1)
    assert first["ci_low"] <= 1 + 1e-12
    assert first["ci_high"] >= 1 - 1e-12


def test_sparse_asset_is_not_silently_removed():
    """Το κλειδωμένο universe δεν αλλάζει όταν λείπει ολόκληρο asset."""
    panel, calendar = _panel()
    result, effects = structure_contrast(
        panel, assets=("A", "B", "C"), outcome="y",
        contrast="trend_balance", calendar=calendar, draws=99,
    )
    assert result["status"] == "INSUFFICIENT_COVERAGE"
    assert pd.isna(result["p_value"])
    assert pd.isna(result["effect"])
    assert set(effects.asset) == {"A", "B", "C"}
