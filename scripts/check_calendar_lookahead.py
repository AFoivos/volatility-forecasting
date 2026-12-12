"""Does HAR still win when future trading hours are not read from the data?

Notebooks 09 and 10 turn a seasonally adjusted HAR forecast back into raw
units with the intraday factors of the next 48 *observed* bars. Factors are
fitted on past data only, but the clock times of those bars come from the
future. This script rebuilds HAR from raw prices and replaces them with a
timetable known at the refit date: the weekly half-hour slots that traded in at
least four of the previous eight weeks.

Usage (from the repository root):
    python -m scripts.check_calendar_lookahead --data data
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.statistics import compare_paired_losses_hac
from src.features.intraday_seasonality import IntradayVolatilitySeasonalityCalculator

HORIZON, WINDOWS, HAC_LAGS = 48, (48, 240, 960), 47
BAR = pd.Timedelta("30min")
DAY_SLOTS, WEEK_SLOTS = 48, 7 * 48
MONDAY = pd.Timestamp("1970-01-05", tz="UTC")
ROLLING = ["rolling_48", "rolling_240", "rolling_960"]


def load_returns(path: Path) -> pd.DataFrame:
    """Log returns between consecutive bars; returns across gaps are dropped."""
    data = pd.read_csv(path, usecols=["timestamp", "close"])
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    log_return = np.log(data["close"]).diff()
    log_return[data["timestamp"].diff() != BAR] = np.nan
    return data.assign(log_return=log_return)[["timestamp", "log_return"]].dropna().reset_index(drop=True)


def timetable_scale(slots: np.ndarray, origins: np.ndarray, recent: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """RMS factor of the next 48 slots of the recent weekly timetable."""
    traded = np.bincount(slots[recent] % WEEK_SLOTS, minlength=WEEK_SLOTS)
    open_slots = np.flatnonzero(traded >= 4)
    squared = factors[open_slots % DAY_SLOTS] ** 2
    # Repeat the week so that a forecast made on Friday can run into Monday.
    cumulative = np.concatenate([[0.0], np.cumsum(np.tile(squared, 3 + HORIZON // len(open_slots)))])
    start = np.searchsorted(open_slots, slots[origins] % WEEK_SLOTS, side="right")
    return np.sqrt((cumulative[start + HORIZON] - cumulative[start]) / HORIZON)


def rebuild_har(returns: pd.DataFrame, origins: pd.DatetimeIndex, cutoffs: pd.Series) -> pd.DataFrame:
    times = pd.DatetimeIndex(returns["timestamp"])
    slots = ((times - MONDAY) // BAR).to_numpy()
    target_end = pd.Series(times).shift(-HORIZON)
    calculator = IntradayVolatilitySeasonalityCalculator()
    folds = []
    for cutoff in cutoffs.unique():
        with contextlib.redirect_stdout(io.StringIO()):
            profile = calculator.fit_profile(returns, slot_minutes=30, fit_before=cutoff)
        factors = profile.factors.reindex(range(DAY_SLOTS)).to_numpy(dtype=float)
        bar_factors = factors[slots % DAY_SLOTS]
        adjusted = pd.Series(returns["log_return"].to_numpy() / bar_factors)
        design = np.column_stack(
            [np.ones(len(returns))] + [adjusted.rolling(window).std(ddof=1) for window in WINDOWS]
        )
        target = adjusted.rolling(HORIZON).std(ddof=1).shift(-HORIZON).to_numpy()
        train = (target_end < cutoff).to_numpy() & np.isfinite(design).all(axis=1) & np.isfinite(target)
        coefficients = np.linalg.lstsq(design[train], target[train], rcond=None)[0]

        fold = times.get_indexer(origins[(cutoffs == cutoff).to_numpy()])
        observed = np.sqrt(pd.Series(bar_factors**2).rolling(HORIZON).mean().shift(-HORIZON).to_numpy()[fold])
        recent = (times < cutoff) & (times >= cutoff - pd.Timedelta(weeks=8))
        adjusted_forecast = design[fold] @ coefficients
        folds.append(pd.DataFrame({
            "observed_hours": adjusted_forecast * observed,
            "known_timetable": adjusted_forecast * timetable_scale(slots, fold, recent, factors),
        }, index=times[fold]))
    return pd.concat(folds).reindex(origins)


def check(price_path: Path, ledger_path: Path) -> dict:
    ledger = pd.read_csv(ledger_path)
    for column in ("forecast_origin", "refit_cutoff"):
        ledger[column] = pd.to_datetime(ledger[column], utc=True)
    forecast = ledger.pivot(index="forecast_origin", columns="model", values="forecast_volatility")
    grouped = ledger.groupby("forecast_origin")
    realised = grouped["realized_volatility"].first().reindex(forecast.index)
    cutoffs = grouped["refit_cutoff"].first().reindex(forecast.index)
    har = rebuild_har(load_returns(price_path), forecast.index, cutoffs)

    def qlike(x: pd.Series) -> pd.Series:
        return 2 * np.log(x) + (realised / x) ** 2

    def rmse(x: pd.Series) -> float:
        return float(np.sqrt(((x - realised) ** 2).mean()))

    best_loss = min((qlike(forecast[name]) for name in ROLLING), key=lambda loss: loss.mean())
    best_rmse = min(rmse(forecast[name]) for name in ROLLING)
    row = {
        "market": ledger["asset"].iloc[0],
        "max_rebuild_error": float((har["observed_hours"] / forecast["HAR"] - 1).abs().max()),
    }
    for name in ("observed_hours", "known_timetable"):
        test = compare_paired_losses_hac(qlike(har[name]), best_loss, maxlags=HAC_LAGS)
        row[f"{name}_qlike_diff"] = test["mean_loss_difference"]
        row[f"{name}_p"] = test["p_value"]
        row[f"{name}_rmse_pct"] = 100 * (rmse(har[name]) / best_rmse - 1)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    arguments = parser.parse_args()
    rows = []
    for ledger_path in sorted((arguments.data / "processed/forecast_ledgers").glob("*.csv")):
        market = ledger_path.name.split("_")[0]
        price_path = arguments.data / "raw" / f"{market}_30m.csv"
        if price_path.exists():
            rows.append(check(price_path, ledger_path))
        else:
            print(f"Skipped {market}: no {price_path.name}")
    if not rows:
        raise SystemExit("No market has both a price file and a forecast ledger.")
    table = pd.DataFrame(rows)
    arguments.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output / "calendar_check.csv", index=False, float_format="%.6g")
    print(table.to_string(index=False, float_format="%.5g"))


if __name__ == "__main__":
    main()
