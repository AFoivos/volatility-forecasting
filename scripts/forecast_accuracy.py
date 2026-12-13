"""How close were the forecasts to the volatility that followed?

python -m scripts.forecast_accuracy --data data
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.check_calendar_lookahead import HORIZON, ROLLING, load_returns, rebuild_har


def accuracy(forecast: np.ndarray, realised: np.ndarray, horizon: int = HORIZON) -> dict[str, float]:
    """Average the scores over every set of forecasts whose targets do not overlap."""
    rows = []
    for start in range(horizon):
        x, y = forecast[start::horizon], realised[start::horizon]
        highest = x >= np.quantile(x, 0.8)
        rows.append({
            "r2": 1 - np.sum((y - x) ** 2) / np.sum((y - y.mean()) ** 2),
            "median_error_pct": 100 * np.median(np.abs(x - y) / y),
            "high_forecast_above_median_pct": 100 * np.mean(y[highest] > np.median(y)),
        })
    return pd.DataFrame(rows).mean().to_dict()


def score_market(price_path: Path, ledger_path: Path) -> dict:
    ledger = pd.read_csv(ledger_path)
    for column in ("forecast_origin", "refit_cutoff"):
        ledger[column] = pd.to_datetime(ledger[column], utc=True)
    forecast = ledger.pivot(index="forecast_origin", columns="model", values="forecast_volatility")
    grouped = ledger.groupby("forecast_origin")
    realised = grouped["realized_volatility"].first().to_numpy()
    har = rebuild_har(load_returns(price_path), forecast.index, grouped["refit_cutoff"].first())

    scores = {name: accuracy(forecast[name].to_numpy(), realised) for name in forecast}
    return {
        "market": ledger["asset"].iloc[0],
        "separate_forecasts": len(forecast) // HORIZON,
        "har_r2": scores["HAR"]["r2"],
        "har_known_hours_r2": accuracy(har["known_timetable"].to_numpy(), realised)["r2"],
        "garch_r2": scores["GARCH_student_t"]["r2"],
        # The best window is chosen with hindsight, which favours the benchmark.
        "best_rolling_r2": max(scores[name]["r2"] for name in ROLLING),
        "har_median_error_pct": scores["HAR"]["median_error_pct"],
        "har_high_forecast_above_median_pct": scores["HAR"]["high_forecast_above_median_pct"],
    }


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
            rows.append(score_market(price_path, ledger_path))
        else:
            print(f"Skipped {market}: no {price_path.name}")
    if not rows:
        raise SystemExit("No market has both a price file and a forecast ledger.")
    table = pd.DataFrame(rows).sort_values("har_r2", ascending=False)
    arguments.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output / "forecast_accuracy.csv", index=False, float_format="%.4g")
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
