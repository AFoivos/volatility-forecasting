"""Rebuild the README results table and figure from the saved forecast ledgers.

Usage (from the repository root):
    python -m scripts.summarise_ledgers --ledgers data/processed/forecast_ledgers

Every ledger holds one row per (forecast origin, model). Nothing is refitted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.evaluation.forecast_ledger import compute_forecast_ledger_sha256
from src.evaluation.statistics import compare_paired_losses_hac

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HAC_LAGS = 47  # 48-step targets overlap for 47 steps
ROLLING = ["rolling_48", "rolling_240", "rolling_960"]
GARCH = "GARCH_student_t"


def hac(loss_a: pd.Series, loss_b: pd.Series) -> tuple[float, float, float]:
    """Mean of loss_a - loss_b with its Newey-West standard error and p-value."""
    result = compare_paired_losses_hac(loss_a, loss_b, maxlags=HAC_LAGS)
    return result["mean_loss_difference"], result["hac_standard_error"], result["p_value"]


def summarise(path: Path) -> dict:
    ledger = pd.read_csv(path)
    asset = ledger["asset"].iloc[0]
    for column in ("forecast_origin", "refit_cutoff", "target_end"):
        ledger[column] = pd.to_datetime(ledger[column], utc=True)
    if not (ledger["refit_cutoff"] <= ledger["forecast_origin"]).all():
        raise ValueError(f"{asset}: a model was refitted after its forecast origin.")

    forecast = ledger.pivot(index="forecast_origin", columns="model", values="forecast_volatility")
    qlike = ledger.pivot(index="forecast_origin", columns="model", values="qlike_loss")
    realised = ledger.groupby("forecast_origin")["realized_volatility"].first()
    if forecast.isna().any().any():
        raise ValueError(f"{asset}: models do not share the same forecast origins.")
    rmse = np.sqrt(forecast.sub(realised, axis=0).pow(2).mean())

    # The benchmark is the best rolling window per market, chosen with
    # hindsight. That favours the benchmark, not HAR.
    best_qlike = qlike[ROLLING].mean().idxmin()
    best_rmse = rmse[ROLLING].idxmin()
    d_roll, se_roll, p_roll = hac(qlike["HAR"], qlike[best_qlike])
    d_garch, se_garch, p_garch = hac(qlike["HAR"], qlike[GARCH])
    return {
        "market": asset,
        "first_origin": forecast.index[0].date(),
        "last_origin": forecast.index[-1].date(),
        "months": ledger["evaluation_month"].nunique(),
        "forecast_origins": len(forecast),
        "best_rolling_qlike": best_qlike,
        "har_minus_rolling_qlike": d_roll,
        "har_minus_rolling_se": se_roll,
        "har_minus_rolling_p": p_roll,
        "best_rolling_rmse": best_rmse,
        "har_vs_rolling_rmse_pct": 100 * (rmse["HAR"] / rmse[best_rmse] - 1),
        "har_minus_garch_qlike": d_garch,
        "har_minus_garch_se": se_garch,
        "har_minus_garch_p": p_garch,
        "ledger_sha256": compute_forecast_ledger_sha256(path),
    }


def draw(table: pd.DataFrame, path: Path) -> None:
    ink, muted, grid, accent = "#1f2328", "#59636e", "#e3e6ea", "#2a78d6"
    table = table.sort_values("har_minus_rolling_qlike", ascending=False)
    y = np.arange(len(table))
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True, dpi=160)
    panels = (
        ("har_minus_rolling", "HAR vs best rolling window"),
        ("har_minus_garch", "HAR vs Student-t GARCH(1,1)"),
    )
    for axis, (prefix, title) in zip(axes, panels):
        difference, error = table[f"{prefix}_qlike"], 1.96 * table[f"{prefix}_se"]
        axis.axvline(0, color=muted, linewidth=1, zorder=1)
        axis.hlines(y, difference - error, difference + error, color=accent, linewidth=2, zorder=2)
        axis.scatter(difference, y, s=58, color=accent, edgecolor="white", linewidth=1.5, zorder=3)
        axis.set_title(title, loc="left", fontsize=12, color=ink, pad=10, fontweight="bold")
        axis.set_xlabel("QLIKE difference  (left of 0: HAR is better)", fontsize=9.5, color=muted)
        axis.grid(axis="x", color=grid, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelsize=9.5, colors=muted)
        for side in axis.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(y, table["market"], color=ink)
    figure.text(0.01, 0.01, "Mean difference and 95% interval, Newey-West standard errors (47 lags).",
                fontsize=8.5, color=muted)
    figure.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    figure.savefig(path, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledgers", type=Path, default=Path("data/processed/forecast_ledgers"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    arguments = parser.parse_args()
    paths = sorted(arguments.ledgers.glob("*.csv"))
    if not paths:
        raise SystemExit(f"No ledgers in {arguments.ledgers}. Run notebooks 09 and 10 first.")
    table = pd.DataFrame([summarise(path) for path in paths])
    arguments.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(arguments.output / "har_summary.csv", index=False, float_format="%.6g")
    draw(table, arguments.output / "har_vs_benchmarks.png")
    print(table.drop(columns="ledger_sha256").round(4).to_string(index=False))
    print("Forecast origins:", f"{table['forecast_origins'].sum():,}",
          "| mean RMSE change vs best rolling:", f"{table['har_vs_rolling_rmse_pct'].mean():.1f}%")


if __name__ == "__main__":
    main()
