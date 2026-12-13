# Volatility forecasting across 11 markets

Can a simple model that looks at volatility over several time scales beat the usual rolling-window estimate? And if it can, does that help to predict which way the price will move?

**Short answer:** yes to the first, no to the second.

- A HAR model beat the best of three rolling windows in **all 11 markets** (QLIKE loss, each significant at 1%).
- Its RMSE was **6.5% lower on average**. It improved in 9 markets and got slightly worse in EU50 and UK100.
- In Brent, SPX500, silver and US100 it explained **about half of the variation** in next-day volatility (R² 0.51 to 0.54).
- It did **not** beat GARCH everywhere. HAR was significantly better in 4 markets (EURUSD, ETHUSD, US oil, silver), GARCH in 2 (SPX500 and US100), and 5 were too close to call.
- None of **14 tests of price direction** passed after correcting for multiple testing, so I did not build a trading strategy.

![HAR against the rolling windows and against GARCH](results/har_vs_benchmarks.png)

## Setup

| | |
|---|---|
| Data | 30-minute bars: FX, metals, oil, equity indices, crypto |
| Target | Standard deviation of the next 48 valid 30-minute returns |
| HAR | OLS on past volatility over 48, 240 and 960 returns, after removing the time-of-day pattern |
| Compared with | Rolling volatility (48, 240, 960) and a Student-t GARCH(1,1) |
| Evaluation | 192,649 out-of-sample forecasts over 12 to 28 months, models refitted every month on past data only |
| Inference | Newey-West standard errors with 47 lags, because the 48-step targets overlap |

I developed the specification on EURUSD and then applied it unchanged to the other ten markets.

## Results

Negative numbers mean HAR was better. "Best rolling" is the best of the three windows in each market, picked with hindsight, which favours the benchmark.

| Market | Forecasts | QLIKE vs best rolling | RMSE vs best rolling | QLIKE vs GARCH | p-value vs GARCH |
|---|---:|---:|---:|---:|---:|
| SPX500 | 23,062 | −0.081 | −8.0% | +0.030 | 0.019 |
| BRENT | 13,513 | −0.067 | −9.5% | −0.009 | 0.383 |
| BTCUSD | 16,893 | −0.060 | −10.4% | −0.013 | 0.253 |
| USOIL | 14,832 | −0.058 | −3.5% | −0.018 | 0.029 |
| US100 | 23,141 | −0.057 | −10.3% | +0.019 | 0.035 |
| ETHUSD | 21,734 | −0.052 | −9.2% | −0.033 | <0.001 |
| EURUSD | 15,646 | −0.041 | −7.2% | −0.020 | 0.007 |
| UK100 | 14,062 | −0.041 | +1.6% | +0.005 | 0.557 |
| EU50 | 8,654 | −0.040 | +1.3% | +0.019 | 0.166 |
| XAGUSD | 14,838 | −0.038 | −8.2% | −0.149 | <0.001 |
| XAUUSD | 26,274 | −0.033 | −7.6% | −0.015 | 0.322 |

Full numbers are in [`results/har_summary.csv`](results/har_summary.csv).

### How close were the forecasts?

R² is the share of the variation in next-day volatility that the forecast explains. The last column takes the 20% highest HAR forecasts and shows how often volatility then came out above its median.

| Market | HAR R² | GARCH R² | Best rolling R² | HAR median error | High forecast, volatility above median |
|---|---:|---:|---:|---:|---:|
| BRENT | 0.54 | 0.46 | 0.44 | 22% | 99% |
| SPX500 | 0.54 | 0.48 | 0.46 | 24% | 90% |
| XAGUSD | 0.53 | 0.44 | 0.45 | 21% | >99% |
| US100 | 0.51 | 0.43 | 0.39 | 23% | 89% |
| XAUUSD | 0.47 | 0.48 | 0.38 | 19% | 97% |
| USOIL | 0.47 | 0.32 | 0.43 | 24% | 99% |
| UK100 | 0.45 | 0.44 | 0.47 | 18% | 89% |
| EU50 | 0.34 | 0.25 | 0.36 | 20% | 86% |
| EURUSD | 0.30 | 0.16 | 0.19 | 23% | 87% |
| ETHUSD | 0.20 | −0.05 | 0.02 | 26% | 80% |

- Forecasts made one bar apart share most of their target. I score only forecasts whose targets do not overlap and average over the 48 possible starting points. That leaves 180 to 547 separate forecasts per market.
- The best rolling window beats HAR slightly in UK100 and EU50, and GARCH does in gold.
- QLIKE and R² can disagree. GARCH wins by QLIKE in SPX500 and US100, while HAR has the higher R² there, because the two measures punish errors differently.
- R² covers the whole test period, so it also rewards telling calm months from turbulent ones.
- BTCUSD is missing, because I no longer have its price file at hand.

The table comes from a full re-run of the ten markets, which gave the same HAR results as the table above to at least five digits. Full numbers are in [`results/forecast_accuracy.csv`](results/forecast_accuracy.csv).

### Price direction

Seven features and two horizons were tested only at moments when volatility was expected to be high, on ten markets. Features were screened on data up to September 2025 and checked on October to December 2025. The test clusters errors by day and uses the Benjamini-Yekutieli correction. No feature passed ([notebook 18](notebooks/18_cross_asset_volatility_gated_directional_feature_validation.ipynb)).

## Known weaknesses

- **Future trading hours.** Notebooks 09 and 10 scale the HAR and GARCH forecasts with the time-of-day pattern of the next 48 *observed* bars. The pattern is fitted on past data, but the hours of those bars are read from the future. I rebuilt HAR for ten markets with a timetable known in advance. It still beat the best rolling window in all ten at 1% ([`results/calendar_check.csv`](results/calendar_check.csv)), and its R² moved by 0.01 at most. I have not repeated this for GARCH, or for BTCUSD, which trades around the clock.
- **The markets are not independent.** SPX500 and US100, or Brent and US oil, move together, so this is not 11 separate confirmations.
- **History, not live forecasting.** All results come from past data that I have already looked at. A real test needs new data.
- **No trading value is claimed.** There are no costs, positions or profits here.

## Repository

```text
src/         data checks, features, HAR and GARCH models, evaluation
tests/       167 tests, including one that changes future returns and checks that the forecast stays the same
notebooks/   the research in order; 09 and 10 hold the main experiment
scripts/     rebuild the tables and the figure
results/     the numbers shown above
```


## Run it

```bash
pip install -r requirements.txt
```

```bash
pytest
```

The tests need no market data. I used Python 3.12.

The price files are not included, because I do not have the right to redistribute them. To repeat the study, place your own bars in `data/raw/`, with the file names listed in `src/data/registry.py`. They need a UTC `timestamp` and `open`, `high`, `low` and `close`. Run notebooks 09 and 10, and then:

```bash
python -m scripts.summarise_ledgers
```

```bash
python -m scripts.check_calendar_lookahead
```

```bash
python -m scripts.forecast_accuracy
```

Interactive charts were removed from the notebooks to keep the files small and to avoid publishing price data.

## License

The code is under the [MIT license](LICENSE).
