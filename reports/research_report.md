# Taiwan Equity Quantitative Research Report

## Executive conclusion

The implemented OHLCV feature set did **not** demonstrate a reliable improvement in
Taiwan-equity ranking. Across the final seven sequential test folds, Logistic Regression
had mean ROC AUC 0.489 and HistGradientBoosting had 0.520. Momentum, Logistic, and the
nonlinear model all underperformed buy-and-hold 0050 after modeled costs. The correct
conclusion is a negative research result, not a profitable strategy claim.

## Frozen run

| Item | Value |
|---|---|
| Data source | Yahoo chart daily OHLCV with Yahoo adjustment factor |
| Raw range | 2016-01-04 to 2026-08-10 |
| Universe | 0050 benchmark + 20 static listed stocks |
| Raw rows | 54,076 |
| Common sessions | 2,575; one incomplete union session removed |
| Common evaluation | 2018-02-02 to 2026-08-10 |
| Final test | 2024-11-06 to 2026-08-10; seven folds |
| Target | five-session excess return sign, open(t+1) to open(t+6) |
| Portfolio | weekly Top-5, equal 20%, long-only |
| Costs | 14.25 bps commission, 30 bps sell tax, 5 bps slippage |

## Full sequential walk-forward results

| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| Momentum | 225.71% | 15.51% | 24.32% | 0.715 | -34.15% | 313.56 |
| Logistic Regression | -2.06% | -0.25% | 23.27% | 0.106 | -57.98% | 597.30 |
| HistGradientBoosting | -28.17% | -3.96% | 22.23% | -0.070 | -63.20% | 540.23 |
| 0050 benchmark | 532.55% | — | — | — | — | — |

Momentum produced a positive return but captured much less than the benchmark. The ML
portfolios traded substantially more and did not convert probability rankings into useful
net portfolio performance.

## Fixed final sequential test

| Strategy | Total return | CAGR | Volatility | Sharpe | Max drawdown | Benchmark |
|---|---:|---:|---:|---:|---:|---:|
| Momentum | 110.62% | 55.69% | 34.19% | 1.467 | -19.50% | 117.11% |
| Logistic Regression | 70.10% | 37.12% | 33.05% | 1.121 | -27.02% | 117.11% |
| HistGradientBoosting | 38.82% | 21.53% | 30.97% | 0.784 | -27.06% | 117.11% |

Positive returns during this strong benchmark period do not imply alpha. Excess total
returns were -6.49, -47.01, and -78.29 percentage points respectively.

## Classification diagnostics

| Model | Development AUC | Test AUC | Development accuracy | Test accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.501 | 0.489 | 51.55% | 53.02% |
| HistGradientBoosting | 0.511 | 0.520 | 51.32% | 54.83% |

Accuracy near 50% and AUC near 0.5 indicate weak ranking information. The nonlinear
model's small test AUC improvement is insufficient evidence with only seven folds and no
correction for repeated research choices.

## Leakage and execution controls

- Features at t use data available by close(t); rolling warm-up values stay missing.
- Targets begin at open(t+1) and end at open(t+6).
- Six dates are purged between training signals and each prediction window.
- A fresh scaler/model is fitted within each expanding fold.
- Weekly weights execute at the next observed open and pay costs on every change.
- Missing calendar observations are not filled with zero.
- The final seven folds were reported without selecting or retuning a model.

## Interpretation and next research questions

The most important observed problem is weak model discrimination combined with high
turnover. Before adding complexity, a new study should investigate label stability,
sector/size neutrality, slower rebalance schedules, ranking calibration, and dated
universe construction. These are new hypotheses; they must not be tuned against the
existing final test and then presented as confirmation.

Generated CSV/JSON/PNG artifacts and the Parquet research panel are stored locally under
`reports/real_data_generated/`. They remain ignored because market data and deterministic
derived artifacts should not be committed.
