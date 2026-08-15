# Taiwan Equity Quantitative Research Lab

A small, testable Python research pipeline for Taiwan equities. The project focuses on
time-index correctness, reproducibility, and transaction-cost-aware backtesting rather
than a trading UI or claims of predictive profit.

[![CI](https://github.com/kdeppaei/tw-quant-research-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/kdeppaei/tw-quant-research-lab/actions/workflows/ci.yml)
[![Live App](https://img.shields.io/badge/Live%20App-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://tw-quant-research-lab.streamlit.app/)

**Live research dashboard:** [tw-quant-research-lab.streamlit.app](https://tw-quant-research-lab.streamlit.app/)

![Taiwan Equity Quantitative Research Lab dashboard](docs/images/dashboard.jpg)

_The public Streamlit dashboard exposes the selected strategy, evaluation window, benchmark-relative metrics, drawdown, and turnover from tracked derived artifacts._

> 繁體中文摘要：本專案以台股日線 OHLCV 示範從資料驗證、因果特徵、次日執行、
> 每週選股到含成本回測的完整流程。Phase 1 使用合成資料驗證工程正確性，不代表真實績效。

## Motivation and job relevance

This portfolio project is designed around the practical overlap between a Taiwan-equity
quantitative researcher and a junior quantitative trader: Python/Pandas data work,
statistical discipline, time-series validation, Linux-friendly automation, tests, and
backtests that do not ignore implementation costs. The architecture is deliberately
compact enough for its author to explain module by module in an interview.

## Research question

Can features built entirely from price and volume information available by close(t)
improve the ranking of liquid Taiwan-listed stocks by their next five-session excess
return versus 0050?

The intended real-data universe is 10–30 liquid listed stocks plus a configurable
benchmark. Phase 1 uses nine correlated synthetic series only to test the machinery.

## Current status

| Phase | Status | Scope |
|---|---|---|
| 0 | Complete | Independent Git repo, package/config/CI skeleton |
| 1 | Complete | Offline data, features, targets, momentum, costs, backtest, metrics, tests |
| 2 | Complete | Dated real-data cache, purged walk-forward ML, fixed final test |
| 3 | Complete | Research report, limitations, resume, interview notes, code walkthrough |
| 4 | Complete | Public GitHub repo, CI, offline HTML, and Streamlit deployment |

## Architecture and data flow

```mermaid
flowchart LR
    C["Typed config"] --> D["Validated OHLCV panel"]
    D --> F["Causal features at close(t)"]
    F --> V["Purged walk-forward validation"]
    V --> S["Weekly scores"]
    S --> E["Next-open execution"]
    E --> B["Portfolio accounting + costs"]
    B --> R["Metrics, reports, dashboard"]
    T["No-lookahead and cost tests"] -. guard .-> F
    T -. guard .-> B
```

```text
src/tw_quant_lab/
├── config.py       typed YAML configuration
├── data.py         ticker normalization, validation, cache, synthetic/Yahoo loaders
├── features.py     causal OHLCV features
├── targets.py      next-open forward excess-return target
├── validation.py   chronological and expanding-window splitters
├── models.py       Logistic and HistGradientBoosting factories
├── portfolio.py    Top-K weights and proportional costs
├── backtest.py     delayed-execution portfolio simulation
├── metrics.py      return, risk, activity, and benchmark statistics
├── reporting.py    CSV/JSON/PNG/Markdown artifacts
├── dashboard.py    shared dashboard data loader + static HTML builder
├── performance.py  DuckDB/Arrow query path and artifact versioning
├── async_jobs.py   bounded background Monte Carlo worker registry
├── security.py     production-safe error references and server-side diagnostics
├── streamlit_runtime.py  data/resource cache boundaries
└── streamlit_ui.py interactive research dashboard and period analytics
```

## 60-second interview walkthrough

- **Problem:** build a Taiwan-equity research pipeline without look-ahead leakage, impossible close-price fills, or cost-free performance claims.
- **Decision:** every feature stops at `close(t)`, orders fill no earlier than `open(t+1)`, and walk-forward folds purge six sessions so five-session targets cannot cross a boundary.
- **Evidence:** CI runs 28 offline tests; the dated research panel contains 54,076 OHLCV rows and 2,575 aligned sessions, with a predeclared final sequential test.
- **Engineering judgment:** the ML models underperformed 0050 in the fixed test, and the repository reports that result instead of tuning after the fact. Daily OHLCV also cannot model spreads, queues, or market impact, so the project makes no live-trading claim.
- **Follow-up:** validate the registered lower-turnover hypothesis on genuinely new post-2026-08-10 data rather than reusing the frozen test.

## Quick start on Ubuntu / WSL

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
make test
make data
make experiment
make report
make dashboard
```

Equivalent commands when `make` is unavailable:

```bash
python -m ruff check .
python -m pytest
python -m tw_quant_lab.cli_data --source sample
python -m tw_quant_lab.cli_experiment
python -m tw_quant_lab.cli_report
python -m tw_quant_lab.cli_dashboard
```

The final command creates a self-contained dashboard at
`reports/dashboard/index.html`. Double-click that file; it needs no web server, CDN, or
network connection. Its strategy selector, KPI cards, equity/benchmark chart, drawdown,
monthly turnover, and return table are rendered from embedded experiment data.

For an interactive UI with strategy selection, date-range filtering, recalculated period
metrics, charts, and CSV export, install the UI extra and launch Streamlit:

```bash
python -m pip install -e ".[ui]"
tw-quant-ui --input reports/real_data_generated
```

Use `tw-quant-ui --input reports/generated` for the deterministic synthetic demo. Open
`http://localhost:8501` if the browser does not open automatically. The equivalent Make
targets are `make ui` and `make ui-real`.

The Community Cloud entry point is the root `streamlit_app.py`; its minimal deployment
dependencies are in `requirements.txt`. The public app includes only derived daily
portfolio-equity artifacts under `reports/real_data_generated` so it can reproduce the
dashboard view without downloading prices. Raw OHLCV and model research panels remain
excluded from Git.

The UI now caches versioned research artifacts, renders large daily tables through
Apache Arrow, includes a non-blocking background Monte Carlo example, masks production
exceptions, and disables Streamlit usage telemetry. Self-hosted frontend and reverse
proxy templates are documented in [ENTERPRISE_DEPLOYMENT.md](ENTERPRISE_DEPLOYMENT.md).
Streamlit Community Cloud owns its outer HTML shell, so its platform GTM/Segment loader
and module preloads cannot be replaced from this repository.

Real Yahoo download is an explicit, networked operation and is not used by CI. The
walk-forward command is local-only after the Parquet cache exists:

```bash
python -m tw_quant_lab.cli_data --config configs/real_data.yaml --source yahoo
python -m tw_quant_lab.cli_walk_forward --config configs/real_data.yaml
python -m tw_quant_lab.cli_dashboard \
  --input reports/real_data_generated \
  --output reports/dashboard/real.html
```

## Feature definitions

All features at date t use observations no later than close(t). Initial rolling windows
remain missing; they are never filled with zero.

| Group | Features |
|---|---|
| Returns | 1-, 5-, and 20-session close returns |
| Risk | 20-session annualized volatility; 14-session ATR / close |
| Trend | close distance from MA5, MA20, and MA60 |
| Momentum | 14-session RSI |
| Volume | 5-session volume change; 20-session volume z-score |
| Relative/market | 5-session return minus 0050; 0050 distance from MA60 |

## Target and execution convention

For a signal formed after close(t), the earliest permitted fill is open(t+1). With a
five-session horizon, the target return is `open(t+6) / open(t+1) - 1`; benchmark return
over the same timestamps is subtracted to form excess return, and its sign forms the
classification label. This avoids an impossible fill at close(t).

The Phase 1 baseline ranks 20-session momentum each week's final session, executes the
Top-3 equal-weight portfolio next session, caps each name at 35%, and allows residual
cash. Buy-and-hold 0050 is reported as the benchmark.

## Walk-forward design

The real run begins with 504 training sessions, purges six sessions so no five-session
target crosses the prediction boundary, predicts 63 sessions, then expands and refits.
Scaling for Logistic Regression is inside each fold's scikit-learn `Pipeline`. The run
produced 33 chronological folds: 26 development folds and a predeclared final seven-fold
sequential test. Logistic Regression and HistGradientBoosting settings were fixed before
test reporting; the test did not select a winner or trigger parameter changes.

## Transaction-cost assumptions

The baseline config charges 14.25 bps commission on buys and sells, 30 bps Taiwan stock
transaction tax on sells, and 5 bps slippage on both directions. TWSE states that stock
commission schedules are broker-set and identifies 0.1425% as the notification threshold;
general stock sales are taxed at 0.3%. See the [TWSE investing guide](https://www.twse.com.tw/en/about/company/guide.html)
and [Ministry of Finance tax guidance](https://www.etax.nat.gov.tw/etwmain/tax-info/understanding/tax-knowledge/rwG2M1N).
These illustrative rates do not model broker discounts, minimum fees, price limits, board
lots, market impact, or the lower ETF sell-tax rate.

## Actual generated Phase 1 result

The following numbers were produced on 2026-08-10 by the tracked deterministic
synthetic configuration (4,680 rows; seed 42). They validate accounting and report
generation only—**they are not Taiwan-equity performance evidence**.

| Metric | Generated value |
|---|---:|
| Total return | 1.35% |
| Benchmark total return | -5.52% |
| CAGR | 0.65% |
| Annualized volatility | 15.09% |
| Sharpe ratio | 0.118 |
| Sortino ratio | 0.169 |
| Maximum drawdown | -13.67% |
| Calmar ratio | 0.048 |
| Win rate (non-zero daily returns) | 50.51% |
| Sum of two-way turnover | 54.983 |
| Average exposure | 95.19% |
| Number of changed name-weights | 377 |
| Sum of per-rebalance cost fractions | 18.68% |

Run the commands above to recreate `reports/generated/metrics.json`, CSV tables, charts,
and the generated report. The directory is ignored because all outputs are reproducible.

## Actual generated Phase 2 results

Yahoo adjusted daily OHLCV was downloaded for 0050 plus 20 static, currently liquid
listed stocks. The cache contains 54,076 rows from 2016-01-04 through 2026-08-10; calendar
alignment retained 2,575 common sessions. The common portfolio evaluation begins
2018-02-02. Results include costs and use the same Top-5, 20%-cap long-only rule.

### Full sequential walk-forward

| Strategy | Total return | CAGR | Sharpe | Max drawdown | Benchmark return |
|---|---:|---:|---:|---:|---:|
| Momentum | 225.71% | 15.51% | 0.715 | -34.15% | 532.55% |
| Logistic Regression | -2.06% | -0.25% | 0.106 | -57.98% | 532.55% |
| HistGradientBoosting | -28.17% | -3.96% | -0.070 | -63.20% | 532.55% |

### Fixed final sequential test: 2024-11-06 to 2026-08-10

| Strategy | Total return | CAGR | Sharpe | Max drawdown | Benchmark return |
|---|---:|---:|---:|---:|---:|
| Momentum | 110.62% | 55.69% | 1.467 | -19.50% | 117.11% |
| Logistic Regression | 70.10% | 37.12% | 1.121 | -27.02% | 117.11% |
| HistGradientBoosting | 38.82% | 21.53% | 0.784 | -27.06% | 117.11% |

Mean test ROC AUC was 0.489 for Logistic Regression and 0.520 for
HistGradientBoosting. Every strategy underperformed 0050 in the fixed test. The evidence
therefore does **not** show that these OHLCV features improved ranking reliably. High
turnover and modeled costs materially weakened the ML portfolios; no parameter was
changed after seeing the test.

### Registered follow-up hypothesis

Because weekly turnover was high, `HYPOTHESES.md` registers a slower-rebalance study.
Using development data only (ending before 2024-11-06), monthly momentum reduced turnover
by 54.9% and modeled cost fractions by 55.0% versus weekly momentum, while improving the
development return from 48.53% to 112.03%. Both rules still lagged 0050's 179.88% return.
This is exploratory evidence only: the frozen final test was not reused, and confirmation
requires data after 2026-08-10 or a separate untouched dataset.

## Leakage prevention and tests

- Features use trailing `pct_change`, `rolling`, and current/past data only.
- The target begins at the next open and is never a feature.
- Signals execute at least one observed bar later.
- Calendar coverage is reported; isolated incomplete sessions are removed across all
  symbols, and low-coverage symbols or remaining missing prices fail validation.
- Costs are deducted on every rebalance and tested numerically.
- `test_no_lookahead.py` changes every future OHLCV value and verifies that past
  features and momentum scores remain byte-for-byte equivalent.
- CI runs ruff, 28 offline tests, and a no-network smoke experiment that also builds the
  standalone dashboard on `ubuntu-latest`.

## Reproducibility

The synthetic generator, universe, dates, seed, cost assumptions, portfolio rules, and
output directory are in `configs/baseline.yaml`; the dated real run is frozen in
`configs/real_data.yaml`. Generated/raw market data is ignored, while run manifests retain
the exact period and metrics locally. See [METHODOLOGY.md](METHODOLOGY.md) for formulas,
[LIMITATIONS.md](LIMITATIONS.md) for caveats, and [CODE_WALKTHROUGH.md](CODE_WALKTHROUGH.md)
for an interview-oriented module tour.

## Disclaimer

This is an educational research project, not investment advice or an offer to trade.
Backtests are not live results and do not guarantee future returns. Daily public OHLCV
does not provide an order book, bid-ask quotes, queue position, or HFT capability. No
causal claim is made from predictive association.
