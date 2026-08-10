# Code Walkthrough for Interviews

這份導讀的目標不是背程式碼，而是能用「輸入、時間索引、防護、輸出」四個角度解釋每個模組。

## Five-minute demo route

1. 先開 `configs/real_data.yaml`：說明研究問題已被凍結成股票池、benchmark、horizon、
   成本、Top-K 與 walk-forward window，而不是跑完後才挑參數。
2. 看 `features.py` 與 `targets.py`：指出 feature 只到 close(t)，target 從 open(t+1)
   開始；這是防 look-ahead 的核心。
3. 看 `models.py::walk_forward_predict`：每個 fold 建立新 estimator、保留六個交易日
   purge gap、只用過去 target，StandardScaler 位於 Logistic Pipeline 內。
4. 看 `backtest.py::run_backtest`：持倉先獲得 open-to-open return，close(t) 的 pending
   target 到 open(t+1) 才交易，成本於交易時扣除。
5. 最後打開 `reports/research_report.md`：主動說明兩個 ML baseline 沒有可靠 AUC，所有
   策略都落後 0050，因此結論是「目前特徵沒有證明可改善選股」，不是「找到獲利模型」。

## End-to-end timeline

```text
session t open ── existing portfolio earns prior-open → current-open return
       t close ── OHLCV becomes available; calculate x(i,t); create weekly score
session t+1 open ── execute new weights; deduct commission, sell tax, slippage
       ...
session t+6 open ── supervised 5-session target ends
```

The six-session purge between the final training signal date and the first prediction
date prevents a training label whose exit price belongs to the prediction period.

## Module-by-module explanation

### `config.py`

- **Input:** YAML dictionaries.
- **Responsibility:** Convert research assumptions into frozen dataclasses; reject unknown
  top-level sections instead of silently ignoring typos.
- **Interview point:** One config reproduces the synthetic smoke run; another fixes the
  real-data universe and an exclusive data end date.

### `data.py`

- **Input:** synthetic settings, local CSV/Parquet, or an explicit Yahoo network request.
- **Responsibility:** normalize `.TW`/`.TWO`, validate OHLC relationships, reject duplicate
  symbol-dates, apply Yahoo adjusted-close factors to all OHLC fields, and cache Parquet.
- **Coverage policy:** `align_complete_calendar` reports each symbol's union-calendar
  coverage. Isolated asynchronous dates are removed for every symbol; missing prices are
  never converted to zero return. Low-coverage symbols fail the run.
- **Interview point:** The real run found one incomplete union session and retained 2,575
  common sessions across 21 symbols.

### `features.py`

- **Input:** validated long OHLCV.
- **Output:** one symbol-date row containing 13 causal features.
- **Causality:** `pct_change` and `rolling` look backward; benchmark features are joined by
  the same date; warm-up rows remain `NaN`.
- **Interview point:** Current close is allowed because the signal is formed after close,
  but it forces execution to wait until the next bar.

### `targets.py`

- **Input:** validated opens and a five-session horizon.
- **Output:** asset forward return, same-window excess return versus 0050, and binary sign.
- **Formula:** `open(t+6) / open(t+1) - 1` for `h=5`.
- **Interview point:** A common shortcut, `close(t+5)/close(t)`, would embed an unavailable
  close(t) fill when features are also computed at close(t).

### `validation.py`

- **Responsibility:** support a simple chronological train/validation/test split and a
  reusable expanding-window splitter without shuffle.
- **Interview point:** Random splitting would allow later market regimes into training and
  would not reproduce the direction in which information arrives.

### `models.py`

- **Baselines:** scaled Logistic Regression and HistGradientBoostingClassifier.
- **Walk-forward:** use at least 504 training dates, purge six dates, predict 63 dates, then
  expand and refit. Predictions are probabilities used for cross-sectional ranking.
- **Diagnostics:** fold accuracy, ROC AUC, Brier score, and standardized Logistic
  coefficients are stored. The last 20% of folds are labeled test by the orchestrator.
- **Actual evidence:** Logistic mean test AUC was about 0.489; HistGradientBoosting was
  about 0.520. Neither supports a stable predictive-edge claim.

### `portfolio.py`

- **Construction:** rank finite scores, select five, assign 20% each, remain long-only,
  and allow cash when fewer valid names exist.
- **Costs:** commission and slippage apply to buy plus sell turnover; stock transaction tax
  applies only to sells.
- **Interview point:** A 50% rotation from A into B creates 100% two-way turnover.

### `backtest.py`

- **Input:** complete aligned open prices and a sparse weekly score matrix.
- **Accounting:** holdings drift with open-to-open returns; pending weights trade at the
  next open; proportional costs reduce equity; cash earns zero.
- **Failure policy:** unknown score symbols and incomplete panels raise errors.
- **Interview point:** `trade_count` means changed name weights, not exchange order count.

### `metrics.py`

- **Output:** total return, CAGR, volatility, Sharpe, Sortino, drawdown, Calmar, win rate,
  two-way turnover, exposure, changed weights, costs, and benchmark comparison.
- **Interview point:** Sharpe is unstable under non-normal/autocorrelated returns; maximum
  drawdown is one path-dependent historical event.

### `reporting.py`

- **Output:** exact JSON/CSV tables plus equity, drawdown, costs, fold AUC, and Logistic
  coefficient figures using a headless Matplotlib backend.
- **Interview point:** Raw generated artifacts are ignored because they are reproducible;
  the tracked research report contains the dated conclusions without committing market
  data.

### CLI modules

- `cli_data`: explicit offline synthetic or networked real-data acquisition.
- `cli_experiment`: deterministic Phase 1 engineering smoke run.
- `cli_walk_forward`: real panel, two walk-forward models, common-period backtests, fixed
  final test, manifest, and comparisons.
- `cli_report`: regenerate Phase 1 presentation artifacts from saved tables.

## Commands to demonstrate

```bash
# Always-safe offline verification
python -m ruff check .
python -m pytest
python -m tw_quant_lab.cli_data --source sample
python -m tw_quant_lab.cli_experiment

# Explicit network/cache step
python -m tw_quant_lab.cli_data --config configs/real_data.yaml --source yahoo

# Uses only the local Parquet cache after download
python -m tw_quant_lab.cli_walk_forward --config configs/real_data.yaml
```

## Questions to ask yourself before the interview

1. Can I draw the t-close → t+1-open → t+6-open timeline without notes?
2. Can I explain why the purge is six dates rather than five?
3. Can I distinguish turnover, changed weights, and actual broker order count?
4. Can I explain why a positive strategy return still underperformed the benchmark?
5. Can I say clearly why AUC near 0.5 makes the negative ML result valuable?
6. Can I identify where static-universe survivorship bias enters?
7. Can I explain what Yahoo's adjusted-close factor fixes and what it does not fix?
8. Can I name the additional data needed for order-book or execution research?
