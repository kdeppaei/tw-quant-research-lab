# Interview Notes

## 60-second introduction — 中文

這個專案是我為台股量化研究建立的可重現 Python 流程。它從 OHLCV 驗證開始，計算只使用
當時資訊的報酬、波動、均線、RSI、ATR、成交量與相對 0050 特徵，再於每週收盤後排序股票，
最早在下一交易日開盤建立 Top-K 多頭組合。回測會處理權重漂移、現金、手續費、賣出交易稅、
滑價、turnover、回撤與 benchmark。Phase 1 用合成資料驗證工程，Phase 2 再用 0050 與 20 檔
台股完成 33 期 expanding-window，其中最後 7 期固定為 test。結果顯示 Logistic 與非線性模型
AUC 約在 0.5，三個策略都落後 0050；所以我的結論不是找到獲利模型，而是目前 OHLCV 特徵
沒有證明可改善排序。最重要的測試是修改未來資料後，歷史特徵和訊號完全不變。

## 60-second introduction — English

I built a reproducible Taiwan-equity research pipeline in Python. It validates long-form
OHLCV data, creates causal return, volatility, trend, RSI, ATR, volume, and benchmark-
relative features, then ranks stocks after the weekly close and executes a capped Top-K
long-only portfolio no earlier than the next open. The backtest accounts for weight
drift, cash, commission, Taiwan sell tax, slippage, turnover, drawdown, and a 0050
benchmark. I first used deterministic synthetic data to prove the software and then ran
33 purged expanding folds on 20 static Taiwan stocks plus 0050, reserving the final seven
folds as a sequential test. Logistic and nonlinear AUC stayed near 0.5, and all three
portfolios underperformed 0050. My conclusion is therefore that the current OHLCV
features did not demonstrate a reliable ranking edge. A regression test also mutates all
future data and proves past features and signals do not move.

## Core explanations

### Why not randomly split a time series?

A random split lets later regimes and overlapping future information influence training
for earlier observations. It also produces an evaluation sequence that cannot occur in
deployment. Chronological expanding windows reproduce the direction of information flow.

### How is look-ahead bias prevented?

Features use trailing operations through close(t), targets live in a separate table, a
signal at close(t) executes at open(t+1), preprocessing is fitted inside each training
window, and a regression test changes future OHLCV while requiring past features and
signals to remain identical.

### Why include transaction costs?

Cross-sectional rankings can create high turnover. A small apparent gross edge can be
fully consumed by commissions, Taiwan sell tax, slippage, and market impact. Cost-aware
results expose whether the signal survives a plausible implementation model.

### Limits of Sharpe and maximum drawdown

Sharpe compresses the return distribution into mean and volatility, treats upside and
downside variation similarly, and is unstable with autocorrelation or non-normal tails.
Maximum drawdown is one path-dependent historical episode; it says little about an
unseen worse drawdown and depends strongly on sample start/end dates.

### Why can public OHLCV not support an HFT claim?

Daily bars aggregate away quotes, trades, order priority, spread, depth, cancellations,
latency, and microsecond event ordering. They can support daily systematic research, not
order-book signals or high-frequency execution research.

### How would I investigate model decay?

First separate data-pipeline failures from signal decay. Check missingness, ticker and
corporate-action changes, feature distributions, prediction calibration, turnover/costs,
sector and regime exposures, and per-fold performance. Reproduce the last known-good
run, change one hypothesis at a time, and keep the test period out of redesign decisions.

### How do I interpret the actual result?

Positive test returns occurred during a period when 0050 gained even more. The relevant
comparison is excess performance, not whether the equity curve ended above one. Logistic
test AUC below 0.5 and nonlinear AUC only slightly above 0.5 provide no stable ranking
evidence. High turnover further reduced implementation quality. I would preserve this
test as a negative result and evaluate any new hypothesis on a new untouched period.

## Likely technical questions and reference answers

1. **What is the unit of one observation?** A symbol-date row whose features are known
   after that date's close; execution is at the next open.
2. **Why use open(t+1) in the target?** A close(t) feature is not fully known early enough
   to guarantee a close(t) fill. The next open enforces an actionable delay.
3. **Why leave rolling warm-up rows missing?** Zero is an economic value, not “unknown.”
   Models should drop or explicitly handle incomplete observations after splitting.
4. **How is benchmark-relative return defined?** Asset and 0050 returns use the same
   entry/exit timestamps; benchmark return is subtracted from asset return.
5. **What does two-way turnover mean?** The sum of absolute buy and sell weight changes.
   Rotating 50% from A to B creates 100% two-way turnover.
6. **Why is sell tax asymmetric?** The configured Taiwan stock transaction tax is
   charged only on the sold notional, while commission and slippage apply both ways.
7. **Why put StandardScaler in a Pipeline?** Calling `fit` on each training fold estimates
   scaling parameters from that fold only and prevents full-sample preprocessing.
8. **Why use Logistic Regression first?** It is a stable, transparent baseline whose
   coefficients and calibration are easier to diagnose before adding nonlinearity.
9. **What does HistGradientBoosting add?** Nonlinear interactions and thresholds, at the
   cost of harder interpretation and greater overfitting risk; it must beat the simple
   baseline out of sample after costs.
10. **How should models be selected?** Freeze candidate features/models, compare them on
    chronological validation folds, document all trials, then evaluate once on the final
    untouched test period.
11. **What is survivorship bias here?** A present-day static universe omits delisted or
    formerly illiquid firms, so its historical opportunity set is unrealistically clean.
12. **Why compare with buy-and-hold?** A strategy should be judged against a simple,
    investable alternative; otherwise market beta can be mistaken for stock-selection
    skill.
