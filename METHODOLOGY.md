# Methodology

## 1. Information and execution timestamps

Let t denote a trading session and let `I_t` contain OHLCV observations through the
close of t. A feature vector `x_(i,t)` must be measurable with respect to `I_t`. A score
is produced after close(t); the first permitted execution price is open(t+1).

For horizon h = 5, the asset target is:

```text
r_(i,t->t+h) = open_(i,t+h+1) / open_(i,t+1) - 1
y_(i,t)       = r_(i,t->t+h) - r_(benchmark,t->t+h)
class_(i,t)   = 1[y_(i,t) > 0]
```

The final h+1 observations have missing targets and cannot enter supervised training.
Target columns are created separately and never passed to feature construction.

## 2. Causal features

For close price `P_t`, simple k-session return is `P_t / P_(t-k) - 1`. Rolling
volatility is the sample standard deviation of the last 20 one-session returns times
`sqrt(252)`. Moving-average distance is `P_t / mean(P_(t-w+1):P_t) - 1` for w in
{5, 20, 60}.

RSI uses 14-session simple rolling means of positive and negative close changes:

```text
RSI = 100 * average_gain / (average_gain + average_loss)
```

True range is the maximum of `high-low`, `abs(high-previous_close)`, and
`abs(low-previous_close)`; ATR is its 14-session rolling mean divided by current close.
Volume z-score uses only the trailing 20-session mean and sample standard deviation.
Relative return subtracts the benchmark's trailing five-session return. Market state is
the benchmark's close distance from its 60-session moving average.

Every rolling feature uses a full warm-up window. Missing warm-up values stay missing.

## 3. Phase 1 signal and portfolio

The final observed session in each `W-FRI` period is a signal date. Investable names are
ranked by their trailing 20-session return. The highest K finite scores receive equal
weights, subject to a maximum single-name weight. Any unallocated weight remains cash;
the implementation is long-only and does not borrow.

At each open, existing holdings first earn their prior-open-to-current-open returns and
weights drift. A pending close(t) signal then trades at open(t+1), deducts costs, and
sets the new target weights. Missing held-asset prices stop the run.

## 4. Transaction costs

For target-weight change `delta_w`:

```text
buy_turnover  = sum(max(delta_w, 0))
sell_turnover = sum(max(-delta_w, 0))
commission    = (buy_turnover + sell_turnover) * commission_rate
sell_tax      = sell_turnover * sell_tax_rate
slippage      = (buy_turnover + sell_turnover) * slippage_rate
```

The total fraction is deducted from equity on the execution date. This proportional
model is transparent but intentionally does not claim to reproduce actual fills.

## 5. Metrics

- Total return: final equity / initial equity - 1.
- CAGR: annualized compounded return using 252 sessions per year.
- Annualized volatility: sample daily-return standard deviation times `sqrt(252)`.
- Sharpe: annualized arithmetic mean excess return / annualized volatility.
- Sortino: annualized mean excess return / annualized downside RMS deviation.
- Maximum drawdown: minimum of equity / running maximum - 1.
- Calmar: CAGR / absolute maximum drawdown.
- Win rate: fraction of non-zero daily returns greater than zero.
- Turnover: sum of buy and sell target-weight changes.
- Exposure: average sum of long weights.
- Number of trades: count of name weights changed at rebalances.

The benchmark is the open-to-open growth of one unit in 0050 without modeled costs. It
is a comparison series, not a claim that the benchmark is freely tradable at that path.

## 6. Implemented walk-forward validation protocol

Observations are split chronologically, never randomly. The first model fit receives 504
dates. Six dates are purged between its last training signal and the first prediction:
for a five-session open(t+1)-to-open(t+6) label, this ensures every training exit precedes
the prediction period. Each model then predicts 63 dates, expands its training history,
and is rebuilt from scratch. Logistic scaling is fitted inside that fold's Pipeline.

The 33 prediction folds are partitioned into 26 development folds and the final seven
sequential test folds beginning 2024-11-06. Model types, features, and parameters were
fixed before reporting test results. Earlier test labels can enter later expanding fits
only after their target horizon has elapsed, matching an online scheduled-retraining
process. Fold accuracy, ROC AUC, Brier score, and Logistic coefficients are retained.

No best model is selected from the test. Both ML baselines and momentum are reported,
including underperformance. Any future parameter or feature change creates a new research
hypothesis and requires a new untouched period rather than rewriting this result.
