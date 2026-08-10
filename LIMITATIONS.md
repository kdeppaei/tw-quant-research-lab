# Limitations

1. **Daily public OHLCV is not HFT or order-book data.** It contains no quoted spread,
   depth, order imbalance, queue position, or event-time latency. This project cannot
   support HFT or execution-quality claims.
2. **The planned demonstration universe is static.** Choosing currently liquid/listed
   names creates survivorship and delisting bias. A production study needs dated
   constituents, corporate actions, and delisted securities.
3. **Yahoo is convenient, not exchange-grade.** The downloader applies Yahoo's
   adjusted-close factor consistently to OHLC, but observations can still be missing,
   revised, duplicated, or affected by ticker/corporate-action mapping. Volume is not
   adjusted, and the cache has not been independently reconciled to TWSE data.
4. **A backtest is not live trading.** The proportional cost model omits minimum
   commission, broker discounts, board lots, daily price limits, partial fills, market
   impact, capacity, rejects, and operational failures.
5. **Synthetic Phase 1 results have no market meaning.** They test software paths and
   accounting invariants only.
6. **Static parameters invite data snooping.** Trying many features, universes, dates,
   labels, or models increases false discoveries even if only the best result is shown.
   Phase 2 must record all trials and preserve a final untouched test period.
7. **Classification accuracy is not portfolio utility.** Ranking stability, turnover,
   calibration, capacity, tail losses, and costs can dominate a headline score.
8. **Associations are not causes.** Any feature coefficient or importance describes a
   fitted predictive relationship under the sample and model, not an economic causal
   mechanism.
9. **Regimes change.** Taiwan market structure, tax, tick sizes, liquidity, constituents,
   and participant behavior can invalidate relationships and cost assumptions.
10. **No profit guarantee.** Sample and backtest results must never be represented as a
    promise, stable alpha, price forecast, or personalized investment advice.

## Result-specific caution

The fixed final test covered a strong market period in which 0050 gained 117.11%. All
three strategies gained less. Logistic test ROC AUC was below 0.5 and the nonlinear model
was only slightly above 0.5. These results do not establish persistent alpha, and the
short final test plus static universe makes regime and selection uncertainty substantial.
