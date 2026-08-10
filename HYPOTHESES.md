# Hypothesis Registry

## H-001 — Lower rebalance frequency

- **Registered after observing:** high turnover in the original weekly strategies.
- **Hypothesis:** monthly 20-day-momentum rebalancing reduces two-way turnover and modeled
  costs versus weekly rebalancing while retaining enough ranking information to justify
  a future confirmatory test.
- **Development interval:** 2018-02-02 to 2024-11-05.
- **Frozen final test:** 2024-11-06 onward is excluded from this exploratory comparison.
- **Rules held constant:** static universe, Top-5, 20% cap, next-open execution, commission,
  sell tax, slippage, and momentum feature.
- **Confirmation rule:** do not reuse the existing final test. Confirmation requires data
  after 2026-08-10 or a separately acquired untouched dataset.
- **Development evidence:** weekly rebalancing returned 48.53% with turnover 253.68 and
  Sharpe 0.395; monthly returned 112.03% with turnover 114.31 and Sharpe 0.659. Monthly
  frequency reduced two-way turnover by 54.9% and the sum of modeled per-rebalance cost
  fractions by 55.0%. Both remained below the development-period 0050 return of 179.88%.
- **Status:** exploratory evidence supports lower turnover, but the hypothesis is
  unconfirmed. No existing final-test observation was used.
