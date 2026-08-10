# Implementation Plan

## Phase 0 — environment and design ✅

Create an independent `src`-layout package, typed YAML configuration, Ubuntu CI,
offline commands, and explicit conventions for signal time, execution time, and data
validation.

## Phase 1 — executable MVP ✅

Use deterministic correlated OHLCV fixtures to exercise causal feature generation,
next-open targets, weekly momentum selection, capped long-only weights, Taiwan-style
proportional costs, open-to-open accounting, metrics, plots, and regression tests.

## Phase 2 — real-data research ✅

Cached public Taiwan-equity data in Parquet, froze the dated universe/config, ran 33
purged expanding-window Logistic Regression and HistGradientBoosting folds, and reported
the final seven-fold sequential test without selecting or retuning a winner.

## Phase 3 — job-facing documentation ✅

Replaced placeholder research text with clearly dated real-data results and completed the
methodology, limitations, resume, bilingual interview material, and code walkthrough.

## Phase 4 — publication

Only after review: make intentional commits, create a new public GitHub repository,
and push. No remote operation is part of Phases 0–3.
