# Enterprise Streamlit deployment and performance patterns

## Platform boundary

The public app runs on Streamlit Community Cloud. Its outer HTML shell, versioned
`/-/build/assets/` bundle names, module preloads, Google Tag Manager, and Segment loader
are owned by the platform. Repository code cannot remove or replace those elements.

`deploy/web/index.html` is therefore a self-hosted/custom-frontend build template, not a
drop-in override for Community Cloud. During a controlled frontend build, replace the
asset tokens with the exact versioned bundle paths and replace `__ENABLE_TELEMETRY__`
with the literal `true` or `false`. Secure production builds should use `false` and empty
GTM/Segment keys. Resource hints are stored in an inert `<template>` and are activated
only after the flag is true, preventing even an unnecessary DNS connection when
telemetry is disabled.

Only the bootstrap bundles are preloaded: `index`, `streamlitAppContext`, `routes`, and
`schemas`. Error pages, modals, login UI, icons, and other route-level chunks remain lazy.

## Streamlit data and resource caches

`src/tw_quant_lab/streamlit_runtime.py` defines the production cache boundaries:

- dashboard artifacts use `st.cache_data` with a 15-minute TTL, a bounded entry count,
  and a file metadata fingerprint so a changed CSV/JSON/Parquet file invalidates early;
- DuckDB time-window queries use a five-minute data cache and return Apache Arrow tables;
- the thread-safe background job manager uses `st.cache_resource`, so the executor is
  not rebuilt on every widget rerun.

For a production database pool or model, use the same resource pattern and make the
returned object thread-safe because it is shared by sessions:

```python
import streamlit as st
from sqlalchemy import create_engine
import joblib

@st.cache_resource
def database_pool(dsn: str):
    return create_engine(dsn, pool_size=10, max_overflow=20, pool_pre_ping=True)

@st.cache_resource
def model_instance(model_path: str, model_version: str):
    # model_version deliberately participates in the cache key.
    return joblib.load(model_path)
```

Never place credentials in cached return data or cache untrusted pickle content. Use
Streamlit secrets or an external secret manager for the DSN.

## Arrow and DuckDB

The visible daily-observation table uses Streamlit's Arrow transport from a final Pandas
UI slice. Direct `pyarrow.Table` rendering is avoided because the deployed Streamlit 1.61
frontend currently raises a DataFrame rendering error for this payload. For larger
on-disk data, call `load_time_series_arrow_for_ui(...)`: DuckDB performs date filtering
and column projection before returning an Arrow table, avoiding a full Pandas
materialization. Convert only the final filtered result to Pandas for `st.dataframe`.
Identifiers are validated and date/path values are parameterized.

CSV remains available for the download button because it is an interoperability export,
not the internal rendering transport. Prefer partitioned Parquet for large research
panels and request only the columns needed by the current view.

## Background compute

The Monte Carlo panel submits NumPy work to a bounded shared executor and stores only its
job identifier in `st.session_state`. Widget reruns poll the job; the UI thread never
waits on `Future.result()` while the job is running. NumPy's vectorized kernels are a
good fit for this lightweight in-process executor.

For pure-Python, CPU-bound backtests, use a `ProcessPoolExecutor` only when one app
instance owns the work and all arguments/results are pickleable. Multi-replica or
durable workloads should be submitted to an external worker system such as Celery, with
Redis/RabbitMQ for job state, and exposed through a small FastAPI job API. That prevents
jobs from disappearing during a Streamlit restart and permits independent scaling,
timeouts, cancellation, and admission control.

## Error masking and telemetry

`.streamlit/config.toml` disables Streamlit usage statistics and configures generic
browser errors. `security.render_safe_error` logs full exceptions with a short reference
on the server, while production users see only that reference. Set
`TW_QUANT_ENV=development` locally to render handled exceptions during debugging.

This protects stack traces and database/schema details in application errors. It does
not replace log access controls, secret management, dependency scanning, authentication,
authorization, or network segmentation.

## Nginx

`deploy/nginx/tw-quant-research-lab.conf` provides TLS termination, WebSocket upgrade
headers, unbuffered long-lived proxying, immutable one-year caching for versioned assets,
and baseline browser security headers. Replace the hostname and certificate paths, then
validate with:

```bash
sudo nginx -t
sudo systemctl reload nginx
```

The compatibility CSP allows Streamlit's current inline/evaluated scripts. Test every
Streamlit upgrade in a report-only CSP first; a nonce-based shell can tighten this in a
fully controlled frontend. A telemetry-enabled self-hosted build must also add the exact
GTM/Segment origins to `script-src` and `connect-src`; the supplied secure policy omits
them intentionally.

## Expected impact

- Fewer eager modules reduce initial network contention, parsing, and compilation in a
  self-hosted frontend.
- Cached artifact/query results remove repeated disk parsing and dataframe work across
  Streamlit reruns, while bounded TTL/entry counts limit staleness and memory growth.
- DuckDB predicate pushdown plus Arrow transport lowers Python-object conversion costs
  for large tables.
- Background workers preserve UI responsiveness, and Nginx allows WebSocket updates
  while keeping fingerprinted assets browser-cached.

The exact latency and memory improvement depends on artifact size, concurrency, browser,
and network conditions; measure cold and warm p50/p95 on the target deployment rather
than assuming a universal percentage.
