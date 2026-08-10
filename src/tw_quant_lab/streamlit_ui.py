"""Interactive Streamlit UI backed by the same artifacts as the static dashboard."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tw_quant_lab.async_jobs import monte_carlo_terminal_statistics
from tw_quant_lab.metrics import drawdown_series
from tw_quant_lab.security import render_safe_error
from tw_quant_lab.streamlit_runtime import (
    get_background_job_manager,
    load_dashboard_payload_for_ui,
)


def strategy_label(name: str) -> str:
    """Convert an internal strategy identifier into a compact display label."""
    return name.replace("_", " ").title()


def strategy_frame(strategy: dict[str, Any]) -> pd.DataFrame:
    """Convert serialized dashboard records into a typed daily frame."""
    frame = pd.DataFrame(strategy["daily"]).copy()
    frame["date"] = pd.to_datetime(frame["date"])
    return frame.sort_values("date").reset_index(drop=True)


def filter_period(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """Return an inclusive date slice and rebase comparable equity series to one."""
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    selected = frame.loc[frame["date"].between(start_ts, end_ts)].copy()
    if selected.empty:
        return selected
    selected["equity"] = selected["equity"] / selected["equity"].iloc[0]
    selected["benchmark"] = selected["benchmark"] / selected["benchmark"].iloc[0]
    selected["drawdown"] = drawdown_series(selected["equity"])
    return selected.reset_index(drop=True)


def period_metrics(frame: pd.DataFrame) -> dict[str, float | None]:
    """Calculate metrics for the currently visible interval."""
    if len(frame) < 2:
        raise ValueError("At least two sessions are required for period metrics")
    returns = frame["equity"].pct_change().dropna()
    years = max((frame["date"].iloc[-1] - frame["date"].iloc[0]).days / 365.25, 1 / 252)
    total_return = float(frame["equity"].iloc[-1] - 1.0)
    benchmark_return = float(frame["benchmark"].iloc[-1] - 1.0)
    cagr = float(frame["equity"].iloc[-1] ** (1 / years) - 1)
    volatility = float(returns.std(ddof=1) * math.sqrt(252)) if len(returns) > 1 else None
    sharpe = None
    if volatility is not None and volatility > 0:
        sharpe = float(returns.mean() / returns.std(ddof=1) * math.sqrt(252))
    return {
        "total_return": total_return,
        "benchmark_return": benchmark_return,
        "excess_return": total_return - benchmark_return,
        "cagr": cagr,
        "volatility": volatility,
        "sharpe": sharpe,
        "maximum_drawdown": float(frame["drawdown"].min()),
        "turnover": float(frame["turnover"].sum()),
        "cost": float(frame["cost"].sum()),
        "exposure": float(frame["exposure"].mean()),
    }


def monthly_returns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a year-by-month table of strategy returns."""
    if frame.empty:
        return pd.DataFrame()
    monthly = frame.set_index("date")["equity"].resample("ME").last().pct_change().dropna()
    if monthly.empty:
        return pd.DataFrame()
    values = monthly.rename("return").to_frame()
    values["year"] = values.index.year
    values["month"] = values.index.month
    return values.pivot(index="year", columns="month", values="return").reindex(
        columns=range(1, 13)
    ).sort_index(ascending=False)


def _format_ratio(value: float | None, digits: int = 3) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _format_percent(value: float | None) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.1%}"


def _render_background_stress_test(streamlit: Any) -> None:
    """Submit and inspect a Monte Carlo job without blocking the Streamlit rerun thread."""
    with streamlit.expander("Background Monte Carlo stress test"):
        streamlit.caption(
            "The simulation runs on a shared worker. This page stays responsive while it works."
        )
        paths = streamlit.number_input(
            "Simulation paths",
            min_value=1_000,
            max_value=100_000,
            value=20_000,
            step=1_000,
            key="monte_carlo_paths",
        )
        if streamlit.button("Run simulation in background", key="run_monte_carlo"):
            manager = get_background_job_manager()
            streamlit.session_state["monte_carlo_job_id"] = manager.submit(
                monte_carlo_terminal_statistics,
                int(paths),
                252,
                0.08,
                0.20,
                42,
            )

        job_id = streamlit.session_state.get("monte_carlo_job_id")
        if not job_id:
            return
        snapshot = get_background_job_manager().snapshot(job_id)
        if snapshot.status == "running":
            streamlit.info("Simulation is running. Refresh status in a moment.")
            streamlit.button("Refresh job status", key="refresh_monte_carlo")
        elif snapshot.status == "completed":
            result = snapshot.result
            result_columns = streamlit.columns(3)
            result_columns[0].metric("5th percentile return", _format_percent(result["p05_return"]))
            result_columns[1].metric("Median return", _format_percent(result["median_return"]))
            result_columns[2].metric(
                "Loss probability", _format_percent(result["loss_probability"])
            )
            streamlit.caption(
                f"{result['paths']:,} paths · median maximum drawdown "
                f"{_format_percent(result['median_max_drawdown'])}"
            )
        elif snapshot.status == "failed":
            streamlit.error(
                f"The background simulation failed. Reference: {snapshot.job_id[:12]}"
            )
        else:
            streamlit.warning("The background job is no longer available. Start a new run.")


def render_app(input_dir: str | Path) -> None:
    """Render the complete Streamlit application."""
    import streamlit as st

    st.set_page_config(
        page_title="Taiwan Equity Quantitative Research Lab",
        page_icon="📈",
        layout="wide",
    )
    st.markdown(
        """
        <style>
        .block-container {max-width: 1480px; padding-top: 1.35rem; padding-bottom: 3rem;}
        .research-hero {padding: 1.8rem 2rem; border-radius: 24px; color: #f8f4e9;
          background: linear-gradient(120deg, #123c53 0%, #0d5963 58%, #0b8f8d 100%);
          box-shadow: 0 18px 45px rgba(16, 42, 58, .15); margin-bottom: 1rem;}
        .research-hero p {margin: .45rem 0 0; color: #d9e8e6; max-width: 820px;}
        .research-hero small {letter-spacing: .13em; text-transform: uppercase; color: #aee2dc;}
        div[data-testid="stMetric"] {background: rgba(255,255,255,.72); border: 1px solid #d7ddd8;
          padding: .85rem 1rem; border-radius: 16px; min-height: 132px;}
        div[data-testid="stMetricValue"] {font-family: Georgia, serif; color: #102a3a;}
        [data-testid="stSidebar"] {border-right: 1px solid #cbd5d5;}
        .monthly-table-scroll {overflow-x: auto; border: 1px solid #d7ddd8; border-radius: 12px;}
        .monthly-return-table {width: 100%; border-collapse: collapse; font-size: .88rem;}
        .monthly-return-table th, .monthly-return-table td {
          padding: .55rem .65rem; border-bottom: 1px solid #e3e8e5; text-align: right;
          white-space: nowrap;
        }
        .monthly-return-table th {background: #e8eef0; color: #102a3a;}
        .monthly-return-table tr:last-child td {border-bottom: 0;}
        @media (max-width: 900px) {
          div[data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .75rem;}
          div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
            flex: 1 1 200px !important; width: auto !important; min-width: 200px !important;
          }
          div[data-testid="stMetricValue"] {font-size: 2rem;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <section class="research-hero">
          <small>Interactive research workspace · daily data</small>
          <h1>Taiwan Equity Quantitative Research Lab</h1>
          <p>Leakage-aware strategy inspection with next-open execution, explicit Taiwan
          transaction costs, benchmark-relative reporting, and recalculated period metrics.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    source = Path(input_dir)
    try:
        payload = load_dashboard_payload_for_ui(source)
    except Exception as error:
        render_safe_error(st, error, context="Dashboard artifact loading failed")
        st.code(
            "python -m tw_quant_lab.cli_data --source sample\n"
            "python -m tw_quant_lab.cli_experiment"
        )
        return

    strategy_names = list(payload["strategies"])
    st.sidebar.header("Research controls")
    selected_name = st.sidebar.selectbox(
        "Strategy",
        strategy_names,
        format_func=strategy_label,
        key="strategy",
    )
    complete = strategy_frame(payload["strategies"][selected_name])
    minimum = complete["date"].min().date()
    maximum = complete["date"].max().date()
    selected_dates = st.sidebar.date_input(
        "Evaluation window",
        value=(minimum, maximum),
        min_value=minimum,
        max_value=maximum,
        key="evaluation_window",
    )
    if len(selected_dates) != 2:
        st.info("Select both a start and end date.")
        return
    period = filter_period(complete, selected_dates[0], selected_dates[1])
    if len(period) < 2:
        st.warning("The selected window must contain at least two trading sessions.")
        return
    metrics = period_metrics(period)

    metadata = payload["metadata"]
    st.sidebar.markdown("---")
    st.sidebar.caption(metadata.get("kind", "Research artifacts"))
    st.sidebar.write(f"**Data:** {minimum} → {maximum}")
    if metadata.get("symbol_count"):
        st.sidebar.write(f"**Universe:** {metadata['symbol_count']} symbols")
    st.sidebar.warning("Static-universe results may contain survivorship bias.")

    st.subheader(f"{strategy_label(selected_name)} · selected-period performance")
    return_columns = st.columns(3)
    return_columns[0].metric(
        "Strategy total return", _format_percent(metrics["total_return"]), border=True
    )
    return_columns[1].metric(
        "0050 total return", _format_percent(metrics["benchmark_return"]), border=True
    )
    return_columns[2].metric(
        "Excess return", _format_percent(metrics["excess_return"]), border=True
    )
    risk_columns = st.columns(3)
    risk_columns[0].metric("CAGR", _format_percent(metrics["cagr"]), border=True)
    risk_columns[1].metric("Sharpe (0% RF)", _format_ratio(metrics["sharpe"]), border=True)
    risk_columns[2].metric(
        "Maximum drawdown", _format_percent(metrics["maximum_drawdown"]), border=True
    )
    activity_columns = st.columns(3)
    activity_columns[0].metric(
        "Two-way turnover", _format_ratio(metrics["turnover"], 1), border=True
    )
    activity_columns[1].metric(
        "Cumulative cost fractions", _format_percent(metrics["cost"]), border=True
    )
    activity_columns[2].metric(
        "Average exposure", _format_percent(metrics["exposure"]), border=True
    )

    equity_chart = period.set_index("date")[["equity", "benchmark"]].rename(
        columns={"equity": "Strategy", "benchmark": "0050 benchmark"}
    )
    left, right = st.columns([1.6, 1])
    with left:
        st.markdown("### Equity curve")
        st.line_chart(equity_chart, height=390)
    with right:
        st.markdown("### Drawdown")
        st.area_chart(period.set_index("date")[["drawdown"]], height=390)

    monthly_turnover = (
        period.set_index("date")["turnover"].resample("ME").sum().rename("Two-way turnover")
    )
    turnover_column, return_column = st.columns([1, 1.6])
    with turnover_column:
        st.markdown("### Monthly turnover")
        st.bar_chart(monthly_turnover, height=360)
        st.caption(
            f"Average exposure {_format_percent(metrics['exposure'])} · total cost "
            f"{_format_percent(metrics['cost'])}"
        )
    with return_column:
        st.markdown("### Monthly returns")
        return_table = monthly_returns(period)
        if return_table.empty:
            st.info("Select a longer interval to calculate monthly returns.")
        else:
            return_table.columns = [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ]
            return_display = return_table.map(
                lambda value: "—" if pd.isna(value) else f"{value:.1%}"
            ).reset_index()
            return_html = return_display.to_html(
                index=False,
                classes="monthly-return-table",
                border=0,
                escape=True,
            )
            st.markdown(
                f'<div class="monthly-table-scroll">{return_html}</div>',
                unsafe_allow_html=True,
            )

    with st.expander("Arrow-backed selected daily observations"):
        arrow_frame = period[
            ["date", "equity", "benchmark", "drawdown", "turnover", "cost", "exposure"]
        ].rename(columns={"benchmark": "benchmark_equity"})
        st.dataframe(
            arrow_frame,
            width="stretch",
            height=360,
            hide_index=True,
        )
        st.caption(
            "Streamlit serializes this DataFrame over its Arrow transport. Use "
            "load_time_series_arrow_for_ui for DuckDB predicate pushdown over CSV/Parquet "
            "sources before converting the final UI slice to Pandas."
        )

    _render_background_stress_test(st)

    export = period.rename(columns={"benchmark": "benchmark_equity"}).to_csv(index=False)
    st.download_button(
        "Download selected daily results (CSV)",
        export,
        file_name=f"{selected_name}_{selected_dates[0]}_{selected_dates[1]}.csv",
        mime="text/csv",
    )
    st.caption(
        "Research artifact only — not investment advice or a live trading system. "
        "Features are observed through close(t); target weights execute at open(t+1)."
    )
