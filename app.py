from __future__ import annotations

import os
import sys
from pathlib import Path

# Self-booting guard: allows running `python3 app.py` directly without `missing ScriptRunContext!`
if os.environ.get("SPE_STREAMLIT_BOOTED") != "1":
    if "STREAMLIT_SERVER_PORT" not in os.environ and os.path.basename(sys.argv[0]) != "streamlit":
        from streamlit.web import bootstrap

        os.environ["SPE_STREAMLIT_BOOTED"] = "1"
        bootstrap.run(str(Path(__file__).resolve()), False, [], {})
        sys.exit(0)

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.backtest import run_event_study
from src.data_loader import MarketDataLoader
from src.detectors import PATTERN_COLUMNS, active_signals_on_bar, detect_patterns
from src.indicators import compute_indicators
from src.predictor import DEFAULT_POOL_TICKERS, predict_direction_pooled
from src.report import PATTERN_LABELS

try:
    from src.search import search_tickers
except ImportError:
    search_tickers = None

st.set_page_config(page_title="Stock Pattern Explorer", layout="wide")
st.title("Stock Pattern Explorer")
st.caption(
    "Search any Yahoo Finance symbol, inspect price action with signal markers, "
    "check forward-return stats, and run a pooled directional forecast."
)

with st.sidebar:
    st.subheader("Find Any Stock")
    picked_symbols: list[str] = []

    if search_tickers is not None:
        query = st.text_input("Company or symbol search", placeholder="e.g. Zomato, NVDA, Sony, HDFC")
        if query.strip():
            hits = search_tickers(query)
            if hits:
                options = [f"{h['symbol']} — {h['name']} ({h['exchange']})" for h in hits]
                selected_hits = st.multiselect("Matching symbols", options, default=options[:1])
                picked_symbols = [item.split(" — ", 1)[0] for item in selected_hits]
            else:
                st.caption("No lookup matches — type an exact ticker below.")
    else:
        st.caption("Add src/search.py for live company-name lookup.")

    raw_tickers = st.text_input(
        "Direct tickers (comma-separated)",
        value="RELIANCE.NS, TCS.NS, AAPL, NVDA",
        help="Examples: RELIANCE.NS, TATAMOTORS.BO, NIFTYBEES.NS, MSFT, BTC-USD",
    )

    period = st.selectbox("Lookback period", ["6mo", "1y", "2y", "5y", "max"], index=2)
    horizon_days = st.selectbox("Forecast horizon (trading days)", [5, 10, 20], index=0)
    pool_train = st.checkbox("Pool multi-ticker training set (reduces overfitting)", value=True)
    dedup = st.checkbox("Deduplicate consecutive signals", value=True)
    offline = st.checkbox("Offline cache only", value=False)
    refresh_clicked = st.button("Refresh & Scan", type="primary", use_container_width=True)

manual_symbols = [t.strip().upper() for t in raw_tickers.split(",") if t.strip()]
tickers = list(dict.fromkeys([*picked_symbols, *manual_symbols]))

if not tickers:
    st.info("Enter at least one ticker or pick one from search in the sidebar.")
    st.stop()

loader = MarketDataLoader()
with st.spinner("Loading market data..."):
    data = loader.get_batch(
        tickers,
        period=period,
        force_refresh=refresh_clicked and not offline,
        offline=offline,
    )

if not data:
    st.error("No data returned for those symbols. Check exchange suffixes (like .NS or .BO) or disable Offline mode.")
    st.stop()

available_tickers = list(data.keys())
missing_tickers = [t for t in tickers if t not in data]
if missing_tickers:
    st.warning(f"Skipped (no data): {', '.join(missing_tickers)}")

active_ticker = st.selectbox("Inspect ticker", available_tickers)
raw_df = data[active_ticker]
feat_df = compute_indicators(raw_df)
sig_df = detect_patterns(feat_df)
study = run_event_study(sig_df, deduplicate=dedup)

# Compute forecast early so it can appear at the top AND on the chart
pool_map = data
if pool_train:
    extra = [t for t in DEFAULT_POOL_TICKERS if t not in data]
    if extra:
        with st.spinner("Loading pooled training basket..."):
            extra_data = loader.get_batch(extra, period=period, force_refresh=False, offline=offline)
        pool_map = {**data, **extra_data}
else:
    pool_map = {active_ticker: raw_df}

forecast = predict_direction_pooled(sig_df, pool_raw_dfs=pool_map, horizon_days=horizon_days)

latest = sig_df.iloc[-1]
latest_date = sig_df.index[-1].strftime("%Y-%m-%d")
active_sigs = [PATTERN_LABELS.get(p, p) for p in active_signals_on_bar(sig_df, -1)]

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Close", f"{latest['close']:.2f}", latest_date)
m2.metric("RSI (14)", f"{latest['rsi_14']:.1f}")
m3.metric("20d Z-Score", f"{latest['z_score_20d']:+.2f}")
m4.metric("Vol Z-Score", f"{latest['vol_z_20d']:+.2f}")
m5.metric("Active Signals", str(len(active_sigs)), ", ".join(active_sigs) if active_sigs else "None")

# Top Forecast Summary Strip
if forecast.get("status") == "ok":
    st.info(
        f"**{horizon_days}d Outlook:** {forecast['call']} "
        f"({forecast['prob_up']}% Up / {forecast['prob_down']}% Down) • "
        f"1σ Range: {forecast['band_low']:.2f} – {forecast['band_high']:.2f} • "
        f"OOS Acc: {forecast['oos_acc']}% (AUC {forecast['oos_auc']})"
    )

# Candlestick chart + moving averages + signal markers + 1σ forecast band
fig = go.Figure()
fig.add_trace(
    go.Candlestick(
        x=sig_df.index,
        open=sig_df["open"],
        high=sig_df["high"],
        low=sig_df["low"],
        close=sig_df["close"],
        name=active_ticker,
    )
)

for col, label, dash in [
    ("sma_20", "SMA 20", "solid"),
    ("sma_50", "SMA 50", "dot"),
    ("sma_200", "SMA 200", "dash"),
]:
    if col in sig_df.columns and sig_df[col].notna().any():
        fig.add_trace(
            go.Scatter(
                x=sig_df.index,
                y=sig_df[col],
                name=label,
                line={"dash": dash, "width": 1.5},
            )
        )

for pat in PATTERN_COLUMNS:
    if pat not in sig_df.columns:
        continue
    mask = sig_df[pat].astype(bool)
    if dedup:
        mask = mask & ~mask.shift(1, fill_value=False)
    pts = sig_df[mask]
    if not pts.empty:
        fig.add_trace(
            go.Scatter(
                x=pts.index,
                y=pts["low"] * 0.985,
                mode="markers",
                name=PATTERN_LABELS.get(pat, pat),
                marker={"size": 9, "symbol": "triangle-up"},
            )
        )

if forecast.get("status") == "ok":
    last_dt = sig_df.index[-1]
    proj_dt = last_dt + pd.Timedelta(days=int(horizon_days * 1.45))
    fig.add_vrect(
        x0=last_dt,
        x1=proj_dt,
        fillcolor="rgba(56, 189, 248, 0.08)",
        line_width=0,
    )
    fig.add_shape(
        type="rect",
        x0=last_dt,
        x1=proj_dt,
        y0=forecast["band_low"],
        y1=forecast["band_high"],
        fillcolor="rgba(56, 189, 248, 0.16)",
        line={"color": "rgba(56, 189, 248, 0.6)", "width": 1, "dash": "dot"},
    )
    fig.add_hline(
        y=forecast["band_high"],
        line_dash="dot",
        line_color="rgba(56, 189, 248, 0.45)",
        annotation_text=f"+1σ {forecast['band_high']:.2f}",
        annotation_position="top right",
    )
    fig.add_hline(
        y=forecast["band_low"],
        line_dash="dot",
        line_color="rgba(248, 113, 113, 0.45)",
        annotation_text=f"-1σ {forecast['band_low']:.2f}",
        annotation_position="bottom right",
    )

fig.update_layout(
    height=520,
    template="plotly_dark",
    xaxis_rangeslider_visible=False,
    legend={"orientation": "h", "y": 1.08},
    margin={"l": 10, "r": 10, "t": 40, "b": 10},
)
st.plotly_chart(fig, use_container_width=True)

# Directional Forecast Details
st.subheader(f"Directional Forecast ({horizon_days}d) — {active_ticker}")
if forecast.get("status") != "ok":
    st.caption("Not enough history to train a walk-forward directional model for this horizon.")
else:
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Model Call", forecast["call"], f"{forecast['prob_up']}% Up / {forecast['prob_down']}% Down")
    f2.metric("Expected 1σ Range", f"{forecast['band_low']:.2f} – {forecast['band_high']:.2f}")
    f3.metric("Pooled OOS Acc", f"{forecast['oos_acc']}%", f"Base rate: {forecast['base_rate_up']}%")
    f4.metric(
        "Pooled OOS AUC",
        str(forecast["oos_auc"]) if forecast["oos_auc"] is not None else "n/a",
        f"{forecast['training_rows']} rows ({forecast['pool_tickers_used']} tickers)",
    )
    st.caption("Research probability from technical features — not financial advice.")

# Event Study Table
st.subheader(f"Event Study — {active_ticker}")
if study.empty:
    st.caption("No historical signal events in this lookback window.")
else:
    view = study.copy()
    view["Pattern"] = view["pattern"].map(lambda p: PATTERN_LABELS.get(p, p))
    cols = [
        ("Pattern", "Pattern"),
        ("events", "Events"),
        ("mean_5d_pct", "5d Avg %"),
        ("win_5d_pct", "5d Win %"),
        ("mean_10d_pct", "10d Avg %"),
        ("win_10d_pct", "10d Win %"),
        ("mean_20d_pct", "20d Avg %"),
        ("win_20d_pct", "20d Win %"),
        ("low_sample", "Low Sample (<30)"),
    ]
    present = {src_col: dst_col for src_col, dst_col in cols if src_col in view.columns}
    clean_view = view[list(present.keys())].rename(columns=present)
    st.dataframe(clean_view, use_container_width=True, hide_index=True)
