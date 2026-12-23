from __future__ import annotations

import pandas as pd

PATTERN_COLUMNS = [
    "golden_cross_20_50",
    "death_cross_20_50",
    "bb_squeeze",
    "breakout_high_20d",
    "breakdown_low_20d",
    "oversold_bounce_setup",
    "overbought_fade_setup",
]


def detect_patterns(df: pd.DataFrame, vol_mult: float = 1.5, squeeze_pct: float = 0.15) -> pd.DataFrame:
    """Attach boolean signal columns computed strictly from causal/prior-bar comparisons."""
    if df.empty:
        return df.copy()

    out = df.copy()

    # 1. Trend Crossovers (SMA 20 / SMA 50)
    prev_sma_20 = out["sma_20"].shift(1)
    prev_sma_50 = out["sma_50"].shift(1)
    out["golden_cross_20_50"] = (prev_sma_20 <= prev_sma_50) & (out["sma_20"] > out["sma_50"])
    out["death_cross_20_50"] = (prev_sma_20 >= prev_sma_50) & (out["sma_20"] < out["sma_50"])

    # 2. Volatility Squeeze (Bollinger Bandwidth percentile)
    out["bb_squeeze"] = out["bb_width_pct_rank_126"] <= squeeze_pct

    # 3. Volume-Confirmed Donchian Breakouts (prior window to avoid self-inclusion)
    prior_high_20 = out["donchian_high_20"].shift(1)
    prior_low_20 = out["donchian_low_20"].shift(1)
    vol_confirm = out["rel_vol_20d"] >= vol_mult

    out["breakout_high_20d"] = (out["close"] > prior_high_20) & vol_confirm
    out["breakdown_low_20d"] = (out["close"] < prior_low_20) & vol_confirm

    # 4. Mean-Reversion Extremes
    out["oversold_bounce_setup"] = (out["rsi_14"] < 30.0) & (out["z_score_20d"] < -1.5)
    out["overbought_fade_setup"] = (out["rsi_14"] > 70.0) & (out["z_score_20d"] > 1.5)

    for col in PATTERN_COLUMNS:
        out[col] = out[col].fillna(False).astype(bool)

    return out


def active_signals_on_bar(df: pd.DataFrame, idx: int = -1) -> list[str]:
    """Return pattern names triggered on a given bar (defaults to latest bar)."""
    if df.empty:
        return []
    row = df.iloc[idx]
    return [col for col in PATTERN_COLUMNS if col in df.columns and bool(row[col])]
