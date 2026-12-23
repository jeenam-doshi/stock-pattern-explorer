from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stationary returns, volatility, trend, momentum, band, and volume features."""
    if df.empty:
        return df.copy()

    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]
    volume = out["volume"]

    # 1. Returns & Volatility
    out["ret_1d"] = close.pct_change()
    out["log_ret_1d"] = np.log(close / close.shift(1))
    out["log_ret_5d"] = np.log(close / close.shift(5))
    out["log_ret_20d"] = np.log(close / close.shift(20))

    roll_std_20 = out["log_ret_1d"].rolling(20, min_periods=20).std()
    out["vol_20d_ann"] = roll_std_20 * np.sqrt(TRADING_DAYS)
    out["vol_60d_ann"] = out["log_ret_1d"].rolling(60, min_periods=60).std() * np.sqrt(TRADING_DAYS)

    downside_ret = out["log_ret_1d"].clip(upper=0.0)
    out["downside_vol_20d_ann"] = (
        np.sqrt((downside_ret.pow(2)).rolling(20, min_periods=20).mean()) * np.sqrt(TRADING_DAYS)
    )

    # 2. Moving Averages & Trend Spreads
    for win in (20, 50, 200):
        out[f"sma_{win}"] = close.rolling(win, min_periods=win).mean()
        out[f"ema_{win}"] = close.ewm(span=win, adjust=False, min_periods=win).mean()

    out["ema_20_50_spread_pct"] = (out["ema_20"] - out["ema_50"]) / out["ema_50"]
    out["dist_sma_200_pct"] = (close - out["sma_200"]) / out["sma_200"]

    # 3. RSI (14, Wilder smoothing)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta.clip(upper=0.0))
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))
    out["rsi_14"] = np.where(avg_loss == 0.0, 100.0, out["rsi_14"])

    # 4. MACD (12, 26, 9)
    ema_12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    out["macd"] = ema_12 - ema_26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # 5. Bollinger Bands & Z-Score (20d)
    sma_20 = out["sma_20"]
    std_20 = close.rolling(20, min_periods=20).std()
    out["bb_upper"] = sma_20 + 2.0 * std_20
    out["bb_lower"] = sma_20 - 2.0 * std_20
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / sma_20.replace(0.0, np.nan)
    band_span = (out["bb_upper"] - out["bb_lower"]).replace(0.0, np.nan)
    out["bb_pct_b"] = (close - out["bb_lower"]) / band_span
    out["z_score_20d"] = (close - sma_20) / std_20.replace(0.0, np.nan)

    # 6. ATR (14) & Donchian Channels
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["atr_pct"] = out["atr_14"] / close.replace(0.0, np.nan)

    for win in (20, 55):
        out[f"donchian_high_{win}"] = high.rolling(win, min_periods=win).max()
        out[f"donchian_low_{win}"] = low.rolling(win, min_periods=win).min()

    # 7. Volume Z-Score & Relative Volume
    vol_mean_20 = volume.rolling(20, min_periods=20).mean()
    vol_std_20 = volume.rolling(20, min_periods=20).std()
    out["rel_vol_20d"] = volume / vol_mean_20.replace(0.0, np.nan)
    out["vol_z_20d"] = (volume - vol_mean_20) / vol_std_20.replace(0.0, np.nan)

    # 8. Rolling Percentile Ranks (for regime/squeeze detection)
    out["bb_width_pct_rank_126"] = out["bb_width"].rolling(126, min_periods=40).rank(pct=True)
    out["vol_20d_pct_rank_252"] = out["vol_20d_ann"].rolling(252, min_periods=60).rank(pct=True)

    return out
