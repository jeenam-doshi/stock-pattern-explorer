from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.indicators import compute_indicators

FEATURE_COLS = [
    "log_ret_1d",
    "log_ret_5d",
    "log_ret_20d",
    "vol_20d_ann",
    "vol_60d_ann",
    "ema_20_50_spread_pct",
    "dist_sma_200_pct",
    "rsi_14",
    "macd_hist",
    "z_score_20d",
    "bb_width",
    "bb_pct_b",
    "atr_pct",
    "rel_vol_20d",
    "vol_z_20d",
]

DEFAULT_POOL_TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "BHARTIARTL.NS",
    "ITC.NS",
    "LT.NS",
]


def _make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=0.5)),
        ]
    )


def _build_supervised_frame(feat_df: pd.DataFrame, horizon_days: int, cols: list[str]) -> pd.DataFrame:
    if len(feat_df) <= horizon_days + 40:
        return pd.DataFrame()
    df = feat_df.copy()
    fwd_ret = df["close"].shift(-horizon_days) / df["close"] - 1.0
    df["target_up"] = (fwd_ret > 0.0).astype(float)
    supervised = df.iloc[:-horizon_days].dropna(subset=cols + ["target_up"]).copy()
    supervised["_date"] = supervised.index
    return supervised


def predict_direction_pooled(
    target_feat_df: pd.DataFrame,
    pool_raw_dfs: dict[str, pd.DataFrame] | None = None,
    horizon_days: int = 5,
    test_fraction: float = 0.2,
) -> dict:
    """Train a directional classifier across pooled tickers (with single-ticker fallback) and score latest bar."""
    cols = [c for c in FEATURE_COLS if c in target_feat_df.columns]
    if len(target_feat_df) < horizon_days + 80 or not cols:
        return {"status": "insufficient_data"}

    frames: list[pd.DataFrame] = []
    pool_count = 0

    if pool_raw_dfs:
        for _, raw_df in pool_raw_dfs.items():
            feat = compute_indicators(raw_df) if "rsi_14" not in raw_df.columns else raw_df
            sup = _build_supervised_frame(feat, horizon_days, cols)
            if not sup.empty:
                frames.append(sup)
                pool_count += 1

    target_sup = _build_supervised_frame(target_feat_df, horizon_days, cols)
    if target_sup.empty:
        return {"status": "insufficient_data"}
    if pool_count == 0:
        frames.append(target_sup)

    pooled = pd.concat(frames, ignore_index=False).sort_values("_date")
    if len(pooled) < 150:
        return {"status": "insufficient_data"}

    split_idx = max(1, int(len(pooled) * (1.0 - test_fraction)))
    train_df = pooled.iloc[:split_idx]
    test_df = pooled.iloc[split_idx:]

    eval_model = _make_pipeline()
    eval_model.fit(train_df[cols], train_df["target_up"].astype(int))

    y_test = test_df["target_up"].astype(int)
    test_probs = eval_model.predict_proba(test_df[cols])[:, 1]
    acc = float(accuracy_score(y_test, (test_probs >= 0.5).astype(int)))
    auc = float(roc_auc_score(y_test, test_probs)) if y_test.nunique() > 1 else float("nan")

    full_model = _make_pipeline()
    full_model.fit(pooled[cols], pooled["target_up"].astype(int))

    latest_X = target_feat_df[cols].iloc[[-1]]
    prob_up = float(full_model.predict_proba(latest_X)[0, 1])

    latest_vol = float(target_feat_df["vol_20d_ann"].iloc[-1]) if "vol_20d_ann" in target_feat_df else 0.25
    if np.isnan(latest_vol) or latest_vol <= 0:
        latest_vol = 0.25
    horizon_sigma = latest_vol * np.sqrt(horizon_days / 252.0)
    last_close = float(target_feat_df["close"].iloc[-1])

    if prob_up >= 0.55:
        call = "Likely Rise"
    elif prob_up <= 0.45:
        call = "Likely Fall"
    else:
        call = "Unclear / Chop"

    return {
        "status": "ok",
        "horizon_days": horizon_days,
        "pool_tickers_used": max(pool_count, 1),
        "training_rows": int(len(pooled)),
        "call": call,
        "prob_up": round(prob_up * 100, 1),
        "prob_down": round((1.0 - prob_up) * 100, 1),
        "base_rate_up": round(float(pooled["target_up"].mean()) * 100, 1),
        "oos_acc": round(acc * 100, 1),
        "oos_auc": round(auc, 3) if not np.isnan(auc) else None,
        "band_low": round(last_close * (1.0 - horizon_sigma), 2),
        "band_high": round(last_close * (1.0 + horizon_sigma), 2),
    }
