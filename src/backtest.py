from __future__ import annotations

import numpy as np
import pandas as pd

from src.detectors import PATTERN_COLUMNS


def run_event_study(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (5, 10, 20),
    min_sample_warning: int = 30,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Compute forward-return statistics for each detected pattern without lookahead."""
    if df.empty or "close" not in df.columns:
        return pd.DataFrame()

    close = df["close"]
    fwd_returns = {h: close.shift(-h) / close - 1.0 for h in horizons}

    rows: list[dict] = []
    for pattern in PATTERN_COLUMNS:
        if pattern not in df.columns:
            continue

        mask = df[pattern].astype(bool)
        if deduplicate:
            mask = mask & ~mask.shift(1, fill_value=False)

        count = int(mask.sum())
        record: dict = {
            "pattern": pattern,
            "events": count,
            "low_sample": count < min_sample_warning,
        }

        for h in horizons:
            vals = fwd_returns[h].loc[mask].dropna()
            n_valid = int(len(vals))
            record[f"n_{h}d"] = n_valid
            record[f"mean_{h}d_pct"] = round(float(vals.mean() * 100), 2) if n_valid else np.nan
            record[f"median_{h}d_pct"] = round(float(vals.median() * 100), 2) if n_valid else np.nan
            record[f"win_{h}d_pct"] = round(float((vals > 0).mean() * 100), 1) if n_valid else np.nan

        rows.append(record)

    return pd.DataFrame(rows)
