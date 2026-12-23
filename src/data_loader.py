from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf

DEFAULT_DB_PATH = Path("data/market_cache.db")
DEFAULT_DATA_DIR = Path("data")
REQUIRED_COLS = ["open", "high", "low", "close", "volume"]


class MarketDataLoader:
    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        data_dir: Path = DEFAULT_DATA_DIR,
        ttl_hours: int = 12,
        max_retries: int = 3,
    ) -> None:
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.ttl_seconds = ttl_hours * 3600
        self.max_retries = max_retries
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ohlcv (
                    ticker TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (ticker, date)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fetch_meta (
                    ticker TEXT PRIMARY KEY,
                    last_fetched_epoch REAL NOT NULL
                )
                """
            )

    @staticmethod
    def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=REQUIRED_COLS)

        out = df.copy()
        if isinstance(out.columns, pd.MultiIndex):
            out.columns = out.columns.get_level_values(0)

        out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
        if "adj_close" in out.columns and "close" not in out.columns:
            out["close"] = out["adj_close"]

        missing = [c for c in REQUIRED_COLS if c not in out.columns]
        if missing:
            raise ValueError(f"Missing required OHLCV columns: {missing}")

        if "date" in out.columns and not isinstance(out.index, pd.DatetimeIndex):
            idx = pd.to_datetime(out["date"], errors="coerce")
        else:
            idx = pd.to_datetime(out.index, errors="coerce")

        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        idx = idx.normalize()

        out = out[REQUIRED_COLS].apply(pd.to_numeric, errors="coerce")
        out.index = idx
        out = out[~out.index.isna()]
        out = out.dropna(subset=["open", "high", "low", "close"])
        out["volume"] = out["volume"].fillna(0.0)
        out = out[~out.index.duplicated(keep="last")].sort_index()
        return out

    def _is_cache_fresh(self, ticker: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT last_fetched_epoch FROM fetch_meta WHERE ticker = ?",
                (ticker.upper(),),
            ).fetchone()
        if not row:
            return False
        return (time.time() - float(row[0])) < self.ttl_seconds

    def _read_cache(self, ticker: str) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT date, open, high, low, close, volume
                FROM ohlcv
                WHERE ticker = ?
                ORDER BY date ASC
                """,
                (ticker.upper(),),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=REQUIRED_COLS)
        df = pd.DataFrame(rows, columns=["date", *REQUIRED_COLS])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        return self._normalize_df(df)

    def _write_cache(self, ticker: str, df: pd.DataFrame) -> None:
        clean = self._normalize_df(df)
        if clean.empty:
            return
        sym = ticker.upper()
        records = [
            (
                sym,
                dt.strftime("%Y-%m-%d"),
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.volume),
            )
            for dt, row in clean.iterrows()
        ]
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO ohlcv (ticker, date, open, high, low, close, volume)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                records,
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO fetch_meta (ticker, last_fetched_epoch)
                VALUES (?, ?)
                """,
                (sym, time.time()),
            )

    def _load_csv_fallback(self, ticker: str) -> pd.DataFrame:
        candidates = [
            self.data_dir / f"{ticker.upper()}.csv",
            self.data_dir / f"{ticker.lower()}.csv",
        ]
        for path in candidates:
            if path.exists():
                raw = pd.read_csv(path)
                return self._normalize_df(raw)
        return pd.DataFrame(columns=REQUIRED_COLS)

    def _download_yfinance(self, ticker: str, period: str, interval: str) -> pd.DataFrame:
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                raw = yf.download(
                    tickers=ticker,
                    period=period,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                    threads=False,
                )
                norm = self._normalize_df(raw)
                if not norm.empty:
                    return norm
            except Exception as exc:  # pragma: no cover - network/API variability
                last_err = exc
            if attempt < self.max_retries:
                time.sleep(2 ** (attempt - 1))
        if last_err is not None:
            raise RuntimeError(f"yfinance failed for {ticker}: {last_err}") from last_err
        return pd.DataFrame(columns=REQUIRED_COLS)

    def get_ohlcv(
        self,
        ticker: str,
        period: str = "2y",
        interval: str = "1d",
        force_refresh: bool = False,
        offline: bool = False,
    ) -> pd.DataFrame:
        sym = ticker.strip().upper()
        cached = self._read_cache(sym)

        if not force_refresh and not offline and self._is_cache_fresh(sym) and not cached.empty:
            return cached

        if not offline:
            try:
                fresh = self._download_yfinance(sym, period=period, interval=interval)
                if not fresh.empty:
                    self._write_cache(sym, fresh)
                    return self._read_cache(sym)
            except Exception:
                if not cached.empty:
                    return cached

        if not cached.empty:
            return cached

        csv_df = self._load_csv_fallback(sym)
        if not csv_df.empty:
            self._write_cache(sym, csv_df)
            return csv_df

        raise RuntimeError(f"No market data available for {sym} (cache miss, network/CSV unavailable).")

    def get_batch(
        self,
        tickers: Iterable[str],
        period: str = "2y",
        interval: str = "1d",
        force_refresh: bool = False,
        offline: bool = False,
    ) -> dict[str, pd.DataFrame]:
        result: dict[str, pd.DataFrame] = {}
        for t in tickers:
            sym = t.strip().upper()
            try:
                result[sym] = self.get_ohlcv(
                    sym,
                    period=period,
                    interval=interval,
                    force_refresh=force_refresh,
                    offline=offline,
                )
            except Exception as exc:
                print(f"[warn] Skipping {sym}: {exc}")
        return result
