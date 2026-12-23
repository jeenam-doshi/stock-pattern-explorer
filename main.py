from __future__ import annotations

import argparse

from src.backtest import run_event_study
from src.data_loader import MarketDataLoader
from src.detectors import detect_patterns
from src.indicators import compute_indicators
from src.report import print_ticker_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stock Pattern Explorer CLI")
    parser.add_argument("tickers", nargs="+", help="Tickers to scan (e.g. RELIANCE.NS TCS.NS AAPL)")
    parser.add_argument("--period", default="2y", help="yfinance history period (default: 2y)")
    parser.add_argument("--offline", action="store_true", help="Use SQLite cache / CSV fallback only")
    parser.add_argument("--refresh", action="store_true", help="Force refresh from yfinance")
    args = parser.parse_args()

    loader = MarketDataLoader()
    data = loader.get_batch(
        args.tickers,
        period=args.period,
        force_refresh=args.refresh,
        offline=args.offline,
    )

    for ticker, raw_df in data.items():
        feat_df = compute_indicators(raw_df)
        sig_df = detect_patterns(feat_df)
        study = run_event_study(sig_df)
        print_ticker_report(ticker, sig_df, study)


if __name__ == "__main__":
    main()
