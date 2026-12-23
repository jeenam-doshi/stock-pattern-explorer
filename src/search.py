from __future__ import annotations

import yfinance as yf


def search_tickers(query: str, max_results: int = 8) -> list[dict[str, str]]:
    """Search Yahoo Finance symbols by company name or ticker."""
    q = query.strip()
    if not q:
        return []

    try:
        results = yf.Search(q, max_results=max_results)
        quotes = getattr(results, "quotes", []) or []
    except Exception:
        return []

    matches: list[dict[str, str]] = []
    for item in quotes:
        symbol = item.get("symbol")
        if not symbol:
            continue
        matches.append(
            {
                "symbol": str(symbol).upper(),
                "name": str(item.get("shortname") or item.get("longname") or ""),
                "exchange": str(item.get("exchDisp") or item.get("exchange") or ""),
                "type": str(item.get("quoteType") or ""),
            }
        )
    return matches
