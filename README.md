# Stock Pattern Explorer

An interactive equity analysis tool for **historical pattern backtesting (event studies)** and **probabilistic directional forecasting** across any Yahoo Finance symbol (NSE/BSE, US equities, ETFs, crypto).

Built with a modular Python architecture, local SQLite caching, causal signal detection (zero lookahead bias), walk-forward Logistic Regression forecasting, and a self-booting **Streamlit + Plotly** dashboard.

## Features

- **Global Symbol Search** — Look up any company or ticker via Yahoo Finance (`yf.Search`), or enter exact symbols directly (`RELIANCE.NS`, `TCS.NS`, `TATAMOTORS.BO`, `NVDA`, `BTC-USD`).
- **SQLite-Cached Data Layer** — Fast repeat scans and offline cache support without hammering API rate limits.
- **Technical Indicator Suite** — Computes returns, annualized rolling volatility, EMA/SMA spreads, RSI(14), MACD histogram, Bollinger Bands & width, ATR%, and volume Z-scores.
- **Causal Pattern Detection & Deduplication** — Flags setups like Golden/Death Cross (20/50), Bollinger Squeeze, 20d Breakouts/Breakdowns with volume, and Oversold/Overbought setups—deduplicating consecutive triggers so multi-day clusters don't inflate sample counts.
- **Event Study Backtester** — Evaluates 5d, 10d, and 20d forward returns (mean, median, win rate) with explicit `low_sample` warnings (`n < 30`).
- **Pooled Directional Forecast** — Walk-forward `scikit-learn` pipeline (`SimpleImputer → StandardScaler → LogisticRegression`) trained across a pooled basket of large-cap NSE stocks (with single-ticker fallback) to output:
  - Rise / Fall probability & model call (`Likely Rise`, `Likely Fall`, `Unclear / Chop`)
  - ±1σ volatility-adjusted price range over the selected horizon (5d / 10d / 20d)
  - Out-of-sample accuracy, base rate, and ROC-AUC
- **Self-Booting UI & CLI** — Run `python3 app.py` directly (auto-launches Streamlit in the browser) or use `main.py` for quick Rich terminal reports.

## Disclaimer

This project is built for research, learning, and exploratory data analysis only. Directional probabilities and event-study statistics are derived strictly from historical technical features and are not financial advice.

## Setup & Usage

```bash
git clone [https://github.com/jeenam_doshi/stock-pattern-explorer.git](https://github.com/jeenam_doshi/stock-pattern-explorer.git)
cd stock-pattern-explorer

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Launch the interactive web dashboard
python3 app.py

# Or run a quick terminal scan
python3 main.py RELIANCE.NS TCS.NS 
```

## Project Structure

```text
stock-pattern-explorer/
├── app.py               # Self-booting Streamlit + Plotly dashboard
├── main.py              # CLI runner for Rich terminal reports
├── requirements.txt
└── src/
    ├── data_loader.py   # yfinance downloader with SQLite caching
    ├── indicators.py    # Technical feature engineering
    ├── detectors.py     # Causal boolean pattern logic
    ├── backtest.py      # Deduplicated forward-return event studies
    ├── predictor.py     # Pooled walk-forward directional classifier
    ├── report.py        # Human-readable Rich terminal reporting
    └── search.py        # Live Yahoo Finance ticker/company lookup
