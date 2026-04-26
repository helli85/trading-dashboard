# US Market Trading Dashboard

A comprehensive, free-data trading dashboard built with Python + Streamlit.
No API keys required — all data sourced from yfinance and public RSS feeds.

## Features

| Page | Content |
|------|---------|
| 📊 Market Overview | S&P 500, NASDAQ, Dow, Russell 2000, VIX, Fear & Greed, Sector Heatmap, Top Movers |
| 🔍 Screener & Analysis | Candlestick charts, RSI/MACD/BB/SMA, Signal summary, Fundamentals, Earnings, Insider data |
| 📰 News & Sentiment | RSS aggregation, keyword filter, TextBlob sentiment, 7-day trend |
| ⭐ Watchlist & Portfolio | Persistent JSON watchlist, alerts, portfolio P&L tracker |
| 🌍 Macro | Treasury yields, yield curve, DXY, commodities, FOMC calendar |
| ⚙️  Backtesting | 4 strategies with equity curve, Sharpe, drawdown, win rate |

## Quick Start

```bash
# 1. Navigate to the dashboard folder
cd trading_dashboard

# 2. (Recommended) Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate.bat       # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download TextBlob corpora (one-time)
python -m textblob.download_corpora

# 5. Run the app
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**

## Requirements

- Python 3.10+
- Internet connection (data fetched live)
- All packages listed in `requirements.txt`

## Data Sources

| Data | Source | Cost |
|------|--------|------|
| Stock prices / OHLCV | yfinance (Yahoo Finance) | Free |
| Fundamental data | yfinance .info | Free |
| Treasury yields | yfinance (^TNX, ^TYX, etc.) | Free |
| Sector ETFs | yfinance (XLK, XLF, etc.) | Free |
| News | RSS feeds (Reuters, CNBC, MarketWatch, Yahoo) | Free |
| Sentiment | TextBlob + keyword dict | Free / Local |

## Project Structure

```
trading_dashboard/
├── app.py                    # Main entry point + navigation
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml           # Dark theme configuration
├── data/
│   ├── watchlist.json        # Persistent watchlist (auto-created)
│   └── portfolio.json        # Portfolio positions (auto-created)
├── pages/
│   ├── market_overview.py    # Page 1
│   ├── screener.py           # Page 2
│   ├── news_sentiment.py     # Page 3
│   ├── watchlist.py          # Page 4
│   ├── macro.py              # Page 5
│   └── backtesting.py        # Page 6
└── utils/
    ├── data_fetcher.py       # yfinance wrappers + caching
    ├── indicators.py         # Technical indicators (ta library)
    ├── sentiment.py          # RSS + TextBlob sentiment
    ├── scoring.py            # Fundamental scoring (1–10)
    └── backtester.py         # Event-driven backtesting engine
```

## Notes

- Data is cached for **5 minutes** (price data) and **15 minutes** (news).
- The Fear & Greed index is computed from VIX level, market breadth, and 52-week H/L ratio.
- Backtesting is simplified (long-only, no commissions/slippage). Educational use only.
- Some RSS feeds may be temporarily unavailable; the app handles errors gracefully.

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` again |
| TextBlob corpus error | Run `python -m textblob.download_corpora` |
| No price data shown | Check internet connection; yfinance may be rate-limited |
| RSS feeds empty | Some feeds may be geo-blocked; try a VPN |
