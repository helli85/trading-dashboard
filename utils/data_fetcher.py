"""
Data fetching utilities using yfinance.
All functions include error handling and return empty DataFrames/dicts on failure.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st

# ── Constants ────────────────────────────────────────────────────────────────

INDEX_SYMBOLS = {
    "S&P 500":     "^GSPC",
    "NASDAQ":      "^IXIC",
    "Dow Jones":   "^DJI",
    "Russell 2000":"^RUT",
    "VIX":         "^VIX",
}

SECTOR_ETFS = {
    "Technology":      "XLK",
    "Financials":      "XLF",
    "Health Care":     "XLV",
    "Energy":          "XLE",
    "Consumer Disc.":  "XLY",
    "Consumer Staples":"XLP",
    "Industrials":     "XLI",
    "Materials":       "XLB",
    "Utilities":       "XLU",
    "Real Estate":     "XLRE",
    "Comm. Services":  "XLC",
}

TREASURY_SYMBOLS = {
    # ^IRX = 13-week T-bill (closest freely available short-rate proxy on Yahoo)
    "2Y": "^IRX",
    "5Y": "^FVX",
    "10Y": "^TNX",
    "30Y": "^TYX",
}

COMMODITY_SYMBOLS = {
    "Gold":    "GC=F",
    "Silver":  "SI=F",
    "WTI Oil": "CL=F",
    "Nat Gas": "NG=F",
}

# S&P 500 sample for movers (full list would be 500 tickers)
SP500_SAMPLE = [
    "AAPL","MSFT","NVDA","AMZN","GOOGL","META","TSLA","BRK-B","LLY","V",
    "JPM","XOM","UNH","MA","JNJ","AVGO","HD","PG","MRK","COST",
    "CVX","ABBV","WMT","BAC","NFLX","KO","PFE","TMO","CRM","MCD",
    "CSCO","ACN","ABT","LIN","DHR","NKE","TXN","ORCL","PM","NEE",
    "WFC","RTX","AMGN","BMY","QCOM","HON","IBM","LOW","CAT","GS",
    "INTU","AMD","SPGI","AXP","ELV","MDT","GILD","BLK","DE","ISRG",
    "BKNG","ADI","VRTX","MMC","SYK","PLD","T","MO","CB","DUK",
    "NOW","ZTS","SO","CCI","CI","USB","GE","TJX","ETN","BSX",
    "REGN","PGR","AON","ICE","EW","HUM","NOC","MCO","PYPL","CME",
    "F","GM","BA","LMT","GD","ITW","ECL","APD","SHW","EMR",
]


# ── Cached fetch helpers ──────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def get_index_data() -> pd.DataFrame:
    """Fetch current price + 1-day change for all major indices."""
    rows = []
    symbols = list(INDEX_SYMBOLS.values())
    try:
        data = yf.download(symbols, period="6d", interval="1d",
                           auto_adjust=True, progress=False)
        closes = data["Close"]
        for name, sym in INDEX_SYMBOLS.items():
            if sym in closes.columns:
                series = closes[sym].dropna()
                if len(series) >= 2:
                    prev  = float(series.iloc[-2])
                    curr  = float(series.iloc[-1])
                    chg   = (curr - prev) / prev * 100
                    spark = series.tail(5).tolist()
                    rows.append({"name": name, "symbol": sym,
                                 "price": curr, "change_pct": chg,
                                 "sparkline": spark})
    except Exception as e:
        pass
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def get_sector_performance() -> pd.DataFrame:
    """Fetch 1-day performance for all 11 GICS sector ETFs."""
    rows = []
    symbols = list(SECTOR_ETFS.values())
    try:
        data = yf.download(symbols, period="5d", interval="1d",
                           auto_adjust=True, progress=False)
        closes = data["Close"]
        for sector, sym in SECTOR_ETFS.items():
            if sym in closes.columns:
                series = closes[sym].dropna()
                if len(series) >= 2:
                    prev = float(series.iloc[-2])
                    curr = float(series.iloc[-1])
                    chg  = (curr - prev) / prev * 100
                    rows.append({"sector": sector, "symbol": sym,
                                 "price": curr, "change_pct": chg})
    except Exception:
        pass
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def get_sp500_movers(n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top-n gainers and losers from S&P 500 sample."""
    rows = []
    try:
        data = yf.download(SP500_SAMPLE, period="5d", interval="1d",
                           auto_adjust=True, progress=False)
        closes = data["Close"]
        for sym in SP500_SAMPLE:
            if sym in closes.columns:
                series = closes[sym].dropna()
                if len(series) >= 2:
                    prev = float(series.iloc[-2])
                    curr = float(series.iloc[-1])
                    chg  = (curr - prev) / prev * 100
                    rows.append({"ticker": sym, "price": curr, "change_pct": chg})
    except Exception:
        pass

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df = df.dropna()
    gainers = df.nlargest(n, "change_pct").reset_index(drop=True)
    losers  = df.nsmallest(n, "change_pct").reset_index(drop=True)
    return gainers, losers


@st.cache_data(ttl=300)
def get_stock_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Fetch OHLCV history for a single ticker."""
    try:
        t = yf.Ticker(ticker)
        df = t.history(period=period, auto_adjust=True)
        df.index = pd.to_datetime(df.index)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_fundamentals(ticker: str) -> dict:
    """Fetch fundamental data for a ticker via yfinance .info."""
    try:
        info = yf.Ticker(ticker).info
        fields = [
            "shortName", "longName", "sector", "industry",
            "trailingPE", "forwardPE", "priceToBook", "priceToSalesTrailing12Months",
            "enterpriseToEbitda", "dividendYield", "payoutRatio",
            "returnOnEquity", "debtToEquity", "freeCashflow",
            "revenueGrowth", "earningsGrowth", "marketCap",
            "fiftyTwoWeekHigh", "fiftyTwoWeekLow", "beta",
            "trailingEps", "forwardEps", "bookValue",
            "averageVolume", "regularMarketVolume",
            "targetMeanPrice", "numberOfAnalystOpinions",
            "recommendationMean", "recommendationKey",
        ]
        return {k: info.get(k) for k in fields}
    except Exception:
        return {}


@st.cache_data(ttl=300)
def get_earnings_history(ticker: str) -> pd.DataFrame:
    """Return earnings history with beat/miss info."""
    try:
        t  = yf.Ticker(ticker)
        df = t.earnings_dates
        if df is None or df.empty:
            return pd.DataFrame()
        df = df.reset_index()
        df.columns = [c.replace(" ", "_") for c in df.columns]
        return df.head(8)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_analyst_ratings(ticker: str) -> dict:
    """Return analyst consensus data."""
    try:
        info = yf.Ticker(ticker).info
        return {
            "target_mean":  info.get("targetMeanPrice"),
            "target_high":  info.get("targetHighPrice"),
            "target_low":   info.get("targetLowPrice"),
            "rec_mean":     info.get("recommendationMean"),
            "rec_key":      info.get("recommendationKey"),
            "num_analysts": info.get("numberOfAnalystOpinions"),
        }
    except Exception:
        return {}


@st.cache_data(ttl=300)
def get_insider_trades(ticker: str) -> pd.DataFrame:
    """Return insider transactions if available."""
    try:
        t  = yf.Ticker(ticker)
        df = t.insider_transactions
        if df is None or df.empty:
            return pd.DataFrame()
        return df.head(10)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_treasury_yields() -> pd.DataFrame:
    """Fetch Treasury yield data (last 1 year)."""
    rows = {}
    for label, sym in TREASURY_SYMBOLS.items():
        try:
            df = yf.Ticker(sym).history(period="1y", auto_adjust=True)
            rows[label] = df["Close"].dropna()
        except Exception:
            pass
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).dropna()


@st.cache_data(ttl=300)
def get_commodities() -> pd.DataFrame:
    """Fetch commodity price data."""
    rows = []
    symbols = list(COMMODITY_SYMBOLS.values())
    try:
        data = yf.download(symbols, period="5d", interval="1d",
                           auto_adjust=True, progress=False)
        closes = data["Close"]
        for name, sym in COMMODITY_SYMBOLS.items():
            if sym in closes.columns:
                series = closes[sym].dropna()
                if len(series) >= 2:
                    prev = float(series.iloc[-2])
                    curr = float(series.iloc[-1])
                    chg  = (curr - prev) / prev * 100
                    rows.append({"commodity": name, "symbol": sym,
                                 "price": curr, "change_pct": chg})
    except Exception:
        pass
    return pd.DataFrame(rows)


@st.cache_data(ttl=300)
def get_dxy() -> pd.DataFrame:
    """Fetch Dollar Index (DXY) history."""
    try:
        df = yf.Ticker("DX-Y.NYB").history(period="1y", auto_adjust=True)
        return df[["Close"]].dropna()
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_vix_fear_greed() -> dict:
    """
    Compute a Fear & Greed score (0-100) from:
      - VIX level         (40 pts)
      - 52-week H/L ratio (30 pts)
      - Market breadth    (30 pts)
    """
    score = 50  # neutral default
    details = {}
    try:
        # VIX component (0–40 pts; VIX<15=greed, VIX>35=fear)
        vix_data = yf.Ticker("^VIX").history(period="5d", auto_adjust=True)
        vix = float(vix_data["Close"].dropna().iloc[-1])
        details["vix"] = vix
        vix_score = max(0, min(40, 40 * (35 - vix) / 20))  # linear 15→40, 35→0

        # Market breadth via % of SPX sample above SMA50
        hist = yf.download(SP500_SAMPLE[:50], period="60d", interval="1d",
                           auto_adjust=True, progress=False)
        closes = hist["Close"].dropna(axis=1)
        above  = 0
        for col in closes.columns:
            s = closes[col].dropna()
            if len(s) >= 50:
                sma50 = s.rolling(50).mean().iloc[-1]
                if s.iloc[-1] > sma50:
                    above += 1
        breadth_pct = above / max(len(closes.columns), 1)
        breadth_score = 30 * breadth_pct
        details["breadth_pct"] = breadth_pct * 100

        # 52-week H/L: how many at 52W high vs low
        h52, l52 = 0, 0
        for col in closes.columns:
            s = closes[col].dropna()
            if len(s) >= 2:
                high52 = s.max()
                low52  = s.min()
                curr   = s.iloc[-1]
                if curr >= high52 * 0.98:
                    h52 += 1
                elif curr <= low52 * 1.02:
                    l52 += 1
        total = max(h52 + l52, 1)
        hl_score = 30 * h52 / total
        details["h52"] = h52
        details["l52"] = l52

        score = int(vix_score + breadth_score + hl_score)
        score = max(0, min(100, score))
    except Exception:
        pass

    if score <= 20:
        label = "Extreme Fear"
    elif score <= 40:
        label = "Fear"
    elif score <= 60:
        label = "Neutral"
    elif score <= 80:
        label = "Greed"
    else:
        label = "Extreme Greed"

    return {"score": score, "label": label, "details": details}
