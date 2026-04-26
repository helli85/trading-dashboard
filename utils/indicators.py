"""
Technical indicator calculations using the `ta` library.
All functions accept a DataFrame with OHLCV columns and return it enriched.
"""

import pandas as pd
import numpy as np

try:
    import ta
    TA_AVAILABLE = True
except ImportError:
    TA_AVAILABLE = False


def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add all technical indicators to the DataFrame."""
    if df.empty or len(df) < 20:
        return df
    df = df.copy()
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger(df)
    df = add_sma(df)
    df = add_ema(df)
    df = add_atr(df)
    df = add_stoch_rsi(df)
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    if not TA_AVAILABLE or len(df) < period + 1:
        return df
    df = df.copy()
    df["RSI"] = ta.momentum.RSIIndicator(df["Close"], window=period).rsi()
    return df


def add_macd(df: pd.DataFrame,
             fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    if not TA_AVAILABLE or len(df) < slow + signal:
        return df
    df = df.copy()
    macd = ta.trend.MACD(df["Close"], window_fast=fast,
                         window_slow=slow, window_sign=signal)
    df["MACD"]        = macd.macd()
    df["MACD_Signal"] = macd.macd_signal()
    df["MACD_Hist"]   = macd.macd_diff()
    return df


def add_bollinger(df: pd.DataFrame,
                  window: int = 20, std: float = 2.0) -> pd.DataFrame:
    if not TA_AVAILABLE or len(df) < window:
        return df
    df = df.copy()
    bb = ta.volatility.BollingerBands(df["Close"], window=window, window_dev=std)
    df["BB_Upper"] = bb.bollinger_hband()
    df["BB_Mid"]   = bb.bollinger_mavg()
    df["BB_Lower"] = bb.bollinger_lband()
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / df["BB_Mid"]
    return df


def add_sma(df: pd.DataFrame,
            periods: list[int] | None = None) -> pd.DataFrame:
    if periods is None:
        periods = [20, 50, 200]
    df = df.copy()
    for p in periods:
        if len(df) >= p:
            df[f"SMA{p}"] = df["Close"].rolling(window=p).mean()
    return df


def add_ema(df: pd.DataFrame,
            periods: list[int] | None = None) -> pd.DataFrame:
    if periods is None:
        periods = [12, 26, 50]
    df = df.copy()
    for p in periods:
        if len(df) >= p:
            df[f"EMA{p}"] = df["Close"].ewm(span=p, adjust=False).mean()
    return df


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    if not TA_AVAILABLE or len(df) < period:
        return df
    df = df.copy()
    df["ATR"] = ta.volatility.AverageTrueRange(
        df["High"], df["Low"], df["Close"], window=period
    ).average_true_range()
    return df


def add_stoch_rsi(df: pd.DataFrame,
                  window: int = 14, smooth1: int = 3, smooth2: int = 3) -> pd.DataFrame:
    if not TA_AVAILABLE or len(df) < window * 2:
        return df
    df = df.copy()
    srsi = ta.momentum.StochRSIIndicator(
        df["Close"], window=window,
        smooth1=smooth1, smooth2=smooth2
    )
    df["StochRSI_K"] = srsi.stochrsi_k()
    df["StochRSI_D"] = srsi.stochrsi_d()
    return df


def get_signal_summary(df: pd.DataFrame) -> dict:
    """
    Compute a weighted bullish/bearish signal summary.
    Returns dict with: score (-100 to +100), label, and component breakdown.
    """
    if df.empty or "Close" not in df.columns:
        return {"score": 0, "label": "No Data", "components": {}}

    df = add_all_indicators(df)
    last = df.iloc[-1]
    components = {}
    total_weight = 0
    weighted_sum = 0

    # RSI signal (weight 20)
    if "RSI" in df.columns and pd.notna(last["RSI"]):
        rsi = last["RSI"]
        if rsi < 30:
            sig = 1    # oversold → bullish
        elif rsi > 70:
            sig = -1   # overbought → bearish
        else:
            sig = 0
        components["RSI"] = {"value": round(rsi, 1), "signal": sig}
        weighted_sum  += sig * 20
        total_weight  += 20

    # MACD signal (weight 25)
    if "MACD" in df.columns and "MACD_Signal" in df.columns:
        macd = last["MACD"]
        msig = last["MACD_Signal"]
        if pd.notna(macd) and pd.notna(msig):
            sig = 1 if macd > msig else -1
            components["MACD"] = {"value": round(macd, 3), "signal": sig}
            weighted_sum += sig * 25
            total_weight += 25

    # SMA50/200 Golden Cross (weight 30)
    if "SMA50" in df.columns and "SMA200" in df.columns:
        s50  = last.get("SMA50")
        s200 = last.get("SMA200")
        if pd.notna(s50) and pd.notna(s200):
            sig = 1 if s50 > s200 else -1
            components["SMA_Cross"] = {
                "value": f"50={round(s50,2)} / 200={round(s200,2)}", "signal": sig
            }
            weighted_sum += sig * 30
            total_weight += 30

    # Price vs SMA50 (weight 15)
    if "SMA50" in df.columns:
        s50 = last.get("SMA50")
        if pd.notna(s50):
            sig = 1 if last["Close"] > s50 else -1
            components["Price_vs_SMA50"] = {
                "value": round(last["Close"], 2), "signal": sig
            }
            weighted_sum += sig * 15
            total_weight += 15

    # Bollinger Band position (weight 10)
    if "BB_Upper" in df.columns and "BB_Lower" in df.columns:
        upper = last.get("BB_Upper")
        lower = last.get("BB_Lower")
        if pd.notna(upper) and pd.notna(lower):
            price = last["Close"]
            if price > upper:
                sig = -1  # overbought
            elif price < lower:
                sig = 1   # oversold
            else:
                sig = 0
            components["Bollinger"] = {"value": round(price, 2), "signal": sig}
            weighted_sum += sig * 10
            total_weight += 10

    if total_weight == 0:
        return {"score": 0, "label": "Insufficient Data", "components": {}}

    # Normalize to -100..+100
    score = int(weighted_sum / total_weight * 100)
    if score >= 30:
        label = "Bullish"
    elif score <= -30:
        label = "Bearish"
    else:
        label = "Neutral"

    return {"score": score, "label": label, "components": components}


def compute_rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute RSI without ta library (for backtester use)."""
    delta  = close.diff()
    gain   = delta.clip(lower=0)
    loss   = -delta.clip(upper=0)
    avg_g  = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_l  = loss.ewm(com=period - 1, min_periods=period).mean()
    rs     = avg_g / avg_l.replace(0, np.nan)
    return 100 - 100 / (1 + rs)
