"""
Simple event-driven backtesting engine.
Supports: Golden Cross, RSI Bounce, MACD Crossover, Bollinger Breakout.
"""

import pandas as pd
import numpy as np
from utils.indicators import compute_rsi_series


class BacktestResult:
    def __init__(self, equity: pd.Series, trades: list[dict],
                 strategy: str, ticker: str):
        self.equity   = equity
        self.trades   = trades
        self.strategy = strategy
        self.ticker   = ticker

    def metrics(self) -> dict:
        if self.equity.empty or len(self.trades) == 0:
            return {k: None for k in [
                "total_return", "buy_hold_return", "sharpe", "max_drawdown",
                "win_rate", "num_trades", "profit_factor"
            ]}

        # Total return
        total_ret = (self.equity.iloc[-1] / self.equity.iloc[0] - 1) * 100

        # Sharpe ratio (annualised, daily returns)
        daily     = self.equity.pct_change().dropna()
        sharpe    = (daily.mean() / daily.std() * np.sqrt(252)
                     if daily.std() > 0 else 0.0)

        # Max drawdown
        roll_max  = self.equity.cummax()
        drawdown  = (self.equity - roll_max) / roll_max
        max_dd    = float(drawdown.min() * 100)

        # Win rate & profit factor
        wins      = [t for t in self.trades if t.get("pnl", 0) > 0]
        losses    = [t for t in self.trades if t.get("pnl", 0) <= 0]
        win_rate  = len(wins) / max(len(self.trades), 1) * 100

        gross_win  = sum(t["pnl"] for t in wins)   if wins   else 0
        gross_loss = sum(abs(t["pnl"]) for t in losses) if losses else 0
        pf         = gross_win / gross_loss if gross_loss > 0 else float("inf")

        return {
            "total_return":   round(total_ret, 2),
            "sharpe":         round(sharpe, 2),
            "max_drawdown":   round(max_dd, 2),
            "win_rate":       round(win_rate, 1),
            "num_trades":     len(self.trades),
            "profit_factor":  round(pf, 2),
        }


def _simulate(df: pd.DataFrame, signals: pd.Series,
              initial_capital: float = 10_000) -> tuple[pd.Series, list[dict]]:
    """
    Generic long-only simulation.
    signals: +1 = buy, -1 = sell, 0 = hold
    Returns (equity_series, trades_list).
    """
    cash     = initial_capital
    shares   = 0.0
    trades   = []
    equity   = []
    entry_px = None

    for date, row in df.iterrows():
        sig   = signals.get(date, 0)
        price = row["Close"]

        if sig == 1 and shares == 0:
            shares   = cash / price
            cash     = 0.0
            entry_px = price
        elif sig == -1 and shares > 0:
            proceeds = shares * price
            pnl      = (price - entry_px) / entry_px * 100
            trades.append({"date": date, "action": "sell",
                           "price": price, "pnl": pnl})
            cash     = proceeds
            shares   = 0.0
            entry_px = None

        equity.append(cash + shares * price)

    equity_series = pd.Series(equity, index=df.index, name="equity")
    return equity_series, trades


# ── Strategy implementations ──────────────────────────────────────────────────

def golden_cross(df: pd.DataFrame) -> BacktestResult:
    """Buy when SMA50 crosses above SMA200; sell when it crosses below."""
    df = df.copy()
    df["sma50"]  = df["Close"].rolling(50).mean()
    df["sma200"] = df["Close"].rolling(200).mean()
    df = df.dropna()

    signals    = pd.Series(0, index=df.index)
    prev_above = df["sma50"].iloc[0] > df["sma200"].iloc[0]
    for i in range(1, len(df)):
        curr_above = df["sma50"].iloc[i] > df["sma200"].iloc[i]
        if curr_above and not prev_above:
            signals.iloc[i] = 1   # golden cross → buy
        elif not curr_above and prev_above:
            signals.iloc[i] = -1  # death cross  → sell
        prev_above = curr_above

    equity, trades = _simulate(df, signals)
    return BacktestResult(equity, trades, "Golden / Death Cross", "")


def rsi_bounce(df: pd.DataFrame,
               buy_level: float = 30, sell_level: float = 70) -> BacktestResult:
    """Buy when RSI < buy_level; sell when RSI > sell_level."""
    df = df.copy()
    df["rsi"] = compute_rsi_series(df["Close"], 14)
    df = df.dropna()

    signals    = pd.Series(0, index=df.index)
    in_position = False
    for i in range(len(df)):
        rsi = df["rsi"].iloc[i]
        if rsi < buy_level and not in_position:
            signals.iloc[i] = 1
            in_position = True
        elif rsi > sell_level and in_position:
            signals.iloc[i] = -1
            in_position = False

    equity, trades = _simulate(df, signals)
    return BacktestResult(equity, trades, "RSI Oversold Bounce", "")


def macd_crossover(df: pd.DataFrame) -> BacktestResult:
    """Buy on MACD line crossing above signal; sell on crossing below."""
    df = df.copy()
    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["macd"]   = ema12 - ema26
    df["signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df = df.dropna()

    signals = pd.Series(0, index=df.index)
    prev_above = df["macd"].iloc[0] > df["signal"].iloc[0]
    for i in range(1, len(df)):
        curr_above = df["macd"].iloc[i] > df["signal"].iloc[i]
        if curr_above and not prev_above:
            signals.iloc[i] = 1
        elif not curr_above and prev_above:
            signals.iloc[i] = -1
        prev_above = curr_above

    equity, trades = _simulate(df, signals)
    return BacktestResult(equity, trades, "MACD Crossover", "")


def bollinger_breakout(df: pd.DataFrame,
                       window: int = 20, std: float = 2.0) -> BacktestResult:
    """
    Buy when price breaks above upper Bollinger Band;
    sell when price crosses back below middle band.
    """
    df = df.copy()
    df["mid"]   = df["Close"].rolling(window).mean()
    df["upper"] = df["mid"] + std * df["Close"].rolling(window).std()
    df = df.dropna()

    signals     = pd.Series(0, index=df.index)
    in_position = False
    for i in range(len(df)):
        price = df["Close"].iloc[i]
        upper = df["upper"].iloc[i]
        mid   = df["mid"].iloc[i]
        if price > upper and not in_position:
            signals.iloc[i] = 1
            in_position = True
        elif price < mid and in_position:
            signals.iloc[i] = -1
            in_position = False

    equity, trades = _simulate(df, signals)
    return BacktestResult(equity, trades, "Bollinger Breakout", "")


STRATEGIES = {
    "Golden Cross / Death Cross": golden_cross,
    "RSI Oversold Bounce":        rsi_bounce,
    "MACD Crossover":             macd_crossover,
    "Bollinger Band Breakout":    bollinger_breakout,
}


def buy_and_hold(df: pd.DataFrame,
                 initial_capital: float = 10_000) -> pd.Series:
    """Simple buy-and-hold equity curve for comparison."""
    shares = initial_capital / df["Close"].iloc[0]
    return (df["Close"] * shares).rename("buy_hold")
