"""
Page 6: Trading Signals & Backtesting
- 4 pre-built strategies: Golden Cross, RSI Bounce, MACD, Bollinger Breakout
- Configurable ticker + period
- Equity curve, buy-and-hold comparison
- Win rate, Sharpe, max drawdown, profit factor
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from datetime import datetime

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_fetcher import get_stock_history
from utils.backtester   import STRATEGIES, buy_and_hold, BacktestResult


PERIOD_MAP = {
    "1 Year":  "1y",
    "2 Years": "2y",
    "3 Years": "3y",
    "5 Years": "5y",
}


def _equity_chart(result: BacktestResult, bh: pd.Series) -> go.Figure:
    fig = go.Figure()

    # Strategy equity
    fig.add_trace(go.Scatter(
        x=result.equity.index,
        y=result.equity.values,
        name=result.strategy,
        line=dict(color="#00D4AA", width=2),
    ))

    # Buy & Hold
    fig.add_trace(go.Scatter(
        x=bh.index,
        y=bh.values,
        name="Buy & Hold",
        line=dict(color="#FFD60A", width=2, dash="dot"),
    ))

    # Trade markers
    for trade in result.trades:
        color = "#30D158" if trade.get("pnl", 0) > 0 else "#FF3B30"
        fig.add_vline(
            x=str(trade["date"]),
            line_color=color,
            line_width=1,
            line_dash="dot",
            opacity=0.5,
        )

    fig.update_layout(
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01,
            xanchor="left", bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="Portfolio Value ($)"),
        margin=dict(l=0, r=0, t=30, b=0),
        hovermode="x unified",
    )
    return fig


def _drawdown_chart(equity: pd.Series) -> go.Figure:
    roll_max = equity.cummax()
    drawdown = (equity - roll_max) / roll_max * 100

    fig = go.Figure(go.Scatter(
        x=drawdown.index,
        y=drawdown.values,
        fill="tozeroy",
        fillcolor="rgba(255,59,48,0.25)",
        line=dict(color="#FF3B30", width=1.5),
        name="Drawdown",
    ))
    fig.update_layout(
        height=180,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="Drawdown (%)"),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    return fig


def _trades_table(trades: list[dict]) -> pd.DataFrame:
    if not trades:
        return pd.DataFrame()
    rows = []
    for t in trades:
        rows.append({
            "Date":   str(t.get("date", ""))[:10],
            "Action": t.get("action", ""),
            "Price":  f"${t.get('price',0):.2f}",
            "P&L %":  f"{t.get('pnl',0):+.2f}%",
            "Result": "Win" if t.get("pnl", 0) > 0 else "Loss",
        })
    return pd.DataFrame(rows)


# ── Main page function ────────────────────────────────────────────────────────

def show():
    st.title("⚙️  Trading Signals & Backtesting")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    st.info(
        "**Disclaimer:** Backtesting results use historical data and do not account for "
        "slippage, commissions, or taxes. Past performance does not guarantee future results."
    )
    st.divider()

    # ── Controls ──────────────────────────────────────────────────────────────
    col_tk, col_str, col_per = st.columns([2, 3, 2])
    with col_tk:
        ticker = st.text_input(
            "Ticker Symbol", value="AAPL", key="bt_ticker"
        ).upper().strip()
    with col_str:
        strategy_name = st.selectbox(
            "Strategy", list(STRATEGIES.keys()), key="bt_strategy"
        )
    with col_per:
        period_label = st.selectbox(
            "Period", list(PERIOD_MAP.keys()), index=2, key="bt_period"
        )

    if not ticker:
        st.info("Enter a ticker to run a backtest.")
        return

    period = PERIOD_MAP[period_label]
    run    = st.button("▶  Run Backtest", type="primary", use_container_width=True)

    if not run:
        st.caption("Select your parameters above and click **Run Backtest**.")
        return

    # ── Run ───────────────────────────────────────────────────────────────────
    with st.spinner(f"Running {strategy_name} on {ticker} ({period_label})…"):
        df = get_stock_history(ticker, period)

    if df.empty:
        st.error(f"No data for {ticker}. Check the ticker symbol.")
        return

    strategy_fn = STRATEGIES[strategy_name]

    try:
        result = strategy_fn(df)
        result.ticker = ticker
        bh     = buy_and_hold(df)
    except Exception as e:
        st.error(f"Backtest failed: {e}")
        st.exception(e)
        return

    metrics = result.metrics()
    bh_ret  = (bh.iloc[-1] / bh.iloc[0] - 1) * 100 if len(bh) > 0 else 0

    st.divider()

    # ── Metrics row ───────────────────────────────────────────────────────────
    st.subheader(f"Results: {strategy_name} on {ticker}")
    m1, m2, m3, m4, m5, m6, m7 = st.columns(7)

    def _delta_vs_bh(val, bh_val, invert=False):
        diff = val - bh_val
        if invert:
            diff = -diff
        return f"{diff:+.1f}% vs B&H"

    total_ret = metrics.get("total_return") or 0
    m1.metric("Total Return",  f"{total_ret:+.2f}%",
              _delta_vs_bh(total_ret, bh_ret))
    m2.metric("Buy & Hold",    f"{bh_ret:+.2f}%")
    m3.metric("Sharpe Ratio",  str(metrics.get("sharpe") or "N/A"))
    m4.metric("Max Drawdown",  f"{metrics.get('max_drawdown') or 0:.1f}%")
    m5.metric("Win Rate",      f"{metrics.get('win_rate') or 0:.1f}%")
    m6.metric("# Trades",      str(metrics.get("num_trades") or 0))
    pf = metrics.get("profit_factor") or 0
    m7.metric("Profit Factor", f"{pf:.2f}" if pf != float("inf") else "∞")

    st.divider()

    # ── Equity Curve ──────────────────────────────────────────────────────────
    st.subheader("Equity Curve")
    if result.equity.empty:
        st.warning("No equity data — strategy may not have generated any trades.")
    else:
        st.plotly_chart(
            _equity_chart(result, bh),
            use_container_width=True,
            config={"displayModeBar": True},
        )

        # Drawdown
        st.subheader("Drawdown")
        st.plotly_chart(
            _drawdown_chart(result.equity),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.divider()

    # ── Trade log ─────────────────────────────────────────────────────────────
    st.subheader(f"Trade Log ({len(result.trades)} trades)")
    trades_df = _trades_table(result.trades)
    if trades_df.empty:
        st.info("No completed trades in this period.")
    else:
        def _color_result(row):
            c = "#0D2818" if row.get("Result") == "Win" else "#2D0D0D"
            return [f"background-color:{c}"] * len(row)

        st.dataframe(
            trades_df.style.apply(_color_result, axis=1),
            use_container_width=True,
            hide_index=True,
        )

    # ── Strategy description ──────────────────────────────────────────────────
    DESCRIPTIONS = {
        "Golden Cross / Death Cross": (
            "**Buy** when the 50-day SMA crosses *above* the 200-day SMA (Golden Cross). "
            "**Sell** when the 50-day SMA crosses *below* the 200-day SMA (Death Cross). "
            "Long-only, trend-following strategy."
        ),
        "RSI Oversold Bounce": (
            "**Buy** when RSI(14) drops below 30 (oversold). "
            "**Sell** when RSI(14) rises above 70 (overbought). "
            "Mean-reversion strategy."
        ),
        "MACD Crossover": (
            "**Buy** when the MACD line (12-26 EMA diff) crosses *above* the 9-day signal line. "
            "**Sell** on cross *below* signal. Momentum strategy."
        ),
        "Bollinger Band Breakout": (
            "**Buy** when price breaks *above* the upper Bollinger Band (20, 2σ). "
            "**Sell** when price crosses back below the middle band (SMA20). "
            "Volatility breakout strategy."
        ),
    }
    with st.expander("ℹ️  Strategy Description"):
        st.markdown(DESCRIPTIONS.get(strategy_name, ""))
