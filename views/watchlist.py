"""
Page 4: Watchlist & Portfolio Tracker
- Persistent watchlist stored in data/watchlist.json
- Live metrics table with RSI, SMA signals, volume ratio
- Color-coded alerts (RSI overbought/oversold, SMA200 cross)
- Portfolio P&L tracker with JSON persistence
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_fetcher import get_stock_history, get_fundamentals
from utils.indicators  import add_rsi, add_sma

# ── File paths ────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WL_FILE   = os.path.join(BASE_DIR, "data", "watchlist.json")
PORT_FILE = os.path.join(BASE_DIR, "data", "portfolio.json")


# ── Persistence helpers ───────────────────────────────────────────────────────

def load_watchlist() -> list[str]:
    try:
        with open(WL_FILE, "r") as f:
            return json.load(f).get("tickers", [])
    except Exception:
        return []


def save_watchlist(tickers: list[str]):
    os.makedirs(os.path.dirname(WL_FILE), exist_ok=True)
    with open(WL_FILE, "w") as f:
        json.dump({"tickers": tickers}, f, indent=2)


def load_portfolio() -> list[dict]:
    try:
        with open(PORT_FILE, "r") as f:
            return json.load(f).get("positions", [])
    except Exception:
        return []


def save_portfolio(positions: list[dict]):
    os.makedirs(os.path.dirname(PORT_FILE), exist_ok=True)
    with open(PORT_FILE, "w") as f:
        json.dump({"positions": positions}, f, indent=2)


# ── Data enrichment ───────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def get_watchlist_metrics(ticker: str) -> dict:
    """Compute metrics for a single watchlist ticker."""
    try:
        df = get_stock_history(ticker, "3mo")
        if df.empty or len(df) < 20:
            return {"ticker": ticker, "error": "No data"}

        df = add_rsi(df)
        df = add_sma(df, [50, 200])

        last      = df.iloc[-1]
        prev      = df.iloc[-2]
        price     = float(last["Close"])
        chg_pct   = (price - float(prev["Close"])) / float(prev["Close"]) * 100
        rsi       = float(last["RSI"]) if "RSI" in df.columns and pd.notna(last.get("RSI")) else None
        sma50     = float(last["SMA50"])  if "SMA50"  in df.columns and pd.notna(last.get("SMA50"))  else None
        sma200    = float(last["SMA200"]) if "SMA200" in df.columns and pd.notna(last.get("SMA200")) else None
        avg_vol   = float(df["Volume"].mean())
        vol_ratio = float(last["Volume"]) / avg_vol if avg_vol > 0 else 1.0

        # SMA signal
        if sma50 and sma200:
            sma_sig = "Golden Cross" if sma50 > sma200 else "Death Cross"
        else:
            sma_sig = "N/A"

        # Price vs SMA50
        price_vs_sma50 = "Above" if (sma50 and price > sma50) else "Below"

        # Alerts
        alerts = []
        if rsi and rsi > 70:
            alerts.append("⚠️ Overbought (RSI)")
        if rsi and rsi < 30:
            alerts.append("⚠️ Oversold (RSI)")
        if sma200 and abs(price - sma200) / sma200 < 0.01:
            alerts.append("📌 Near SMA200")

        # Overall bias
        score = 0
        if rsi:
            if rsi < 50: score -= 1
            else: score += 1
        if sma50 and sma200:
            if sma50 > sma200: score += 1
            else: score -= 1
        if sma50 and price > sma50: score += 1
        else: score -= 1
        bias = "Bullish" if score > 0 else ("Bearish" if score < 0 else "Neutral")

        # Company info
        info = get_fundamentals(ticker)
        name = info.get("shortName") or ticker

        return {
            "ticker":       ticker,
            "name":         name,
            "price":        price,
            "change_pct":   chg_pct,
            "rsi":          rsi,
            "sma_signal":   sma_sig,
            "price_vs_sma50": price_vs_sma50,
            "vol_ratio":    vol_ratio,
            "bias":         bias,
            "alerts":       alerts,
            "error":        None,
        }
    except Exception as e:
        return {"ticker": ticker, "error": str(e)}


# ── Portfolio helpers ─────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def get_current_price(ticker: str) -> float | None:
    try:
        df = get_stock_history(ticker, "5d")
        return float(df["Close"].iloc[-1]) if not df.empty else None
    except Exception:
        return None


def compute_portfolio(positions: list[dict]) -> pd.DataFrame:
    rows = []
    for pos in positions:
        ticker     = pos["ticker"]
        buy_price  = pos["buy_price"]
        shares     = pos["shares"]
        curr_price = get_current_price(ticker) or buy_price
        cost       = buy_price * shares
        value      = curr_price * shares
        pnl        = value - cost
        pnl_pct    = (curr_price - buy_price) / buy_price * 100
        rows.append({
            "Ticker":      ticker,
            "Shares":      shares,
            "Buy Price":   buy_price,
            "Current":     curr_price,
            "Cost Basis":  cost,
            "Value":       value,
            "P&L $":       pnl,
            "P&L %":       pnl_pct,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Weight %"] = df["Value"] / df["Value"].sum() * 100
    return df


# ── Main page function ────────────────────────────────────────────────────────

def show():
    st.title("⭐ Watchlist & Portfolio Tracker")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Session-state init ────────────────────────────────────────────────────
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = load_watchlist()
    if "portfolio" not in st.session_state:
        st.session_state.portfolio = load_portfolio()

    tab_wl, tab_port = st.tabs(["⭐ Watchlist", "💼 Portfolio"])

    # ═══════════════════════════════════════════════════════════════════════════
    # WATCHLIST TAB
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_wl:
        col_add, col_remove = st.columns([3, 2])
        with col_add:
            new_ticker = st.text_input(
                "Add to Watchlist", placeholder="e.g. AAPL"
            ).upper().strip()
            if st.button("➕ Add", key="wl_add"):
                if new_ticker and new_ticker not in st.session_state.watchlist:
                    st.session_state.watchlist.append(new_ticker)
                    save_watchlist(st.session_state.watchlist)
                    st.cache_data.clear()
                    st.rerun()
        with col_remove:
            if st.session_state.watchlist:
                to_remove = st.selectbox(
                    "Remove from Watchlist", ["—"] + st.session_state.watchlist
                )
                if st.button("➖ Remove", key="wl_remove") and to_remove != "—":
                    st.session_state.watchlist.remove(to_remove)
                    save_watchlist(st.session_state.watchlist)
                    st.cache_data.clear()
                    st.rerun()

        st.divider()

        if not st.session_state.watchlist:
            st.info("Your watchlist is empty. Add some tickers above.")
        else:
            # Load metrics for all tickers
            with st.spinner("Loading watchlist data…"):
                metrics = [get_watchlist_metrics(t) for t in st.session_state.watchlist]

            # Alerts section
            all_alerts = [(m["ticker"], a) for m in metrics
                          for a in m.get("alerts", []) if m.get("error") is None]
            if all_alerts:
                st.subheader("🚨 Active Alerts")
                for tkr, alert in all_alerts:
                    st.warning(f"**{tkr}**: {alert}")
                st.divider()

            # Build display table
            rows = []
            for m in metrics:
                if m.get("error"):
                    rows.append({"Ticker": m["ticker"], "Error": m["error"]})
                    continue
                chg = m["change_pct"]
                bias = m["bias"]
                rows.append({
                    "Ticker":         m["ticker"],
                    "Name":           m["name"][:20],
                    "Price":          f"${m['price']:.2f}",
                    "Change":         f"{chg:+.2f}%",
                    "RSI":            f"{m['rsi']:.1f}" if m["rsi"] else "N/A",
                    "SMA Signal":     m["sma_signal"],
                    "Vs SMA50":       m["price_vs_sma50"],
                    "Vol/Avg":        f"{m['vol_ratio']:.1f}x",
                    "Bias":           bias,
                })

            df_wl = pd.DataFrame(rows)

            def _color_row(row):
                bias = row.get("Bias", "")
                if bias == "Bullish":
                    return ["background-color: #0D2818"] * len(row)
                elif bias == "Bearish":
                    return ["background-color: #2D0D0D"] * len(row)
                return [""] * len(row)

            st.dataframe(
                df_wl.style.apply(_color_row, axis=1),
                use_container_width=True,
                hide_index=True,
            )

    # ═══════════════════════════════════════════════════════════════════════════
    # PORTFOLIO TAB
    # ═══════════════════════════════════════════════════════════════════════════
    with tab_port:
        # Add position form
        with st.expander("➕ Add Position", expanded=False):
            pc1, pc2, pc3 = st.columns(3)
            pt = pc1.text_input("Ticker", key="port_ticker").upper().strip()
            pp = pc2.number_input("Buy Price ($)", min_value=0.01, step=0.01,
                                  key="port_price")
            ps = pc3.number_input("Shares", min_value=0.001, step=1.0,
                                  key="port_shares")
            if st.button("Add Position", key="port_add"):
                if pt and pp > 0 and ps > 0:
                    # Check for duplicate
                    existing = [p for p in st.session_state.portfolio
                                if p["ticker"] == pt]
                    if existing:
                        st.error(f"{pt} already in portfolio. Remove first.")
                    else:
                        st.session_state.portfolio.append(
                            {"ticker": pt, "buy_price": pp, "shares": ps}
                        )
                        save_portfolio(st.session_state.portfolio)
                        st.cache_data.clear()
                        st.rerun()

        # Remove position
        if st.session_state.portfolio:
            port_tickers = [p["ticker"] for p in st.session_state.portfolio]
            to_del = st.selectbox("Remove Position", ["—"] + port_tickers, key="port_del")
            if st.button("Remove", key="port_del_btn") and to_del != "—":
                st.session_state.portfolio = [
                    p for p in st.session_state.portfolio if p["ticker"] != to_del
                ]
                save_portfolio(st.session_state.portfolio)
                st.cache_data.clear()
                st.rerun()

        st.divider()

        if not st.session_state.portfolio:
            st.info("No positions yet. Add your first position above.")
        else:
            with st.spinner("Computing portfolio P&L…"):
                port_df = compute_portfolio(st.session_state.portfolio)

            if port_df.empty:
                st.warning("Could not compute portfolio metrics.")
            else:
                total_cost  = port_df["Cost Basis"].sum()
                total_value = port_df["Value"].sum()
                total_pnl   = port_df["P&L $"].sum()
                total_pnl_pct = (total_value - total_cost) / total_cost * 100 if total_cost > 0 else 0

                sm1, sm2, sm3, sm4 = st.columns(4)
                sm1.metric("Total Cost",  f"${total_cost:,.2f}")
                sm2.metric("Total Value", f"${total_value:,.2f}")
                sm3.metric("Total P&L",   f"${total_pnl:,.2f}",
                           delta=f"{total_pnl_pct:+.2f}%")
                sm4.metric("Positions",   len(port_df))

                st.divider()

                # Styled table
                def _style_pnl(val):
                    if isinstance(val, (int, float)):
                        c = "#30D158" if val >= 0 else "#FF3B30"
                        return f"color: {c}; font-weight: bold"
                    if isinstance(val, str) and "%" in val:
                        try:
                            v = float(val.replace("%","").replace("+",""))
                            c = "#30D158" if v >= 0 else "#FF3B30"
                            return f"color: {c}"
                        except Exception:
                            pass
                    return ""

                display_df = port_df.copy()
                for col in ["Buy Price", "Current", "Cost Basis", "Value", "P&L $"]:
                    if col in display_df.columns:
                        display_df[col] = display_df[col].map(lambda x: f"${x:,.2f}")
                display_df["P&L %"]    = port_df["P&L %"].map(lambda x: f"{x:+.2f}%")
                display_df["Weight %"] = port_df["Weight %"].map(lambda x: f"{x:.1f}%")

                st.dataframe(display_df, use_container_width=True, hide_index=True)

                # Pie chart
                fig_pie = px.pie(
                    port_df,
                    names="Ticker",
                    values="Value",
                    title="Portfolio Allocation",
                    hole=0.45,
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_pie.update_layout(
                    height=300,
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#FAFAFA",
                    margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(fig_pie, use_container_width=True,
                                config={"displayModeBar": False})
