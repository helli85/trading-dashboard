"""
Page 2: Stock Screener & Analysis
- Candlestick chart with configurable period
- Technical indicators overlay (RSI, MACD, BBands, SMAs, EMAs, ATR, StochRSI)
- Signal summary
- Fundamentals + valuation score
- Earnings history, analyst ratings, insider trades
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from datetime import datetime

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_fetcher import (
    get_stock_history, get_fundamentals,
    get_earnings_history, get_analyst_ratings, get_insider_trades,
)
from utils.indicators import add_all_indicators, get_signal_summary
from utils.scoring import (
    calculate_fundamental_score, fmt_large, fmt_pct, fmt_num,
)

PERIOD_MAP = {"1M": "1mo", "3M": "3mo", "6M": "6mo", "1Y": "1y", "5Y": "5y"}


# ── Chart builder ─────────────────────────────────────────────────────────────

def build_chart(df: pd.DataFrame, ticker: str, show_indicators: dict) -> go.Figure:
    """Build multi-panel interactive chart."""
    panels = 1
    row_heights = [0.55]

    if show_indicators.get("RSI") or show_indicators.get("StochRSI"):
        panels += 1; row_heights.append(0.20)
    if show_indicators.get("MACD"):
        panels += 1; row_heights.append(0.20)

    # Normalize heights
    total = sum(row_heights)
    row_heights = [h / total for h in row_heights]

    # Row 1 has a secondary y-axis for volume; other rows do not
    specs = [[{"secondary_y": True}]] + [[{"secondary_y": False}]] * (panels - 1)

    fig = make_subplots(
        rows=panels, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=row_heights,
        specs=specs,
        subplot_titles=None,
    )

    # ── Candlestick (primary y) ───────────────────────────────────────────────
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"],  close=df["Close"],
        name=ticker,
        increasing_line_color="#30D158",
        decreasing_line_color="#FF3B30",
    ), row=1, col=1, secondary_y=False)

    # Volume bars (secondary y of row 1 — does not conflict with indicator rows)
    colors = ["#30D158" if c >= o else "#FF3B30"
              for o, c in zip(df["Open"], df["Close"])]
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"],
        name="Volume", marker_color=colors, opacity=0.4,
    ), row=1, col=1, secondary_y=True)

    # Hide volume y-axis labels/grid
    fig.update_yaxes(showgrid=False, showticklabels=False,
                     row=1, col=1, secondary_y=True)

    # Overlay indicators on price chart
    if show_indicators.get("SMA50") and "SMA50" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["SMA50"], name="SMA 50",
            line=dict(color="#FFD60A", width=1.5, dash="dot"),
        ), row=1, col=1)

    if show_indicators.get("SMA200") and "SMA200" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["SMA200"], name="SMA 200",
            line=dict(color="#FF9F0A", width=1.5),
        ), row=1, col=1)

    if show_indicators.get("EMA12") and "EMA12" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["EMA12"], name="EMA 12",
            line=dict(color="#BF5AF2", width=1.2, dash="dot"),
        ), row=1, col=1)

    if show_indicators.get("EMA26") and "EMA26" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["EMA26"], name="EMA 26",
            line=dict(color="#8A2BE2", width=1.2),
        ), row=1, col=1)

    if show_indicators.get("Bollinger") and "BB_Upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Upper"], name="BB Upper",
            line=dict(color="#5AC8FA", width=1, dash="dash"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["BB_Lower"], name="BB Lower",
            line=dict(color="#5AC8FA", width=1, dash="dash"),
            fill="tonexty", fillcolor="rgba(90,200,250,0.05)",
        ), row=1, col=1)

    # ── RSI / StochRSI panel ──────────────────────────────────────────────────
    cur_row = 2
    if show_indicators.get("RSI") and "RSI" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["RSI"], name="RSI(14)",
            line=dict(color="#FF9F0A", width=1.5),
        ), row=cur_row, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color="#FF3B30",
                      opacity=0.6, row=cur_row, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color="#30D158",
                      opacity=0.6, row=cur_row, col=1)
        fig.update_yaxes(title_text="RSI", range=[0, 100],
                         row=cur_row, col=1)

    if show_indicators.get("StochRSI") and "StochRSI_K" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["StochRSI_K"] * 100, name="StochRSI %K",
            line=dict(color="#00D4AA", width=1.2),
        ), row=cur_row, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["StochRSI_D"] * 100, name="StochRSI %D",
            line=dict(color="#BF5AF2", width=1.2),
        ), row=cur_row, col=1)
        fig.update_yaxes(title_text="Stoch RSI", range=[0, 100],
                         row=cur_row, col=1)

    if show_indicators.get("RSI") or show_indicators.get("StochRSI"):
        cur_row += 1

    # ── MACD panel ────────────────────────────────────────────────────────────
    if show_indicators.get("MACD") and "MACD" in df.columns:
        colors_hist = ["#30D158" if v >= 0 else "#FF3B30"
                       for v in df["MACD_Hist"].fillna(0)]
        fig.add_trace(go.Bar(
            x=df.index, y=df["MACD_Hist"], name="MACD Hist",
            marker_color=colors_hist, opacity=0.7,
        ), row=cur_row, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD"], name="MACD",
            line=dict(color="#5AC8FA", width=1.5),
        ), row=cur_row, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["MACD_Signal"], name="Signal",
            line=dict(color="#FF9F0A", width=1.5),
        ), row=cur_row, col=1)
        fig.update_yaxes(title_text="MACD", row=cur_row, col=1)

    # ── Layout ────────────────────────────────────────────────────────────────
    fig.update_layout(
        height=650,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01,
            xanchor="left", x=0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=30, b=0),
        font_color="#FAFAFA",
    )
    fig.update_xaxes(
        gridcolor="#1C2333", showgrid=True,
        zeroline=False,
    )
    # Apply grid styling to all primary y-axes
    fig.update_yaxes(
        gridcolor="#1C2333", showgrid=True,
        zeroline=False,
    )
    # Re-apply after the bulk update: keep volume secondary axis hidden
    fig.update_yaxes(
        showgrid=False, showticklabels=False,
        row=1, col=1, secondary_y=True,
    )
    return fig


# ── Main page function ────────────────────────────────────────────────────────

def show():
    st.title("🔍 Stock Screener & Analysis")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Ticker input ──────────────────────────────────────────────────────────
    col_in, col_per = st.columns([3, 2])
    with col_in:
        ticker = st.text_input(
            "Enter Ticker Symbol", value="AAPL", placeholder="e.g. NVDA, MSFT, TSLA"
        ).upper().strip()
    with col_per:
        period_label = st.radio(
            "Chart Period", list(PERIOD_MAP.keys()), horizontal=True, index=3
        )

    if not ticker:
        st.info("Enter a ticker symbol to begin analysis.")
        return

    period = PERIOD_MAP[period_label]

    # ── Load data ─────────────────────────────────────────────────────────────
    with st.spinner(f"Loading data for {ticker}…"):
        df   = get_stock_history(ticker, period)
        fund = get_fundamentals(ticker)

    if df.empty:
        st.error(f"No data found for ticker **{ticker}**. "
                 "Please check the symbol and try again.")
        return

    # Company name header
    name = fund.get("shortName") or fund.get("longName") or ticker
    st.subheader(f"{name} ({ticker})")

    sector = fund.get("sector") or "—"
    industry = fund.get("industry") or "—"
    mktcap = fmt_large(fund.get("marketCap"))
    st.caption(f"Sector: **{sector}** | Industry: **{industry}** | Market Cap: **{mktcap}**")

    # ── Current price metrics ─────────────────────────────────────────────────
    if len(df) >= 2:
        curr  = df["Close"].iloc[-1]
        prev  = df["Close"].iloc[-2]
        chg   = (curr - prev) / prev * 100
        high52 = fund.get("fiftyTwoWeekHigh")
        low52  = fund.get("fiftyTwoWeekLow")
        beta   = fund.get("beta")

        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        mc1.metric("Price",         f"${curr:.2f}",
                   f"{chg:+.2f}%")
        mc2.metric("52W High",      f"${high52:.2f}" if high52 else "N/A")
        mc3.metric("52W Low",       f"${low52:.2f}"  if low52  else "N/A")
        mc4.metric("Beta",          f"{beta:.2f}"    if beta   else "N/A")
        vol = df["Volume"].iloc[-1]
        avg_vol = fund.get("averageVolume") or 1
        mc5.metric("Volume vs Avg", f"{vol/avg_vol:.1f}x" if avg_vol else "N/A")

    st.divider()

    # ── Indicator toggles ─────────────────────────────────────────────────────
    with st.expander("⚙️  Show/Hide Indicators", expanded=True):
        ic1, ic2, ic3, ic4, ic5, ic6, ic7 = st.columns(7)
        show_rsi   = ic1.checkbox("RSI",        value=True)
        show_macd  = ic2.checkbox("MACD",       value=True)
        show_bb    = ic3.checkbox("Bollinger",  value=True)
        show_sma50 = ic4.checkbox("SMA 50",     value=True)
        show_s200  = ic5.checkbox("SMA 200",    value=True)
        show_ema   = ic6.checkbox("EMA 12/26",  value=False)
        show_srsi  = ic7.checkbox("Stoch RSI",  value=False)

    show_inds = {
        "RSI":      show_rsi,
        "MACD":     show_macd,
        "Bollinger":show_bb,
        "SMA50":    show_sma50,
        "SMA200":   show_s200,
        "EMA12":    show_ema,
        "EMA26":    show_ema,
        "StochRSI": show_srsi,
    }

    # ── Enrich dataframe with indicators ─────────────────────────────────────
    df_ind = add_all_indicators(df)

    # ── Chart ─────────────────────────────────────────────────────────────────
    fig = build_chart(df_ind, ticker, show_inds)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": True})

    st.divider()

    # ── Signal Summary + Fundamentals side-by-side ───────────────────────────
    col_sig, col_fund = st.columns([1, 2])

    with col_sig:
        st.subheader("📡 Technical Signal")
        sig = get_signal_summary(df_ind)
        score = sig["score"]
        label = sig["label"]
        color = {"Bullish": "#30D158", "Bearish": "#FF3B30"}.get(label, "#FFD60A")
        st.markdown(
            f"<h2 style='text-align:center;color:{color}'>{label}</h2>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<p style='text-align:center;color:{color};font-size:1.4rem'>"
            f"Score: {score:+d}</p>",
            unsafe_allow_html=True,
        )
        st.caption("Components:")
        for ind_name, comp in sig.get("components", {}).items():
            sig_val = comp.get("signal", 0)
            ind_col = "#30D158" if sig_val > 0 else ("#FF3B30" if sig_val < 0 else "#888")
            arrow   = "▲" if sig_val > 0 else ("▼" if sig_val < 0 else "—")
            st.markdown(
                f"<span style='color:{ind_col}'>{arrow}</span> "
                f"**{ind_name}**: {comp.get('value','')}",
                unsafe_allow_html=True,
            )

    with col_fund:
        st.subheader("📊 Fundamentals")
        if not fund or all(v is None for v in fund.values()):
            st.info("Fundamental data not available for this ticker.")
        else:
            score_data = calculate_fundamental_score(fund)
            sc_color = "#30D158" if score_data["score"] >= 6 else \
                       ("#FFD60A" if score_data["score"] >= 4 else "#FF3B30")

            # Score badge
            st.markdown(
                f"**Valuation Score:** "
                f"<span style='color:{sc_color};font-size:1.3rem;font-weight:bold'>"
                f"{score_data['score']}/10</span>"
                f" — {score_data['recommendation']}",
                unsafe_allow_html=True,
            )

            f1, f2 = st.columns(2)
            pe    = fund.get("trailingPE")
            fpe   = fund.get("forwardPE")
            pb    = fund.get("priceToBook")
            ps    = fund.get("priceToSalesTrailing12Months")
            evebi = fund.get("enterpriseToEbitda")
            div   = fund.get("dividendYield")
            pay   = fund.get("payoutRatio")
            roe   = fund.get("returnOnEquity")
            de    = fund.get("debtToEquity")
            fcf   = fund.get("freeCashflow")
            revg  = fund.get("revenueGrowth")
            earng = fund.get("earningsGrowth")

            with f1:
                st.metric("P/E (TTM)",         f"{pe:.1f}x"   if pe   else "N/A")
                st.metric("Forward P/E",        f"{fpe:.1f}x"  if fpe  else "N/A")
                st.metric("P/B",               f"{pb:.2f}x"   if pb   else "N/A")
                st.metric("P/S",               f"{ps:.2f}x"   if ps   else "N/A")
                st.metric("EV/EBITDA",         f"{evebi:.1f}x" if evebi else "N/A")
                st.metric("Dividend Yield",     fmt_pct(div))
            with f2:
                st.metric("Payout Ratio",       fmt_pct(pay))
                st.metric("ROE",               fmt_pct(roe))
                st.metric("Debt/Equity",        f"{de:.2f}"    if de is not None else "N/A")
                st.metric("Free Cash Flow",     fmt_large(fcf))
                st.metric("Revenue Growth",     fmt_pct(revg))
                st.metric("Earnings Growth",    fmt_pct(earng))

            # Score breakdown bar chart
            breakdown = score_data.get("breakdown", {})
            if breakdown:
                bd_df = pd.DataFrame(
                    list(breakdown.items()), columns=["Metric", "Score"]
                )
                fig_sc = go.Figure(go.Bar(
                    x=bd_df["Score"], y=bd_df["Metric"],
                    orientation="h",
                    marker_color=[
                        "#30D158" if v >= 6 else ("#FFD60A" if v >= 4 else "#FF3B30")
                        for v in bd_df["Score"]
                    ],
                    text=[f"{v:.1f}" for v in bd_df["Score"]],
                    textposition="outside",
                ))
                fig_sc.update_layout(
                    height=220,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#FAFAFA",
                    xaxis=dict(range=[0, 10], gridcolor="#1C2333"),
                    yaxis=dict(gridcolor="#1C2333"),
                    margin=dict(l=0, r=30, t=10, b=0),
                )
                st.plotly_chart(fig_sc, use_container_width=True,
                                config={"displayModeBar": False})

    st.divider()

    # ── Earnings + Analyst + Insider ─────────────────────────────────────────
    tab_earn, tab_anal, tab_ins = st.tabs(
        ["📅 Earnings History", "🎯 Analyst Ratings", "💼 Insider Trading"]
    )

    with tab_earn:
        with st.spinner("Loading earnings data…"):
            earn_df = get_earnings_history(ticker)
        if earn_df.empty:
            st.info("No earnings history available.")
        else:
            st.dataframe(
                earn_df.style.highlight_null(color="#2A2D35"),
                use_container_width=True,
            )

    with tab_anal:
        with st.spinner("Loading analyst data…"):
            anal = get_analyst_ratings(ticker)
        if not anal or all(v is None for v in anal.values()):
            st.info("Analyst data not available.")
        else:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Consensus",    str(anal.get("rec_key") or "N/A").title())
            a2.metric("Avg Target",   f"${anal['target_mean']:.2f}"
                      if anal.get("target_mean") else "N/A")
            a3.metric("High Target",  f"${anal['target_high']:.2f}"
                      if anal.get("target_high") else "N/A")
            a4.metric("# Analysts",   str(anal.get("num_analysts") or "N/A"))

    with tab_ins:
        with st.spinner("Loading insider data…"):
            ins_df = get_insider_trades(ticker)
        if ins_df.empty:
            st.info("No recent insider transaction data available.")
        else:
            st.dataframe(ins_df, use_container_width=True)
