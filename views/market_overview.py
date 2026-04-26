"""
Page 1: Market Overview
- Major US indices with sparklines
- Fear & Greed indicator
- Sector heatmap
- S&P 500 top gainers / losers
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime

# Add parent to path (handled by app.py, but keep for standalone testing)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_fetcher import (
    get_index_data, get_sector_performance,
    get_sp500_movers, get_vix_fear_greed,
)


# ── Helper chart builders ─────────────────────────────────────────────────────

def _sparkline(values: list, color: str = "#00D4AA") -> go.Figure:
    if color.startswith("#") and len(color) == 7:
        fillcolor = f"rgba({int(color[1:3], 16)},{int(color[3:5], 16)},{int(color[5:7], 16)},0.15)"
    elif "rgb" in color:
        fillcolor = color.replace(")", ",0.15)").replace("rgb", "rgba")
    else:
        fillcolor = color

    fig = go.Figure(go.Scatter(
        y=values, mode="lines",
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor=fillcolor,
    ))
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        height=50, width=120,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


def _fear_greed_gauge(score: int) -> go.Figure:
    if score <= 20:
        color = "#FF2D55"
    elif score <= 40:
        color = "#FF9500"
    elif score <= 60:
        color = "#FFD60A"
    elif score <= 80:
        color = "#30D158"
    else:
        color = "#00D4AA"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1,
                     "tickcolor": "#888", "tickvals": [0,20,40,60,80,100],
                     "ticktext": ["Ext\nFear","Fear","","Neutral","Greed","Ext\nGreed"]},
            "bar":  {"color": color},
            "bgcolor": "#1C2333",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  20], "color": "#3D1E2A"},
                {"range": [20, 40], "color": "#3D2E18"},
                {"range": [40, 60], "color": "#2A2D1A"},
                {"range": [60, 80], "color": "#1A2E1E"},
                {"range": [80,100], "color": "#1A2E2D"},
            ],
        },
        number={"font": {"size": 40, "color": color}},
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
    )
    return fig


def _sector_heatmap(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return go.Figure()

    # Color scale: red (negative) → white (0) → green (positive)
    vals   = df["change_pct"].tolist()
    labels = df["sector"].tolist()
    texts  = [f"{v:+.2f}%" for v in vals]

    fig = go.Figure(go.Treemap(
        labels=labels,
        parents=[""] * len(labels),
        values=[1] * len(labels),     # equal size boxes
        customdata=list(zip(vals, texts)),
        text=texts,
        textinfo="label+text",
        hovertemplate="<b>%{label}</b><br>Change: %{customdata[1]}<extra></extra>",
        marker=dict(
            colors=vals,
            colorscale=[
                [0.0,  "#8B0000"],
                [0.35, "#CC0000"],
                [0.5,  "#2A2D35"],
                [0.65, "#007A33"],
                [1.0,  "#00C853"],
            ],
            cmid=0,
            showscale=True,
            colorbar=dict(
                title="% Change",
                thickness=10,
                len=0.8,
                tickfont=dict(color="#FAFAFA"),
                titlefont=dict(color="#FAFAFA"),
            ),
        ),
    ))
    fig.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
    )
    return fig


# ── Main page function ────────────────────────────────────────────────────────

def show():
    st.title("📊 Market Overview")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} UTC")
    st.divider()

    # ── Fetch data (with spinner) ─────────────────────────────────────────────
    with st.spinner("Loading market data…"):
        idx_df      = get_index_data()
        sector_df   = get_sector_performance()
        gainers, losers = get_sp500_movers(5)
        fg_data     = get_vix_fear_greed()

    # ── Row 1: Index cards ────────────────────────────────────────────────────
    st.subheader("Major US Indices")
    if idx_df.empty:
        st.warning("Unable to load index data. Check your internet connection.")
    else:
        cols = st.columns(len(idx_df))
        for col, (_, row) in zip(cols, idx_df.iterrows()):
            chg   = row["change_pct"]
            color = "#30D158" if chg >= 0 else "#FF3B30"
            arrow = "▲" if chg >= 0 else "▼"
            with col:
                st.metric(
                    label=row["name"],
                    value=f"{row['price']:,.2f}",
                    delta=f"{arrow} {abs(chg):.2f}%",
                    delta_color="normal" if chg >= 0 else "inverse",
                )
                spark = row.get("sparkline", [])
                if len(spark) >= 2:
                    st.plotly_chart(
                        _sparkline(spark, color),
                        use_container_width=False,
                        config={"displayModeBar": False},
                    )

    st.divider()

    # ── Row 2: Fear & Greed + Sector Heatmap ─────────────────────────────────
    col_fg, col_heat = st.columns([1, 2])

    with col_fg:
        st.subheader("Fear & Greed Index")
        if fg_data:
            st.plotly_chart(
                _fear_greed_gauge(fg_data["score"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            label_color = {
                "Extreme Fear": "#FF2D55",
                "Fear":         "#FF9500",
                "Neutral":      "#FFD60A",
                "Greed":        "#30D158",
                "Extreme Greed":"#00D4AA",
            }.get(fg_data["label"], "#FAFAFA")
            st.markdown(
                f"<h3 style='text-align:center;color:{label_color}'>"
                f"{fg_data['label']}</h3>",
                unsafe_allow_html=True,
            )
            det = fg_data.get("details", {})
            if det:
                c1, c2 = st.columns(2)
                with c1:
                    if "vix" in det:
                        st.metric("VIX", f"{det['vix']:.1f}")
                    if "h52" in det:
                        st.metric("52W Highs", det["h52"])
                with c2:
                    if "breadth_pct" in det:
                        st.metric("Above SMA50", f"{det['breadth_pct']:.0f}%")
                    if "l52" in det:
                        st.metric("52W Lows", det["l52"])
        else:
            st.info("Fear & Greed data unavailable.")

    with col_heat:
        st.subheader("Sector Performance Heatmap")
        if sector_df.empty:
            st.warning("Sector data unavailable.")
        else:
            st.plotly_chart(
                _sector_heatmap(sector_df),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    st.divider()

    # ── Row 3: Top Movers ─────────────────────────────────────────────────────
    st.subheader("Top S&P 500 Movers (Today)")
    col_g, col_l = st.columns(2)

    def _mover_table(df: pd.DataFrame, label: str, color: str):
        if df.empty:
            st.info(f"No {label.lower()} data available.")
            return
        st.markdown(f"**{label}**")
        for _, row in df.iterrows():
            chg = row["change_pct"]
            st.markdown(
                f"`{row['ticker']:>6}` &nbsp;"
                f"<span style='color:{color};font-weight:bold'>"
                f"{chg:+.2f}%</span> &nbsp; "
                f"${row['price']:.2f}",
                unsafe_allow_html=True,
            )

    with col_g:
        _mover_table(gainers, "🟢 Top 5 Gainers", "#30D158")
    with col_l:
        _mover_table(losers, "🔴 Top 5 Losers", "#FF3B30")
