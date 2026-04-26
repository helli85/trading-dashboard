"""
Page 5: Economic Calendar & Macro
- Static Fed meeting calendar for 2025/2026
- US Treasury yield curve
- Yield curve (10Y-2Y spread) as recession indicator
- Dollar Index (DXY)
- Commodities overview
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime, date

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_fetcher import get_treasury_yields, get_commodities, get_dxy


# ── Static economic calendar data ─────────────────────────────────────────────

FED_MEETINGS_2025 = [
    {"date": "2025-01-28/29", "type": "FOMC Meeting",    "decision": "Hold 4.25-4.50%"},
    {"date": "2025-03-18/19", "type": "FOMC Meeting",    "decision": "Hold 4.25-4.50%"},
    {"date": "2025-04-30/May 1","type":"FOMC Meeting",   "decision": "TBD"},
    {"date": "2025-06-17/18", "type": "FOMC Meeting",    "decision": "TBD"},
    {"date": "2025-07-29/30", "type": "FOMC Meeting",    "decision": "TBD"},
    {"date": "2025-09-16/17", "type": "FOMC Meeting",    "decision": "TBD"},
    {"date": "2025-10-28/29", "type": "FOMC Meeting",    "decision": "TBD"},
    {"date": "2025-12-09/10", "type": "FOMC Meeting",    "decision": "TBD"},
]

FED_MEETINGS_2026 = [
    {"date": "2026-01-27/28", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-03-17/18", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-04-28/29", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-06-16/17", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-07-28/29", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-09-15/16", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-10-27/28", "type": "FOMC Meeting", "decision": "TBD"},
    {"date": "2026-12-15/16", "type": "FOMC Meeting", "decision": "TBD"},
]

KEY_ECONOMIC_EVENTS = [
    {"release": "CPI (Consumer Price Index)",  "frequency": "Monthly",  "importance": "🔴 High",
     "notes":   "Measures consumer inflation. Key Fed input."},
    {"release": "PPI (Producer Price Index)",  "frequency": "Monthly",  "importance": "🟡 Medium",
     "notes":   "Upstream inflation signal."},
    {"release": "Non-Farm Payrolls (NFP)",     "frequency": "Monthly",  "importance": "🔴 High",
     "notes":   "Employment report — 1st Friday each month."},
    {"release": "GDP (Gross Domestic Product)","frequency": "Quarterly","importance": "🔴 High",
     "notes":   "Economic growth. Recession = 2 negative quarters."},
    {"release": "PCE Price Index",             "frequency": "Monthly",  "importance": "🔴 High",
     "notes":   "Fed's preferred inflation measure."},
    {"release": "Retail Sales",               "frequency": "Monthly",  "importance": "🟡 Medium",
     "notes":   "Consumer spending health."},
    {"release": "ISM Manufacturing PMI",       "frequency": "Monthly",  "importance": "🟡 Medium",
     "notes":   ">50 = expansion."},
    {"release": "Initial Jobless Claims",      "frequency": "Weekly",   "importance": "🟢 Low",
     "notes":   "Labor market indicator."},
    {"release": "FOMC Meeting Minutes",        "frequency": "3 wks post-meeting","importance":"🟡 Medium",
     "notes":   "Detailed Fed deliberations."},
    {"release": "Jackson Hole Symposium",      "frequency": "Annual (Aug)","importance":"🔴 High",
     "notes":   "Major Fed policy signal event."},
]


# ── Chart builders ────────────────────────────────────────────────────────────

def _yield_curve_chart(yields_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = {"2Y": "#FF9F0A", "5Y": "#30D158",
              "10Y": "#5AC8FA", "30Y": "#BF5AF2"}
    for col in ["2Y", "5Y", "10Y", "30Y"]:
        if col in yields_df.columns:
            fig.add_trace(go.Scatter(
                x=yields_df.index,
                y=yields_df[col],
                name=f"{col} Yield",
                line=dict(color=colors.get(col, "#888"), width=2),
            ))
    fig.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left"),
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="Yield (%)"),
        margin=dict(l=0, r=0, t=10, b=0),
        hovermode="x unified",
    )
    return fig


def _spread_chart(yields_df: pd.DataFrame) -> go.Figure:
    if "10Y" not in yields_df.columns or "2Y" not in yields_df.columns:
        return go.Figure()

    spread = yields_df["10Y"] - yields_df["2Y"]
    colors = ["#FF3B30" if v < 0 else "#30D158" for v in spread]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=spread.index,
        y=spread,
        marker_color=colors,
        name="10Y-2Y Spread",
    ))
    fig.add_hline(y=0, line_color="#FF3B30", line_dash="dot", line_width=2)
    # Recession shading annotation
    neg_count = (spread < 0).sum()
    fig.update_layout(
        title_text=f"10Y-2Y Yield Spread ({'⚠️ INVERTED' if neg_count > 10 else '✅ Normal'})",
        title_font_color="#FF9F0A" if neg_count > 10 else "#30D158",
        height=280,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="Spread (%)"),
        margin=dict(l=0, r=0, t=40, b=0),
        showlegend=False,
    )
    return fig


def _dxy_chart(dxy_df: pd.DataFrame) -> go.Figure:
    if dxy_df.empty:
        return go.Figure()
    fig = go.Figure(go.Scatter(
        x=dxy_df.index, y=dxy_df["Close"],
        name="DXY", line=dict(color="#FFD60A", width=2),
        fill="tozeroy", fillcolor="rgba(255,214,10,0.07)",
    ))
    fig.update_layout(
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="DXY"),
        margin=dict(l=0, r=0, t=10, b=0),
        showlegend=False,
    )
    return fig


def _snapshot_yield_bar(yields_df: pd.DataFrame) -> go.Figure:
    """Current yield snapshot as a bar."""
    if yields_df.empty:
        return go.Figure()
    maturities = []
    vals       = []
    for col in ["2Y", "5Y", "10Y", "30Y"]:
        if col in yields_df.columns:
            v = yields_df[col].dropna()
            if not v.empty:
                maturities.append(col)
                vals.append(float(v.iloc[-1]))

    if not maturities:
        return go.Figure()

    colors = ["#FF3B30" if vals[i] < vals[i-1] else "#30D158"
              for i in range(len(vals))]
    colors[0] = "#5AC8FA"  # first bar default

    fig = go.Figure(go.Bar(
        x=maturities, y=vals,
        marker_color=colors,
        text=[f"{v:.2f}%" for v in vals],
        textposition="outside",
    ))
    fig.update_layout(
        height=220,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#FAFAFA",
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="Yield (%)"),
        margin=dict(l=0, r=0, t=10, b=20),
        showlegend=False,
    )
    return fig


# ── Main page function ────────────────────────────────────────────────────────

def show():
    st.title("🌍 Economic Calendar & Macro")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    with st.spinner("Loading macro data…"):
        yields_df = get_treasury_yields()
        comm_df   = get_commodities()
        dxy_df    = get_dxy()

    st.divider()

    # ── Treasury Yields ───────────────────────────────────────────────────────
    st.subheader("📊 US Treasury Yields")
    col_hist, col_snap = st.columns([3, 1])
    with col_hist:
        if yields_df.empty:
            st.warning("Treasury yield data unavailable.")
        else:
            st.plotly_chart(
                _yield_curve_chart(yields_df),
                use_container_width=True,
                config={"displayModeBar": False},
            )
    with col_snap:
        st.caption("Current Yields")
        if not yields_df.empty:
            st.plotly_chart(
                _snapshot_yield_bar(yields_df),
                use_container_width=True,
                config={"displayModeBar": False},
            )
            for col in ["2Y", "5Y", "10Y", "30Y"]:
                if col in yields_df.columns:
                    v = yields_df[col].dropna()
                    if not v.empty:
                        curr = float(v.iloc[-1])
                        prev = float(v.iloc[-2]) if len(v) >= 2 else curr
                        st.metric(f"{col} Treasury", f"{curr:.2f}%",
                                  delta=f"{curr-prev:+.2f}%")

    st.divider()

    # ── Yield Curve Spread ────────────────────────────────────────────────────
    st.subheader("📉 Yield Curve (10Y - Short-Rate Spread)")
    st.caption("Short rate proxy: 13-week T-bill (^IRX). A persistent negative spread has historically preceded recessions.")
    if not yields_df.empty:
        st.plotly_chart(
            _spread_chart(yields_df),
            use_container_width=True,
            config={"displayModeBar": False},
        )
        if "10Y" in yields_df.columns and "2Y" in yields_df.columns:
            latest_spread = float(
                (yields_df["10Y"] - yields_df["2Y"]).dropna().iloc[-1]
            )
            color = "#FF3B30" if latest_spread < 0 else "#30D158"
            st.markdown(
                f"**Current Spread:** "
                f"<span style='color:{color};font-size:1.2rem;font-weight:bold'>"
                f"{latest_spread:+.2f}%</span> "
                f"({'Inverted ⚠️' if latest_spread < 0 else 'Normal ✅'})",
                unsafe_allow_html=True,
            )

    st.divider()

    # ── DXY + Commodities ─────────────────────────────────────────────────────
    col_dxy, col_comm = st.columns([2, 1])

    with col_dxy:
        st.subheader("💵 US Dollar Index (DXY)")
        if dxy_df.empty:
            st.warning("DXY data unavailable.")
        else:
            curr_dxy = float(dxy_df["Close"].iloc[-1])
            prev_dxy = float(dxy_df["Close"].iloc[-2]) if len(dxy_df) >= 2 else curr_dxy
            st.metric("DXY Current", f"{curr_dxy:.2f}",
                      delta=f"{curr_dxy-prev_dxy:+.2f}")
            st.plotly_chart(
                _dxy_chart(dxy_df),
                use_container_width=True,
                config={"displayModeBar": False},
            )

    with col_comm:
        st.subheader("🛢️ Commodities")
        if comm_df.empty:
            st.warning("Commodity data unavailable.")
        else:
            for _, row in comm_df.iterrows():
                chg   = row["change_pct"]
                color = "#30D158" if chg >= 0 else "#FF3B30"
                arrow = "▲" if chg >= 0 else "▼"
                st.markdown(
                    f"**{row['commodity']}** &nbsp;"
                    f"${row['price']:.2f} &nbsp;"
                    f"<span style='color:{color}'>{arrow} {abs(chg):.2f}%</span>",
                    unsafe_allow_html=True,
                )
            st.divider()
            # Mini bar chart
            fig_comm = go.Figure(go.Bar(
                x=comm_df["change_pct"],
                y=comm_df["commodity"],
                orientation="h",
                marker_color=[
                    "#30D158" if v >= 0 else "#FF3B30"
                    for v in comm_df["change_pct"]
                ],
                text=[f"{v:+.2f}%" for v in comm_df["change_pct"]],
                textposition="outside",
            ))
            fig_comm.update_layout(
                height=180,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#FAFAFA",
                xaxis=dict(gridcolor="#1C2333", title="1-Day Change %"),
                yaxis=dict(gridcolor="#1C2333"),
                margin=dict(l=0, r=40, t=0, b=0),
                showlegend=False,
            )
            st.plotly_chart(fig_comm, use_container_width=True,
                            config={"displayModeBar": False})

    st.divider()

    # ── Economic Calendar ─────────────────────────────────────────────────────
    st.subheader("📅 Key Economic Events")
    ec_df = pd.DataFrame(KEY_ECONOMIC_EVENTS)
    st.dataframe(ec_df, use_container_width=True, hide_index=True)

    st.divider()

    # ── Fed Meeting Calendar ──────────────────────────────────────────────────
    st.subheader("🏛️ FOMC Meeting Calendar")
    col_25, col_26 = st.columns(2)

    with col_25:
        st.markdown("**2025**")
        df_25 = pd.DataFrame(FED_MEETINGS_2025)
        st.dataframe(df_25, use_container_width=True, hide_index=True)

    with col_26:
        st.markdown("**2026**")
        df_26 = pd.DataFrame(FED_MEETINGS_2026)
        st.dataframe(df_26, use_container_width=True, hide_index=True)
