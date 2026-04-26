"""
Page 3: News & Sentiment
- RSS aggregation from multiple free sources
- Keyword filtering
- Per-article sentiment (Bullish/Bearish/Neutral)
- 7-day sentiment trend chart
- High-impact news section
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from datetime import datetime

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.sentiment import (
    fetch_all_news, filter_news_by_keyword,
    get_daily_sentiment_trend, get_high_impact_news,
)


LABEL_COLORS = {
    "Bullish": "#30D158",
    "Bearish": "#FF3B30",
    "Neutral": "#888888",
}

LABEL_EMOJIS = {
    "Bullish": "🟢",
    "Bearish": "🔴",
    "Neutral": "⚪",
}


def _sentiment_trend_chart(trend_df: pd.DataFrame) -> go.Figure:
    if trend_df.empty:
        return go.Figure()

    colors = [
        "#30D158" if v > 0.05 else ("#FF3B30" if v < -0.05 else "#888888")
        for v in trend_df["avg_sentiment"]
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=trend_df["date"],
        y=trend_df["avg_sentiment"],
        marker_color=colors,
        name="Avg Sentiment",
        hovertemplate=(
            "<b>%{x|%b %d}</b><br>"
            "Sentiment: %{y:.3f}<br>"
            "<extra></extra>"
        ),
    ))
    fig.add_hline(y=0, line_color="#555", line_dash="dot")
    fig.update_layout(
        height=200,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0E1117",
        font_color="#FAFAFA",
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(gridcolor="#1C2333"),
        yaxis=dict(gridcolor="#1C2333", title="Sentiment Score"),
        showlegend=False,
    )
    return fig


def _render_article(row: pd.Series, idx: int):
    """Render a single news article card."""
    label  = row.get("label", "Neutral")
    color  = LABEL_COLORS.get(label, "#888")
    emoji  = LABEL_EMOJIS.get(label, "⚪")
    score  = row.get("sentiment", 0)
    pub    = row.get("published")
    ts_str = pub.strftime("%b %d, %H:%M UTC") if pd.notna(pub) else "Unknown"

    with st.container():
        col_badge, col_body = st.columns([1, 8])
        with col_badge:
            st.markdown(
                f"<div style='background:{color}22;border-left:3px solid {color};"
                f"border-radius:4px;padding:6px 8px;text-align:center;"
                f"margin-top:4px'>"
                f"<span style='font-size:1.1rem'>{emoji}</span><br>"
                f"<span style='color:{color};font-size:0.75rem;font-weight:bold'>"
                f"{label}</span><br>"
                f"<span style='color:#888;font-size:0.65rem'>{score:+.2f}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        with col_body:
            url  = row.get("url", "")
            link = f"[{row['title']}]({url})" if url else row["title"]
            st.markdown(f"**{link}**")
            st.caption(
                f"📰 {row.get('source','Unknown')} &nbsp;|&nbsp; 🕒 {ts_str}"
            )
        st.markdown("<hr style='margin:4px 0;border-color:#1C2333'>",
                    unsafe_allow_html=True)


# ── Main page function ────────────────────────────────────────────────────────

def show():
    st.title("📰 News & Sentiment")
    st.caption(f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Controls ──────────────────────────────────────────────────────────────
    col_kw, col_src, col_lim = st.columns([3, 2, 1])
    with col_kw:
        keyword = st.text_input(
            "Filter by Ticker or Keyword",
            placeholder="e.g. AAPL, inflation, Fed…",
        ).strip()
    with col_src:
        sent_filter = st.multiselect(
            "Sentiment Filter",
            ["Bullish", "Neutral", "Bearish"],
            default=["Bullish", "Neutral", "Bearish"],
        )
    with col_lim:
        max_articles = st.selectbox("Max Articles", [25, 50, 100], index=0)

    # ── Fetch news ────────────────────────────────────────────────────────────
    with st.spinner("Fetching news from RSS feeds…"):
        all_news = fetch_all_news(max_per_feed=30)

    if all_news.empty:
        st.warning(
            "Could not retrieve news at this time. "
            "Some RSS feeds may be temporarily unavailable."
        )
        return

    # Apply keyword filter
    filtered = filter_news_by_keyword(all_news, keyword) if keyword else all_news.copy()

    # Apply sentiment filter
    if sent_filter:
        filtered = filtered[filtered["label"].isin(sent_filter)]

    st.divider()

    # ── Stats row ─────────────────────────────────────────────────────────────
    total   = len(filtered)
    bull_n  = (filtered["label"] == "Bullish").sum()
    bear_n  = (filtered["label"] == "Bearish").sum()
    neut_n  = (filtered["label"] == "Neutral").sum()
    avg_sent = filtered["sentiment"].mean() if not filtered.empty else 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Articles", total)
    m2.metric("🟢 Bullish",     bull_n)
    m3.metric("⚪ Neutral",      neut_n)
    m4.metric("🔴 Bearish",      bear_n)
    overall_label = ("Bullish 🟢" if avg_sent > 0.05
                     else "Bearish 🔴" if avg_sent < -0.05 else "Neutral ⚪")
    m5.metric("Avg Sentiment",  f"{avg_sent:+.3f}",
              delta=overall_label)

    st.divider()

    # ── Sentiment Trend Chart ─────────────────────────────────────────────────
    st.subheader("📈 7-Day Sentiment Trend")
    trend_df = get_daily_sentiment_trend(all_news, days=7)
    if trend_df.empty:
        st.info("Not enough dated articles to build a trend chart.")
    else:
        st.plotly_chart(
            _sentiment_trend_chart(trend_df),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.divider()

    # ── High Impact News ──────────────────────────────────────────────────────
    high_impact = get_high_impact_news(filtered, threshold=0.35)
    if not high_impact.empty:
        st.subheader(f"⚡ Breaking / High-Impact News ({len(high_impact)})")
        for i, (_, row) in enumerate(high_impact.head(5).iterrows()):
            _render_article(row, i)
        st.divider()

    # ── Main news feed ────────────────────────────────────────────────────────
    st.subheader(f"📋 All News ({total} articles)")
    if filtered.empty:
        st.info("No articles match your current filters.")
    else:
        display = filtered.head(max_articles)
        for i, (_, row) in enumerate(display.iterrows()):
            _render_article(row, i)
