"""
US Market Trading Dashboard — main entry point.
Run with: streamlit run app.py
"""

import sys
import os

# Ensure the dashboard directory is on the Python path so all imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st

st.set_page_config(
    page_title="US Market Trading Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Navigation ────────────────────────────────────────────────────────────────

PAGES = {
    "📊 Market Overview":           "views.market_overview",
    "🔍 Stock Screener & Analysis": "views.screener",
    "📰 News & Sentiment":          "views.news_sentiment",
    "⭐ Watchlist & Portfolio":     "views.watchlist",
    "🌍 Economic Calendar & Macro": "views.macro",
    "⚙️  Trading Signals & Backtest":"views.backtesting",
}

with st.sidebar:
    st.title("📈 Trading Dashboard")
    st.caption("US Market Intelligence")
    st.divider()
    page_name = st.radio("Navigate to", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("Data: yfinance • Free tier\nRefreshes every 5 min")

# ── Dynamic page loading ──────────────────────────────────────────────────────

module_path = PAGES[page_name]

try:
    import importlib
    mod = importlib.import_module(module_path)
    if hasattr(mod, "show"):
        mod.show()
    else:
        st.error(f"Page module `{module_path}` has no `show()` function.")
except Exception as exc:
    st.error(f"Failed to load page: {exc}")
    st.exception(exc)
