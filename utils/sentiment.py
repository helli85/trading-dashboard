"""
News fetching and sentiment analysis.
Uses feedparser for RSS + TextBlob + finance keyword dictionary.
"""

import feedparser
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import streamlit as st
import re

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

# ── Finance Keyword Dictionaries ─────────────────────────────────────────────

BULLISH_KEYWORDS = {
    "surge", "surging", "soar", "soaring", "rally", "rallying", "jump", "jumping",
    "gain", "gains", "rise", "rising", "climb", "beat", "beats", "exceeds",
    "upgrade", "upgrades", "outperform", "buy", "strong", "growth", "record",
    "high", "positive", "profit", "revenue", "earnings beat", "upside",
    "bull", "bullish", "momentum", "breakout", "support", "opportunity",
    "expansion", "robust", "exceeds expectations", "blowout",
}

BEARISH_KEYWORDS = {
    "plunge", "plunging", "crash", "crashing", "fall", "falling", "drop",
    "decline", "miss", "misses", "below", "downgrade", "downgrades",
    "underperform", "sell", "weak", "loss", "losses", "recession", "layoffs",
    "cut", "reduce", "warning", "concern", "risk", "bear", "bearish",
    "breakdown", "resistance", "downside", "disappointing", "earnings miss",
    "below expectations", "slowdown", "contraction",
}

# ── RSS Feed Sources ──────────────────────────────────────────────────────────

RSS_FEEDS = {
    "Reuters Business":  "https://feeds.reuters.com/reuters/businessNews",
    "CNBC":             "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "MarketWatch":      "https://feeds.marketwatch.com/marketwatch/topstories",
    "Yahoo Finance":    "https://finance.yahoo.com/news/rssindex",
    "Seeking Alpha":    "https://seekingalpha.com/feed.xml",
    "Investing.com":    "https://www.investing.com/rss/news.rss",
}


def _parse_date(entry) -> datetime:
    """Extract publish date from an RSS entry."""
    for field in ("published_parsed", "updated_parsed"):
        t = getattr(entry, field, None)
        if t:
            try:
                return datetime(*t[:6])
            except Exception:
                pass
    return datetime.utcnow()


def analyze_sentiment(text: str) -> float:
    """
    Return sentiment score: -1 (bearish) to +1 (bullish).
    Combines TextBlob polarity with finance keyword counting.
    """
    if not text:
        return 0.0

    text_lower = text.lower()
    words      = set(re.findall(r'\b\w+\b', text_lower))

    bull_count = len(words & BULLISH_KEYWORDS)
    bear_count = len(words & BEARISH_KEYWORDS)
    keyword_score = (bull_count - bear_count) / max(bull_count + bear_count, 1)

    tb_score = 0.0
    if TEXTBLOB_AVAILABLE:
        try:
            blob = TextBlob(text)
            tb_score = blob.sentiment.polarity
        except Exception:
            pass

    # Blend: 60% keyword, 40% TextBlob
    return round(0.6 * keyword_score + 0.4 * tb_score, 3)


def score_to_label(score: float) -> str:
    if score > 0.1:
        return "Bullish"
    elif score < -0.1:
        return "Bearish"
    return "Neutral"


@st.cache_data(ttl=900)
def fetch_all_news(max_per_feed: int = 20) -> pd.DataFrame:
    """
    Fetch articles from all configured RSS feeds.
    Returns DataFrame with: title, source, url, published, sentiment, label.
    """
    articles = []
    headers  = {"User-Agent": "Mozilla/5.0 (compatible; NewsFetcher/1.0)"}

    for source, url in RSS_FEEDS.items():
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:max_per_feed]:
                title     = getattr(entry, "title", "")
                link      = getattr(entry, "link", "")
                summary   = getattr(entry, "summary", "")
                published = _parse_date(entry)
                combined  = f"{title}. {summary}"
                score     = analyze_sentiment(combined)
                articles.append({
                    "title":     title,
                    "source":    source,
                    "url":       link,
                    "published": published,
                    "sentiment": score,
                    "label":     score_to_label(score),
                    "text":      combined[:500],
                })
        except Exception:
            pass

    if not articles:
        return pd.DataFrame()

    df = pd.DataFrame(articles)
    df["published"] = pd.to_datetime(df["published"], utc=True, errors="coerce")
    df = df.dropna(subset=["published"])
    df = df.sort_values("published", ascending=False).reset_index(drop=True)
    return df


def filter_news_by_keyword(df: pd.DataFrame, keyword: str) -> pd.DataFrame:
    """Filter news DataFrame to rows mentioning `keyword`."""
    if df.empty or not keyword:
        return df
    kw = keyword.lower()
    mask = df["title"].str.lower().str.contains(kw, na=False) | \
           df["text"].str.lower().str.contains(kw, na=False)
    return df[mask].reset_index(drop=True)


def get_daily_sentiment_trend(df: pd.DataFrame, days: int = 7) -> pd.DataFrame:
    """Aggregate average sentiment per day over the last `days` days."""
    if df.empty:
        return pd.DataFrame()

    cutoff = pd.Timestamp.utcnow() - pd.Timedelta(days=days)
    recent = df[df["published"] >= cutoff].copy()
    if recent.empty:
        return pd.DataFrame()

    recent["date"] = recent["published"].dt.date
    trend = (recent.groupby("date")["sentiment"]
             .agg(["mean", "count"])
             .reset_index()
             .rename(columns={"mean": "avg_sentiment", "count": "article_count"}))
    trend["date"] = pd.to_datetime(trend["date"])
    return trend.sort_values("date")


def get_high_impact_news(df: pd.DataFrame, threshold: float = 0.4) -> pd.DataFrame:
    """Return articles with |sentiment| >= threshold (high impact)."""
    if df.empty:
        return pd.DataFrame()
    return df[df["sentiment"].abs() >= threshold].reset_index(drop=True)
