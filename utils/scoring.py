"""
Fundamental scoring utilities.
Produces a 1–10 valuation score by comparing key metrics against sector benchmarks.
"""

import pandas as pd
import numpy as np

# ── Sector benchmark medians (approximate, for scoring reference) ─────────────

SECTOR_BENCHMARKS = {
    "Technology":      {"pe": 28, "pb": 8,  "ps": 6,  "roe": 0.28, "de": 0.45},
    "Financials":      {"pe": 13, "pb": 1.3,"ps": 2,  "roe": 0.12, "de": 1.5},
    "Health Care":     {"pe": 22, "pb": 4,  "ps": 3,  "roe": 0.18, "de": 0.55},
    "Energy":          {"pe": 12, "pb": 1.5,"ps": 1,  "roe": 0.14, "de": 0.35},
    "Consumer Disc.":  {"pe": 25, "pb": 5,  "ps": 1.5,"roe": 0.22, "de": 0.80},
    "Consumer Staples":{"pe": 20, "pb": 5,  "ps": 1.8,"roe": 0.20, "de": 0.65},
    "Industrials":     {"pe": 20, "pb": 4,  "ps": 2,  "roe": 0.18, "de": 0.60},
    "Materials":       {"pe": 18, "pb": 3,  "ps": 1.5,"roe": 0.15, "de": 0.50},
    "Utilities":       {"pe": 18, "pb": 1.8,"ps": 2,  "roe": 0.10, "de": 1.0},
    "Real Estate":     {"pe": 35, "pb": 2,  "ps": 5,  "roe": 0.08, "de": 0.90},
    "Comm. Services":  {"pe": 22, "pb": 4,  "ps": 3,  "roe": 0.18, "de": 0.55},
    "default":         {"pe": 20, "pb": 3,  "ps": 2.5,"roe": 0.15, "de": 0.60},
}


def _safe(value, default=None):
    """Return value if numeric, else default."""
    if value is None:
        return default
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _score_component(value, benchmark, lower_is_better: bool = True,
                     max_ratio: float = 3.0) -> float:
    """
    Return a 0–10 component score.
    lower_is_better=True  → lower value than benchmark is positive (PE, PB…)
    lower_is_better=False → higher value is positive (ROE, growth…)
    """
    if value is None or benchmark is None or benchmark == 0:
        return 5.0  # neutral when data missing

    ratio = value / benchmark
    if lower_is_better:
        # 1.0 → 5 pts, 0.5 → 10 pts, 2.0 → 0 pts
        score = 10 - 10 * (ratio - 0.5) / (max_ratio - 0.5)
    else:
        # 1.0 → 5 pts, 2.0 → 10 pts, 0.0 → 0 pts
        score = 10 * ratio / (max_ratio - 0.5)

    return float(np.clip(score, 0, 10))


def calculate_fundamental_score(fundamentals: dict) -> dict:
    """
    Produce a 1–10 composite fundamental score.
    Returns {score, breakdown, recommendation}.
    """
    sector = fundamentals.get("sector", "default") or "default"
    bench  = SECTOR_BENCHMARKS.get(sector, SECTOR_BENCHMARKS["default"])

    pe      = _safe(fundamentals.get("trailingPE"))
    fpe     = _safe(fundamentals.get("forwardPE"))
    pb      = _safe(fundamentals.get("priceToBook"))
    ps      = _safe(fundamentals.get("priceToSalesTrailing12Months"))
    roe     = _safe(fundamentals.get("returnOnEquity"))
    de      = _safe(fundamentals.get("debtToEquity"))
    rev_g   = _safe(fundamentals.get("revenueGrowth"))
    earn_g  = _safe(fundamentals.get("earningsGrowth"))

    scores  = {}

    # PE ratio
    if pe and pe > 0:
        scores["P/E Ratio"] = _score_component(pe, bench["pe"], lower_is_better=True)

    # Forward PE
    if fpe and fpe > 0:
        scores["Forward P/E"] = _score_component(fpe, bench["pe"] * 0.9, lower_is_better=True)

    # Price-to-Book
    if pb and pb > 0:
        scores["P/B Ratio"] = _score_component(pb, bench["pb"], lower_is_better=True)

    # Price-to-Sales
    if ps and ps > 0:
        scores["P/S Ratio"] = _score_component(ps, bench["ps"], lower_is_better=True)

    # Return on Equity (higher is better)
    if roe is not None:
        scores["ROE"] = _score_component(roe, bench["roe"], lower_is_better=False, max_ratio=2.0)

    # Debt/Equity (lower is better)
    if de is not None and de >= 0:
        scores["Debt/Equity"] = _score_component(de, bench["de"], lower_is_better=True)

    # Revenue growth (higher is better)
    if rev_g is not None:
        scores["Revenue Growth"] = _score_component(
            rev_g + 1, 1.10, lower_is_better=False, max_ratio=1.5
        )

    # Earnings growth (higher is better)
    if earn_g is not None:
        scores["Earnings Growth"] = _score_component(
            earn_g + 1, 1.10, lower_is_better=False, max_ratio=1.5
        )

    if not scores:
        return {"score": 5, "breakdown": {}, "recommendation": "Insufficient Data"}

    composite = float(np.mean(list(scores.values())))
    composite = round(np.clip(composite, 1, 10), 1)

    if composite >= 7.5:
        rec = "Strong Buy"
    elif composite >= 6.0:
        rec = "Buy"
    elif composite >= 4.5:
        rec = "Hold"
    elif composite >= 3.0:
        rec = "Underperform"
    else:
        rec = "Sell"

    return {
        "score":          composite,
        "breakdown":      {k: round(v, 1) for k, v in scores.items()},
        "recommendation": rec,
        "sector":         sector,
        "benchmark":      bench,
    }


def fmt_large(val) -> str:
    """Format large numbers as $B or $M strings."""
    v = _safe(val)
    if v is None:
        return "N/A"
    if abs(v) >= 1e12:
        return f"${v/1e12:.2f}T"
    if abs(v) >= 1e9:
        return f"${v/1e9:.2f}B"
    if abs(v) >= 1e6:
        return f"${v/1e6:.2f}M"
    return f"${v:,.0f}"


def fmt_pct(val) -> str:
    v = _safe(val)
    return f"{v*100:.1f}%" if v is not None else "N/A"


def fmt_num(val, decimals: int = 2) -> str:
    v = _safe(val)
    return f"{v:.{decimals}f}x" if v is not None else "N/A"
