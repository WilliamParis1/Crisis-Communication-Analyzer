"""
Market impact analysis module.
Correlates crisis events with market data using lag-adjusted analysis.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from config import CORRELATION_LAG_HOURS, DATA_DIR
from models import CorrelationResult, CrisisEvent, MarketSnapshot


# ═══════════════════════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════════════════════

def load_market_data(path: Path | None = None) -> pd.DataFrame:
    """Load market snapshot data into a DataFrame."""
    path = path or DATA_DIR / "sample_market.json"
    with open(path) as f:
        records = json.load(f)

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    return df


def events_to_dataframe(events: list[CrisisEvent]) -> pd.DataFrame:
    """Convert analyzed events to a DataFrame for correlation."""
    rows = []
    for e in events:
        rows.append({
            "event_id": e.id,
            "timestamp": e.timestamp,
            "event_type": e.event_type.value,
            "source": e.source,
            "severity": e.severity.overall if e.severity else 0.0,
            "keyword_density": e.severity.keyword_density if e.severity else 0.0,
            "entity_gravity": e.severity.entity_gravity if e.severity else 0.0,
            "sentiment_polarity": e.severity.sentiment_polarity if e.severity else 0.0,
            "is_corporate": e.is_corporate_action,
            "is_escalation": e.is_escalation,
        })
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════
#  Correlation Engine
# ═══════════════════════════════════════════════════════════════════════

def find_nearest_market_point(
    event_time: datetime,
    market_df: pd.DataFrame,
    symbol: str,
    lag_hours: int = 0,
) -> pd.Series | None:
    """Find the closest market data point to an event, with optional lag."""
    target_time = event_time + timedelta(hours=lag_hours)
    sym_data = market_df[market_df["symbol"] == symbol].copy()
    if sym_data.empty:
        return None

    sym_data["time_diff"] = abs(sym_data["timestamp"] - target_time)
    nearest = sym_data.loc[sym_data["time_diff"].idxmin()]

    # Only match if within 2 hours of target
    if nearest["time_diff"] > timedelta(hours=2):
        return None
    return nearest


def compute_event_market_correlation(
    events: list[CrisisEvent],
    market_df: pd.DataFrame,
    symbol: str,
    lag_hours: int = 0,
) -> dict:
    """
    Compute correlation between event severity and price change
    for a given symbol at a given lag.
    """
    severities = []
    price_changes = []
    volume_changes = []

    for event in events:
        if event.severity is None:
            continue
        point = find_nearest_market_point(
            event.timestamp, market_df, symbol, lag_hours
        )
        if point is not None:
            severities.append(event.severity.overall)
            price_changes.append(point["change_pct"])
            if point.get("volume") is not None:
                volume_changes.append(point["volume"])

    if len(severities) < 3:
        return {"symbol": symbol, "lag_hours": lag_hours, "n": len(severities),
                "correlation": None, "insufficient_data": True}

    sev_arr = np.array(severities)
    price_arr = np.array(price_changes)

    # Pearson correlation
    if np.std(sev_arr) == 0 or np.std(price_arr) == 0:
        corr = 0.0
    else:
        corr = float(np.corrcoef(sev_arr, price_arr)[0, 1])

    return {
        "symbol": symbol,
        "lag_hours": lag_hours,
        "n": len(severities),
        "correlation": round(corr, 4),
        "mean_severity": round(float(np.mean(sev_arr)), 4),
        "mean_price_change": round(float(np.mean(price_arr)), 4),
        "max_drawdown": round(float(np.min(price_arr)), 4),
        "insufficient_data": False,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Full Correlation Sweep
# ═══════════════════════════════════════════════════════════════════════

def run_correlation_sweep(
    events: list[CrisisEvent],
    market_df: pd.DataFrame | None = None,
    symbols: list[str] | None = None,
    lag_hours: list[int] | None = None,
) -> pd.DataFrame:
    """
    Run correlation analysis across all symbol × lag combinations.
    Returns a DataFrame of results sorted by absolute correlation.
    """
    if market_df is None:
        market_df = load_market_data()
    if symbols is None:
        symbols = market_df["symbol"].unique().tolist()
    if lag_hours is None:
        lag_hours = CORRELATION_LAG_HOURS

    results = []
    for sym in symbols:
        for lag in lag_hours:
            result = compute_event_market_correlation(events, market_df, sym, lag)
            results.append(result)

    df = pd.DataFrame(results)
    # Sort by absolute correlation where data exists
    df["abs_corr"] = df["correlation"].abs()
    df = df.sort_values("abs_corr", ascending=False, na_position="last")
    df = df.drop(columns=["abs_corr"])
    return df.reset_index(drop=True)


# ═══════════════════════════════════════════════════════════════════════
#  Impact Summary
# ═══════════════════════════════════════════════════════════════════════

def generate_impact_summary(
    events: list[CrisisEvent],
    market_df: pd.DataFrame | None = None,
) -> dict:
    """
    Generate a high-level impact summary combining event and market data.
    """
    if market_df is None:
        market_df = load_market_data()

    # Event stats
    analyzed = [e for e in events if e.severity]
    severities = [e.severity.overall for e in analyzed]
    corporate_actions = [e for e in analyzed if e.is_corporate_action]
    escalations = [e for e in analyzed if e.is_escalation]

    # Market stats per symbol
    market_impact = {}
    for sym in market_df["symbol"].unique():
        sym_data = market_df[market_df["symbol"] == sym]
        market_impact[sym] = {
            "max_decline_pct": round(float(sym_data["change_pct"].min()), 2),
            "final_change_pct": round(float(sym_data["change_pct"].iloc[-1]), 2),
            "peak_volume": int(sym_data["volume"].max()) if sym_data["volume"].notna().any() else None,
        }

    # Timeline span
    timestamps = [e.timestamp for e in events]
    span_hours = (max(timestamps) - min(timestamps)).total_seconds() / 3600

    return {
        "total_events": len(events),
        "analyzed_events": len(analyzed),
        "corporate_actions": len(corporate_actions),
        "escalation_events": len(escalations),
        "mean_severity": round(float(np.mean(severities)), 4) if severities else 0,
        "max_severity": round(float(np.max(severities)), 4) if severities else 0,
        "crisis_span_hours": round(span_hours, 1),
        "market_impact": market_impact,
    }
