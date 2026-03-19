"""
Market impact analysis module.
Correlates crisis events with market data using lag-adjusted analysis.

Improvements over v1:
- scipy.stats.pearsonr used to compute both r and p-value
- CorrelationResult.is_significant set correctly (p < 0.05)
- Insufficient-data cases logged as warnings, not silently dropped
- Minimum data point guard configurable via CORRELATION_MIN_POINTS
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from config import CORRELATION_LAG_HOURS, CORRELATION_MIN_POINTS, DATA_DIR
from models import CorrelationResult, CrisisEvent, MarketSnapshot

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════════════════════

def load_market_data(path: Path | None = None) -> pd.DataFrame:
    """Load market snapshot data into a DataFrame."""
    path = path or DATA_DIR / "sample_market.json"
    try:
        with open(path) as f:
            records = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        logger.error("Failed to load market data from %s: %s", path, e)
        raise

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    logger.info("Loaded %d market records for %d symbol(s)", len(df), df["symbol"].nunique())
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

    sym_data["time_diff"] = (sym_data["timestamp"] - target_time).abs()
    nearest = sym_data.loc[sym_data["time_diff"].idxmin()]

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
    Compute Pearson correlation (+ p-value) between event severity and price
    change for a given symbol at a given lag. Returns a result dict with
    is_significant=True when p < 0.05.
    """
    severities: list[float] = []
    price_changes: list[float] = []

    for event in events:
        if event.severity is None:
            continue
        point = find_nearest_market_point(event.timestamp, market_df, symbol, lag_hours)
        if point is not None:
            severities.append(event.severity.overall)
            price_changes.append(point["change_pct"])

    n = len(severities)
    if n < CORRELATION_MIN_POINTS:
        logger.warning(
            "Insufficient data for %s at lag %dh (n=%d, need ≥%d) — skipping",
            symbol, lag_hours, n, CORRELATION_MIN_POINTS,
        )
        return {
            "symbol": symbol,
            "lag_hours": lag_hours,
            "n": n,
            "correlation": None,
            "p_value": None,
            "is_significant": False,
            "insufficient_data": True,
        }

    sev_arr = np.array(severities)
    price_arr = np.array(price_changes)

    if np.std(sev_arr) == 0 or np.std(price_arr) == 0:
        corr, p_value = 0.0, 1.0
        logger.debug("Zero variance for %s at lag %dh; correlation forced to 0", symbol, lag_hours)
    else:
        corr, p_value = stats.pearsonr(sev_arr, price_arr)
        corr = float(corr)
        p_value = float(p_value)

    is_significant = p_value < 0.05

    logger.debug(
        "%s lag=%dh n=%d r=%.4f p=%.4f significant=%s",
        symbol, lag_hours, n, corr, p_value, is_significant,
    )

    return {
        "symbol": symbol,
        "lag_hours": lag_hours,
        "n": n,
        "correlation": round(corr, 4),
        "p_value": round(p_value, 4),
        "is_significant": is_significant,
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
    Returns a DataFrame sorted by absolute correlation (descending).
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
    """Generate a high-level impact summary combining event and market data."""
    if market_df is None:
        market_df = load_market_data()

    analyzed = [e for e in events if e.severity]
    severities = [e.severity.overall for e in analyzed]
    corporate_actions = [e for e in analyzed if e.is_corporate_action]
    escalations = [e for e in analyzed if e.is_escalation]

    market_impact = {}
    for sym in market_df["symbol"].unique():
        sym_data = market_df[market_df["symbol"] == sym]
        market_impact[sym] = {
            "max_decline_pct": round(float(sym_data["change_pct"].min()), 2),
            "final_change_pct": round(float(sym_data["change_pct"].iloc[-1]), 2),
            "peak_volume": int(sym_data["volume"].max()) if sym_data["volume"].notna().any() else None,
        }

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
