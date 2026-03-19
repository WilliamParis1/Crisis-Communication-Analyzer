"""
Crisis Communication Analyzer — FastAPI Web Dashboard

Exposes the analysis pipeline as a REST API so results can be consumed
by browser-based dashboards or downstream services.

Usage:
    uvicorn api:app --reload --port 8000

Endpoints:
    GET /               Health check and system info
    GET /events         All events with full NLP analysis
    GET /events/{id}    Single event detail
    GET /correlations   Market correlation sweep results
    GET /summary        High-level impact summary
    GET /propagation    Propagation chains and edges
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import config  # noqa: F401 — side-effect: sets up logging

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Crisis Communication Analyzer",
    description="NLP-powered crisis event analysis and market correlation API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)

# ── Cached pipeline state ─────────────────────────────────────────────
# Populated on first request or via /refresh
_state: dict[str, Any] = {
    "events": None,
    "corr_df": None,
    "summary": None,
    "market_df": None,
    "chains": None,
    "edges": None,
}


async def _ensure_pipeline_run() -> None:
    """Run the full analysis pipeline if it hasn't been run yet."""
    if _state["events"] is not None:
        return

    logger.info("Running analysis pipeline for API...")
    from ingestion import load_sample_data
    from analysis import analyze_all, get_propagation_summary
    from market import generate_impact_summary, load_market_data, run_correlation_sweep

    events = await load_sample_data()
    events = analyze_all(events)
    market_df = load_market_data()
    corr_df = run_correlation_sweep(events, market_df)
    summary = generate_impact_summary(events, market_df)
    chains, edges = get_propagation_summary(events)

    _state["events"] = events
    _state["corr_df"] = corr_df
    _state["summary"] = summary
    _state["market_df"] = market_df
    _state["chains"] = chains
    _state["edges"] = edges
    logger.info("Pipeline complete: %d events cached", len(events))


def _serialize_event(e) -> dict:
    s = e.severity
    return {
        "id": e.id,
        "timestamp": e.timestamp.isoformat(),
        "event_type": e.event_type.value,
        "source": e.source,
        "headline": e.headline,
        "body": e.body,
        "parent_event_id": e.parent_event_id,
        "severity": {
            "overall": s.overall,
            "level": s.level.value,
            "keyword_density": s.keyword_density,
            "entity_gravity": s.entity_gravity,
            "sentiment_polarity": s.sentiment_polarity,
            "temporal_urgency": s.temporal_urgency,
            "source_credibility": s.source_credibility,
        } if s else None,
        "sentiment": {
            "polarity": e.sentiment.polarity,
            "subjectivity": e.sentiment.subjectivity,
            "threat_language_ratio": e.sentiment.threat_language_ratio,
        } if e.sentiment else None,
        "entities": [
            {"name": ent.name, "type": ent.entity_type, "gravity": ent.gravity, "mentions": ent.mention_count}
            for ent in e.entities
        ],
    }


# ── Routes ────────────────────────────────────────────────────────────

@app.get("/", summary="Health check and system info")
async def root():
    return {
        "status": "ok",
        "service": "Crisis Communication Analyzer",
        "version": "2.0.0",
        "pipeline_loaded": _state["events"] is not None,
        "endpoints": ["/events", "/events/{id}", "/correlations", "/summary", "/propagation", "/refresh"],
    }


@app.get("/events", summary="All analyzed crisis events")
async def get_events(
    min_severity: float = Query(0.0, ge=0.0, le=1.0, description="Minimum severity score filter"),
    event_type: str | None = Query(None, description="Filter by event_type value"),
    limit: int = Query(100, ge=1, le=500, description="Max events to return"),
):
    await _ensure_pipeline_run()
    events = _state["events"]

    filtered = [
        e for e in events
        if (e.severity and e.severity.overall >= min_severity)
        and (event_type is None or e.event_type.value == event_type)
    ]
    filtered = sorted(filtered, key=lambda e: e.timestamp)[:limit]

    return {
        "total": len(filtered),
        "events": [_serialize_event(e) for e in filtered],
    }


@app.get("/events/{event_id}", summary="Single event detail")
async def get_event(event_id: str):
    await _ensure_pipeline_run()
    event_map = {e.id: e for e in _state["events"]}
    evt = event_map.get(event_id)
    if evt is None:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")
    return _serialize_event(evt)


@app.get("/correlations", summary="Market correlation sweep results")
async def get_correlations(
    min_abs_corr: float = Query(0.0, ge=0.0, le=1.0, description="Minimum |r| filter"),
    significant_only: bool = Query(False, description="Return only statistically significant results (p<0.05)"),
    symbol: str | None = Query(None, description="Filter by market symbol"),
):
    await _ensure_pipeline_run()
    df = _state["corr_df"]

    records = df[~df["insufficient_data"].fillna(False)].to_dict(orient="records")

    if symbol:
        records = [r for r in records if r["symbol"] == symbol]
    if significant_only:
        records = [r for r in records if r.get("is_significant")]
    if min_abs_corr > 0:
        records = [r for r in records if r.get("correlation") is not None and abs(r["correlation"]) >= min_abs_corr]

    return {
        "total": len(records),
        "correlations": records,
    }


@app.get("/summary", summary="High-level crisis impact summary")
async def get_summary():
    await _ensure_pipeline_run()
    return _state["summary"]


@app.get("/propagation", summary="Event propagation chains and edges")
async def get_propagation():
    await _ensure_pipeline_run()
    chains = _state["chains"]
    edges = _state["edges"]

    return {
        "chains": {
            root_id: {
                "event_count": len(chain),
                "events": chain,
            }
            for root_id, chain in chains.items()
        },
        "edges": [
            {
                "source": e.source_event_id,
                "target": e.target_event_id,
                "lag_minutes": e.lag_minutes,
                "propagation_type": e.propagation_type,
                "confidence": e.confidence,
            }
            for e in edges
        ],
        "total_edges": len(edges),
    }


@app.post("/refresh", summary="Re-run the analysis pipeline and refresh cached data")
async def refresh():
    """Clear cached state and re-run the full pipeline."""
    for key in _state:
        _state[key] = None
    await _ensure_pipeline_run()
    return {
        "status": "refreshed",
        "events_loaded": len(_state["events"]) if _state["events"] else 0,
    }
