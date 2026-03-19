"""
Async ingestion pipeline for crisis communications.
Supports RSS feeds, local JSON files, and extensible API sources.

Improvements over v1:
- JSON records validated individually; malformed records are logged and skipped
- Logging throughout for observability
- Graceful handling of missing optional fields
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator

import aiofiles

from models import CrisisEvent, EventType

logger = logging.getLogger(__name__)


# ── Local File Loader ──────────────────────────────────────────────────

def _parse_event_record(r: dict, source_path: str = "") -> CrisisEvent | None:
    """
    Attempt to build a CrisisEvent from a raw dict.
    Returns None and logs a warning if the record is malformed.
    """
    required = ("id", "timestamp", "event_type", "source", "headline", "body")
    missing = [f for f in required if f not in r]
    if missing:
        logger.warning(
            "Skipping record (missing fields %s) in %s: %s",
            missing, source_path, str(r)[:120],
        )
        return None

    try:
        ts = datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00"))
    except (ValueError, AttributeError) as e:
        logger.warning(
            "Skipping record %r — invalid timestamp %r: %s",
            r.get("id"), r.get("timestamp"), e,
        )
        return None

    try:
        event_type = EventType(r["event_type"])
    except ValueError:
        logger.warning(
            "Skipping record %r — unknown event_type %r",
            r.get("id"), r.get("event_type"),
        )
        return None

    try:
        return CrisisEvent(
            id=r["id"],
            timestamp=ts,
            event_type=event_type,
            source=r["source"],
            headline=r["headline"],
            body=r["body"],
            parent_event_id=r.get("parent_event_id"),
        )
    except Exception as e:
        logger.warning("Skipping record %r — validation error: %s", r.get("id"), e)
        return None


async def load_events_from_json(path: Path) -> list[CrisisEvent]:
    """Load pre-collected events from a JSON file, skipping malformed records."""
    logger.info("Loading events from %s", path)
    try:
        async with aiofiles.open(path, "r") as f:
            raw = await f.read()
    except FileNotFoundError:
        logger.error("Events file not found: %s", path)
        raise

    try:
        records = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.error("Invalid JSON in %s: %s", path, e)
        raise

    events: list[CrisisEvent] = []
    for r in records:
        evt = _parse_event_record(r, source_path=str(path))
        if evt is not None:
            events.append(evt)

    logger.info("Loaded %d/%d valid events from %s", len(events), len(records), path)
    return events


# ── RSS Feed Scraper ──────────────────────────────────────────────────

async def fetch_rss_feed(url: str, session=None) -> list[dict]:
    """
    Fetch and parse an RSS feed. Returns raw entries.
    Requires aiohttp session for async HTTP.
    """
    import feedparser

    if session is None:
        feed = feedparser.parse(url)
    else:
        try:
            async with session.get(url, timeout=10) as resp:
                text = await resp.text()
                feed = feedparser.parse(text)
        except Exception as e:
            logger.warning("Failed to fetch RSS feed %s: %s", url, e)
            return []

    entries = []
    for entry in feed.entries[:20]:
        entries.append({
            "title": entry.get("title", ""),
            "summary": entry.get("summary", ""),
            "link": entry.get("link", ""),
            "published": entry.get("published", ""),
            "source": url,
        })
    logger.debug("Fetched %d entries from %s", len(entries), url)
    return entries


async def ingest_rss_feeds(
    urls: list[str],
    keywords: list[str] | None = None,
) -> list[dict]:
    """Fetch multiple RSS feeds concurrently and optionally filter by keywords."""
    import aiohttp

    keywords = keywords or []
    keyword_set = {k.lower() for k in keywords}

    async with aiohttp.ClientSession() as session:
        tasks = [fetch_rss_feed(url, session) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    all_entries = []
    for result in results:
        if isinstance(result, Exception):
            logger.warning("RSS gather exception: %s", result)
            continue
        for entry in result:
            text = f"{entry['title']} {entry['summary']}".lower()
            if not keyword_set or any(kw in text for kw in keyword_set):
                all_entries.append(entry)

    logger.info("Ingested %d RSS entries (keyword filter: %s)", len(all_entries), keyword_set or "none")
    return all_entries


# ── Streaming Loader ──────────────────────────────────────────────────

async def stream_events(path: Path) -> AsyncIterator[CrisisEvent]:
    """Yield events one at a time for memory-efficient processing."""
    async with aiofiles.open(path, "r") as f:
        raw = await f.read()
    records = json.loads(raw)
    for r in records:
        evt = _parse_event_record(r, source_path=str(path))
        if evt is not None:
            yield evt
        await asyncio.sleep(0)


# ── Convenience ───────────────────────────────────────────────────────

async def load_sample_data() -> list[CrisisEvent]:
    """Load the bundled Iran-Dubai sample dataset."""
    from config import DATA_DIR
    return await load_events_from_json(DATA_DIR / "sample_events.json")
