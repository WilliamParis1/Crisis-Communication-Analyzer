"""
Async ingestion pipeline for crisis communications.
Supports RSS feeds, local JSON files, and extensible API sources.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator

import aiofiles

from models import CrisisEvent, EventType


# ── Local File Loader ──────────────────────────────────────────────────

async def load_events_from_json(path: Path) -> list[CrisisEvent]:
    """Load pre-collected events from a JSON file."""
    async with aiofiles.open(path, "r") as f:
        raw = await f.read()
    records = json.loads(raw)
    return [
        CrisisEvent(
            id=r["id"],
            timestamp=datetime.fromisoformat(r["timestamp"]),
            event_type=EventType(r["event_type"]),
            source=r["source"],
            headline=r["headline"],
            body=r["body"],
            parent_event_id=r.get("parent_event_id"),
        )
        for r in records
    ]


# ── RSS Feed Scraper ──────────────────────────────────────────────────

async def fetch_rss_feed(url: str, session=None) -> list[dict]:
    """
    Fetch and parse an RSS feed. Returns raw entries.
    Requires aiohttp session for async HTTP.
    """
    import feedparser

    if session is None:
        # Fallback to sync for simplicity
        feed = feedparser.parse(url)
    else:
        try:
            async with session.get(url, timeout=10) as resp:
                text = await resp.text()
                feed = feedparser.parse(text)
        except Exception as e:
            print(f"  [WARN] Failed to fetch {url}: {e}")
            return []

    entries = []
    for entry in feed.entries[:20]:  # cap per feed
        entries.append({
            "title": entry.get("title", ""),
            "summary": entry.get("summary", ""),
            "link": entry.get("link", ""),
            "published": entry.get("published", ""),
            "source": url,
        })
    return entries


async def ingest_rss_feeds(
    urls: list[str],
    keywords: list[str] | None = None,
) -> list[dict]:
    """
    Fetch multiple RSS feeds concurrently and optionally filter by keywords.
    """
    import aiohttp

    keywords = keywords or []
    keyword_set = {k.lower() for k in keywords}

    async with aiohttp.ClientSession() as session:
        tasks = [fetch_rss_feed(url, session) for url in urls]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    all_entries = []
    for result in results:
        if isinstance(result, Exception):
            continue
        for entry in result:
            text = f"{entry['title']} {entry['summary']}".lower()
            if not keyword_set or any(kw in text for kw in keyword_set):
                all_entries.append(entry)

    return all_entries


# ── Streaming Loader ──────────────────────────────────────────────────

async def stream_events(path: Path) -> AsyncIterator[CrisisEvent]:
    """
    Yield events one at a time for memory-efficient processing.
    Useful for large datasets or real-time simulation.
    """
    async with aiofiles.open(path, "r") as f:
        raw = await f.read()
    records = json.loads(raw)
    for r in records:
        yield CrisisEvent(
            id=r["id"],
            timestamp=datetime.fromisoformat(r["timestamp"]),
            event_type=EventType(r["event_type"]),
            source=r["source"],
            headline=r["headline"],
            body=r["body"],
            parent_event_id=r.get("parent_event_id"),
        )
        await asyncio.sleep(0)  # yield control


# ── Convenience ───────────────────────────────────────────────────────

async def load_sample_data() -> list[CrisisEvent]:
    """Load the bundled Iran-Dubai sample dataset."""
    from config import DATA_DIR
    return await load_events_from_json(DATA_DIR / "sample_events.json")
