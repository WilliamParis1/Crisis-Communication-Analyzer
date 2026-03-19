"""
NLP analysis pipeline for crisis communications.
Performs sentiment analysis, entity extraction, and composite severity scoring.
"""

from __future__ import annotations

import re
from collections import Counter

from textblob import TextBlob

from config import (
    ENTITY_GRAVITY,
    SEVERITY_WEIGHTS,
    SOURCE_CREDIBILITY,
    THREAT_KEYWORDS,
    URGENCY_MARKERS,
)
from models import CrisisEvent, Entity, SentimentResult, SeverityScore


# ═══════════════════════════════════════════════════════════════════════
#  Sentiment Analysis
# ═══════════════════════════════════════════════════════════════════════

def analyze_sentiment(text: str) -> SentimentResult:
    """
    Compute sentiment polarity, subjectivity, and threat language ratio.
    Uses TextBlob for baseline sentiment + custom threat lexicon overlay.
    """
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity         # [-1, 1]
    subjectivity = blob.sentiment.subjectivity  # [0, 1]

    # Count threat keywords in text
    text_lower = text.lower()
    all_threat_words = []
    for tier_words in THREAT_KEYWORDS.values():
        all_threat_words.extend(tier_words)

    word_count = max(len(text_lower.split()), 1)
    threat_hits = sum(1 for kw in all_threat_words if kw in text_lower)
    threat_ratio = min(threat_hits / word_count * 10, 1.0)  # scaled

    return SentimentResult(
        polarity=polarity,
        subjectivity=subjectivity,
        threat_language_ratio=threat_ratio,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Entity Extraction
# ═══════════════════════════════════════════════════════════════════════

def extract_entities(text: str) -> list[Entity]:
    """
    Extract known entities from text using the configured gravity dictionaries.
    Uses case-insensitive matching against known entity catalogs.
    """
    text_lower = text.lower()
    entities: list[Entity] = []
    seen: set[str] = set()

    for entity_type, entity_map in ENTITY_GRAVITY.items():
        # Normalize entity_type: "countries" → "country", etc.
        singular = entity_type.rstrip("s") if entity_type.endswith("s") else entity_type

        for name, gravity in entity_map.items():
            if name in text_lower and name not in seen:
                # Count occurrences
                count = len(re.findall(re.escape(name), text_lower))
                entities.append(Entity(
                    name=name.title(),
                    entity_type=singular,
                    gravity=gravity,
                    mention_count=count,
                ))
                seen.add(name)

    return entities


# ═══════════════════════════════════════════════════════════════════════
#  Severity Scoring
# ═══════════════════════════════════════════════════════════════════════

def _score_keyword_density(text: str) -> float:
    """Score based on presence and tier of threat keywords."""
    text_lower = text.lower()
    score = 0.0
    tier_weights = {"tier_3_critical": 1.0, "tier_2_elevated": 0.6, "tier_1_watch": 0.3}

    for tier, words in THREAT_KEYWORDS.items():
        hits = sum(1 for w in words if w in text_lower)
        score += hits * tier_weights[tier]

    return min(score / 5.0, 1.0)  # normalize


def _score_entity_gravity(entities: list[Entity]) -> float:
    """Score based on the gravity of entities mentioned."""
    if not entities:
        return 0.0
    # Weighted average by mention count
    total_weight = sum(e.gravity * e.mention_count for e in entities)
    total_mentions = sum(e.mention_count for e in entities)
    return min(total_weight / max(total_mentions, 1), 1.0)


def _score_sentiment(sentiment: SentimentResult) -> float:
    """
    Convert sentiment to a severity signal.
    More negative + more threat language = higher severity.
    """
    # Invert polarity: -1 (very negative) → 1.0, +1 (very positive) → 0.0
    negativity = (1 - sentiment.polarity) / 2
    # Blend with threat language ratio
    return 0.6 * negativity + 0.4 * sentiment.threat_language_ratio


def _score_temporal_urgency(text: str) -> float:
    """Score based on urgency markers in the text."""
    text_lower = text.lower()
    hits = sum(1 for marker in URGENCY_MARKERS if marker in text_lower)
    return min(hits / 3.0, 1.0)


def _score_source_credibility(source: str) -> float:
    """Return credibility score for the source."""
    source_lower = source.lower().replace("_", " ")
    for name, score in SOURCE_CREDIBILITY.items():
        if name in source_lower:
            return score
    return SOURCE_CREDIBILITY["unknown"]


def compute_severity(event: CrisisEvent) -> SeverityScore:
    """
    Compute the composite severity score for an event.
    Combines all sub-scores using configured weights.
    """
    full_text = f"{event.headline} {event.body}"

    # Run sub-analyses if not already done
    if not event.entities:
        event.entities = extract_entities(full_text)
    if event.sentiment is None:
        event.sentiment = analyze_sentiment(full_text)

    # Component scores
    kw = _score_keyword_density(full_text)
    eg = _score_entity_gravity(event.entities)
    sp = _score_sentiment(event.sentiment)
    tu = _score_temporal_urgency(full_text)
    sc = _score_source_credibility(event.source)

    # Weighted composite
    overall = (
        SEVERITY_WEIGHTS["keyword_density"] * kw
        + SEVERITY_WEIGHTS["entity_gravity"] * eg
        + SEVERITY_WEIGHTS["sentiment_polarity"] * sp
        + SEVERITY_WEIGHTS["temporal_urgency"] * tu
        + SEVERITY_WEIGHTS["source_credibility"] * sc
    )

    return SeverityScore(
        overall=round(min(overall, 1.0), 4),
        keyword_density=round(kw, 4),
        entity_gravity=round(eg, 4),
        sentiment_polarity=round(sp, 4),
        temporal_urgency=round(tu, 4),
        source_credibility=round(sc, 4),
    )


# ═══════════════════════════════════════════════════════════════════════
#  Batch Processing
# ═══════════════════════════════════════════════════════════════════════

def analyze_event(event: CrisisEvent) -> CrisisEvent:
    """Run the full analysis pipeline on a single event (mutates in place)."""
    full_text = f"{event.headline} {event.body}"
    event.entities = extract_entities(full_text)
    event.sentiment = analyze_sentiment(full_text)
    event.severity = compute_severity(event)
    return event


def analyze_all(events: list[CrisisEvent]) -> list[CrisisEvent]:
    """Run analysis on all events. Returns the same list, mutated."""
    for event in events:
        analyze_event(event)
    return events


def get_propagation_summary(events: list[CrisisEvent]) -> dict:
    """
    Build a summary of how events propagated from root causes.
    Returns a dict mapping root event IDs to chains of triggered events.
    """
    children: dict[str, list[str]] = {}
    for evt in events:
        if evt.parent_event_id:
            children.setdefault(evt.parent_event_id, []).append(evt.id)

    roots = [e for e in events if e.parent_event_id is None]
    chains: dict[str, list[dict]] = {}

    for root in roots:
        chain = []
        queue = [root.id]
        while queue:
            current_id = queue.pop(0)
            current_evt = next((e for e in events if e.id == current_id), None)
            if current_evt:
                chain.append({
                    "id": current_evt.id,
                    "type": current_evt.event_type.value,
                    "headline": current_evt.headline,
                    "severity": current_evt.severity.overall if current_evt.severity else None,
                    "level": current_evt.severity.level.value if current_evt.severity else None,
                })
                queue.extend(children.get(current_id, []))
        chains[root.id] = chain

    return chains
