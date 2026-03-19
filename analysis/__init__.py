"""
NLP analysis pipeline for crisis communications.
Performs sentiment analysis, entity extraction, and composite severity scoring.

Improvements over v1:
- NLTK PorterStemmer applied to keyword matching (handles "attacking" → "attack")
- spaCy NER used for entity extraction when available, with catalog fallback
- Sentiment scoring accounts for neutral-polarity but high-threat-language text
- Entity gravity is dynamically modulated by source credibility
- PropagationEdge objects are computed alongside propagation chains
"""

from __future__ import annotations

import logging
import re
from collections import Counter

import nltk
from nltk.stem import PorterStemmer
from textblob import TextBlob

from config import (
    ENTITY_GRAVITY,
    SEVERITY_WEIGHTS,
    SOURCE_CREDIBILITY,
    THREAT_KEYWORDS,
    URGENCY_MARKERS,
)
from models import CrisisEvent, Entity, PropagationEdge, SentimentResult, SeverityScore

logger = logging.getLogger(__name__)

# ── NLTK bootstrap ────────────────────────────────────────────────────
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

_stemmer = PorterStemmer()


def _stem_phrase(phrase: str) -> str:
    """Stem a single-word phrase; return multi-word phrases unchanged."""
    parts = phrase.split()
    if len(parts) == 1:
        return _stemmer.stem(phrase)
    return phrase  # multi-word keywords matched verbatim in original text


# Pre-stem all single-word keywords at module load time for speed
_STEMMED_KEYWORDS: dict[str, list[str]] = {
    tier: [_stem_phrase(w) for w in words]
    for tier, words in THREAT_KEYWORDS.items()
}

# ── spaCy NER (optional) ──────────────────────────────────────────────
try:
    import spacy
    _nlp = spacy.load("en_core_web_sm")
    _SPACY_AVAILABLE = True
    logger.info("spaCy NER loaded (en_core_web_sm)")
except (ImportError, OSError):
    _nlp = None
    _SPACY_AVAILABLE = False
    logger.info("spaCy not available; using catalog-based entity extraction")

# Map spaCy label → our entity_type string
_SPACY_TYPE_MAP = {
    "GPE": "country",   # Geo-political entity (countries, cities, states)
    "LOC": "city",
    "ORG": "organization",
    "PERSON": "person",
    "NORP": "country",  # Nationalities or religious/political groups
}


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

    # Count threat keywords in text (using stemmed matching)
    text_lower = text.lower()
    stemmed_words = [_stemmer.stem(w) for w in text_lower.split()]

    threat_hits = 0
    for tier_stems in _STEMMED_KEYWORDS.values():
        for kw in tier_stems:
            if " " in kw:
                threat_hits += text_lower.count(kw)
            elif kw in stemmed_words:
                threat_hits += 1

    word_count = max(len(text_lower.split()), 1)
    threat_ratio = min(threat_hits / word_count * 10, 1.0)

    return SentimentResult(
        polarity=polarity,
        subjectivity=subjectivity,
        threat_language_ratio=threat_ratio,
    )


# ═══════════════════════════════════════════════════════════════════════
#  Entity Extraction
# ═══════════════════════════════════════════════════════════════════════

def _gravity_for_entity(name: str, entity_type: str) -> float:
    """Look up gravity for a named entity from the catalog; default 0.5."""
    name_lower = name.lower()
    # Check all catalog categories
    for cat_type, cat_map in ENTITY_GRAVITY.items():
        # Match entity_type loosely (country/countries, city/cities, etc.)
        cat_singular = cat_type.rstrip("s") if cat_type.endswith("s") else cat_type
        if cat_singular in entity_type or entity_type in cat_singular:
            for catalog_name, gravity in cat_map.items():
                if catalog_name in name_lower or name_lower in catalog_name:
                    return gravity
    # Unknown entity: assign moderate gravity
    return 0.5


def _extract_entities_spacy(text: str) -> list[Entity]:
    """Extract entities using spaCy NER with catalog gravity lookup."""
    doc = _nlp(text)
    seen: dict[str, Entity] = {}
    for ent in doc.ents:
        label = ent.label_
        if label not in _SPACY_TYPE_MAP:
            continue
        entity_type = _SPACY_TYPE_MAP[label]
        name_key = ent.text.strip().lower()
        if name_key in seen:
            seen[name_key].mention_count += 1
        else:
            gravity = _gravity_for_entity(ent.text, entity_type)
            seen[name_key] = Entity(
                name=ent.text.strip().title(),
                entity_type=entity_type,
                gravity=gravity,
                mention_count=1,
            )
    return list(seen.values())


def _extract_entities_catalog(text: str) -> list[Entity]:
    """Fallback: extract entities by substring-matching the configured catalog."""
    text_lower = text.lower()
    entities: list[Entity] = []
    seen: set[str] = set()

    for entity_type, entity_map in ENTITY_GRAVITY.items():
        singular = entity_type.rstrip("s") if entity_type.endswith("s") else entity_type
        for name, gravity in entity_map.items():
            if name in text_lower and name not in seen:
                count = len(re.findall(re.escape(name), text_lower))
                entities.append(Entity(
                    name=name.title(),
                    entity_type=singular,
                    gravity=gravity,
                    mention_count=count,
                ))
                seen.add(name)

    return entities


def extract_entities(text: str) -> list[Entity]:
    """
    Extract named entities from text.
    Uses spaCy NER when available; falls back to catalog matching.
    """
    if _SPACY_AVAILABLE:
        entities = _extract_entities_spacy(text)
        logger.debug("spaCy extracted %d entities", len(entities))
    else:
        entities = _extract_entities_catalog(text)
        logger.debug("Catalog extracted %d entities", len(entities))
    return entities


# ═══════════════════════════════════════════════════════════════════════
#  Severity Scoring
# ═══════════════════════════════════════════════════════════════════════

def _score_keyword_density(text: str) -> float:
    """
    Score based on presence and tier of threat keywords.
    Uses NLTK stemming so 'attacking' matches 'attack', etc.
    """
    text_lower = text.lower()
    stemmed_words = [_stemmer.stem(w) for w in text_lower.split()]
    tier_weights = {"tier_3_critical": 1.0, "tier_2_elevated": 0.6, "tier_1_watch": 0.3}

    score = 0.0
    for tier, stemmed_kws in _STEMMED_KEYWORDS.items():
        for kw in stemmed_kws:
            if " " in kw:
                # Multi-word: match in original (not stemmed) lowercased text
                if kw in text_lower:
                    score += tier_weights[tier]
            else:
                if kw in stemmed_words:
                    score += tier_weights[tier]

    return min(score / 5.0, 1.0)


def _score_entity_gravity(entities: list[Entity], source_credibility: float = 0.5) -> float:
    """
    Score based on the gravity of entities mentioned, modulated by source credibility.
    High-credibility sources amplify entity gravity; low-credibility sources dampen it.
    Credibility multiplier: [0.5, 1.5] centered at credibility=0.5 → multiplier=1.0.
    """
    if not entities:
        return 0.0
    total_weight = sum(e.gravity * e.mention_count for e in entities)
    total_mentions = sum(e.mention_count for e in entities)
    base_score = min(total_weight / max(total_mentions, 1), 1.0)
    credibility_multiplier = 0.5 + source_credibility
    return min(base_score * credibility_multiplier, 1.0)


def _score_sentiment(sentiment: SentimentResult) -> float:
    """
    Convert sentiment to a severity signal.

    Handles the 'neutral-but-urgent' case: military/security statements often
    use objective, neutral language ("the commander stated that...") while still
    describing serious threats. In that case, the threat_language_ratio should
    dominate over the polarity inversion.
    """
    negativity = (1 - sentiment.polarity) / 2  # -1→1.0, 0→0.5, +1→0.0

    near_neutral = abs(sentiment.polarity) < 0.2
    high_threat = sentiment.threat_language_ratio > 0.3

    if near_neutral and high_threat:
        # Objective reporting of threats: let threat language dominate
        return 0.2 * negativity + 0.8 * sentiment.threat_language_ratio

    # Normal case: blend negativity and threat language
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
    Entity gravity is modulated by source credibility.
    """
    full_text = f"{event.headline} {event.body}"

    if not event.entities:
        event.entities = extract_entities(full_text)
    if event.sentiment is None:
        event.sentiment = analyze_sentiment(full_text)

    sc = _score_source_credibility(event.source)
    kw = _score_keyword_density(full_text)
    eg = _score_entity_gravity(event.entities, source_credibility=sc)
    sp = _score_sentiment(event.sentiment)
    tu = _score_temporal_urgency(full_text)

    overall = (
        SEVERITY_WEIGHTS["keyword_density"] * kw
        + SEVERITY_WEIGHTS["entity_gravity"] * eg
        + SEVERITY_WEIGHTS["sentiment_polarity"] * sp
        + SEVERITY_WEIGHTS["temporal_urgency"] * tu
        + SEVERITY_WEIGHTS["source_credibility"] * sc
    )

    logger.debug(
        "Event %s severity: overall=%.3f kw=%.3f eg=%.3f sp=%.3f tu=%.3f sc=%.3f",
        event.id, overall, kw, eg, sp, tu, sc,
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
    logger.info("Analyzing %d events", len(events))
    for event in events:
        analyze_event(event)
    return events


# ═══════════════════════════════════════════════════════════════════════
#  Propagation Analysis
# ═══════════════════════════════════════════════════════════════════════

def get_propagation_summary(
    events: list[CrisisEvent],
) -> tuple[dict, list[PropagationEdge]]:
    """
    Build a summary of how events propagated from root causes.

    Returns:
        chains: dict mapping root event IDs to ordered lists of event dicts
        edges: list of PropagationEdge objects with lag_minutes and confidence
    """
    event_map = {e.id: e for e in events}
    children: dict[str, list[str]] = {}
    edges: list[PropagationEdge] = []

    for evt in events:
        if evt.parent_event_id:
            children.setdefault(evt.parent_event_id, []).append(evt.id)

            parent = event_map.get(evt.parent_event_id)
            if parent:
                lag_minutes = int(
                    (evt.timestamp - parent.timestamp).total_seconds() / 60
                )
                # Confidence: events with similar severity scores are more
                # likely to be causally linked than those with divergent scores
                parent_sev = parent.severity.overall if parent.severity else 0.5
                child_sev = evt.severity.overall if evt.severity else 0.5
                confidence = round(1.0 - abs(parent_sev - child_sev), 4)

                edges.append(PropagationEdge(
                    source_event_id=evt.parent_event_id,
                    target_event_id=evt.id,
                    lag_minutes=lag_minutes,
                    propagation_type="caused",
                    confidence=confidence,
                ))

    roots = [e for e in events if e.parent_event_id is None]
    chains: dict[str, list[dict]] = {}

    for root in roots:
        chain = []
        queue = [root.id]
        while queue:
            current_id = queue.pop(0)
            current_evt = event_map.get(current_id)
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

    logger.info(
        "Propagation: %d root(s), %d edge(s) computed", len(roots), len(edges)
    )
    return chains, edges
