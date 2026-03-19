"""
Domain models for the Crisis Communication Analyzer.
All data flows through these typed models for validation and serialization.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, computed_field


class SeverityLevel(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    ELEVATED = "elevated"
    GUARDED = "guarded"
    LOW = "low"


class EventType(str, Enum):
    GOVERNMENT_ADVISORY = "government_advisory"
    CORPORATE_DIRECTIVE = "corporate_directive"
    MILITARY_ACTION = "military_action"
    NEWS_REPORT = "news_report"
    SOCIAL_MEDIA = "social_media"
    MARKET_SIGNAL = "market_signal"


class Entity(BaseModel):
    """A named entity extracted from crisis text."""
    name: str
    entity_type: str  # country, city, organization, person
    gravity: float = Field(ge=0.0, le=1.0, default=0.5)
    mention_count: int = 1


class SentimentResult(BaseModel):
    """NLP sentiment analysis output."""
    polarity: float = Field(ge=-1.0, le=1.0)   # -1 = very negative, +1 = very positive
    subjectivity: float = Field(ge=0.0, le=1.0)  # 0 = objective, 1 = subjective
    threat_language_ratio: float = Field(ge=0.0, le=1.0)


class SeverityScore(BaseModel):
    """Composite severity score with component breakdown."""
    overall: float = Field(ge=0.0, le=1.0)
    keyword_density: float = Field(ge=0.0, le=1.0, default=0.0)
    entity_gravity: float = Field(ge=0.0, le=1.0, default=0.0)
    sentiment_polarity: float = Field(ge=0.0, le=1.0, default=0.0)
    temporal_urgency: float = Field(ge=0.0, le=1.0, default=0.0)
    source_credibility: float = Field(ge=0.0, le=1.0, default=0.0)

    @computed_field
    @property
    def level(self) -> SeverityLevel:
        if self.overall >= 0.80:
            return SeverityLevel.CRITICAL
        elif self.overall >= 0.60:
            return SeverityLevel.HIGH
        elif self.overall >= 0.40:
            return SeverityLevel.ELEVATED
        elif self.overall >= 0.20:
            return SeverityLevel.GUARDED
        return SeverityLevel.LOW


class CrisisEvent(BaseModel):
    """A single event in the crisis timeline."""
    id: str
    timestamp: datetime
    event_type: EventType
    source: str
    headline: str
    body: str
    entities: list[Entity] = []
    sentiment: Optional[SentimentResult] = None
    severity: Optional[SeverityScore] = None
    parent_event_id: Optional[str] = None  # for propagation tracking

    @computed_field
    @property
    def is_corporate_action(self) -> bool:
        return self.event_type == EventType.CORPORATE_DIRECTIVE

    @computed_field
    @property
    def is_escalation(self) -> bool:
        return self.severity is not None and self.severity.overall >= 0.60


class MarketSnapshot(BaseModel):
    """Point-in-time market data for correlation analysis."""
    timestamp: datetime
    symbol: str
    price: float
    change_pct: float
    volume: Optional[int] = None
    vix: Optional[float] = None


class PropagationEdge(BaseModel):
    """
    Tracks how one event triggers another.
    Example: Iranian threat → Goldman WFH directive → GS stock dip
    """
    source_event_id: str
    target_event_id: str
    lag_minutes: int
    propagation_type: str  # "caused", "correlated", "followed"
    confidence: float = Field(ge=0.0, le=1.0)


class CorrelationResult(BaseModel):
    """Output of market-event correlation analysis."""
    event_id: str
    symbol: str
    lag_hours: int
    pearson_r: float
    p_value: float
    price_change_pct: float
    volume_change_pct: Optional[float] = None
    is_significant: bool = False  # p < 0.05
