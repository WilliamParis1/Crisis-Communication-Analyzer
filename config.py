"""
Configuration for Crisis Communication Analyzer.
Edit these values to connect live data sources or adjust scoring behavior.
Threat keywords are loaded from keywords.yaml — edit that file to tune the NLP.
"""

import logging
import logging.config
from pathlib import Path

import yaml

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / ".cache"
LOGS_DIR = PROJECT_ROOT / "logs"

# ── Logging ────────────────────────────────────────────────────────────
LOGS_DIR.mkdir(exist_ok=True)

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "detailed": {
            "format": "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
            "datefmt": "%Y-%m-%dT%H:%M:%S",
        },
        "simple": {
            "format": "%(levelname)-8s  %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "WARNING",
            "formatter": "simple",
            "stream": "ext://sys.stderr",
        },
        "file": {
            "class": "logging.FileHandler",
            "level": "DEBUG",
            "formatter": "detailed",
            "filename": str(LOGS_DIR / "crisis_analyzer.log"),
            "mode": "a",
            "encoding": "utf-8",
        },
    },
    "root": {
        "level": "DEBUG",
        "handlers": ["console", "file"],
    },
}

logging.config.dictConfig(LOGGING_CONFIG)

# ── Ingestion Sources ──────────────────────────────────────────────────
RSS_FEEDS = [
    "https://feeds.reuters.com/reuters/worldNews",
    "https://feeds.bbci.co.uk/news/world/middle_east/rss.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
]

# Add API keys here for live data (leave empty to use sample data)
NEWS_API_KEY = ""
MARKET_DATA_API_KEY = ""  # Alpha Vantage, Polygon, etc.

# ── NLP / Severity Scoring ─────────────────────────────────────────────
# Weights for the composite severity score (must sum to 1.0)
SEVERITY_WEIGHTS = {
    "keyword_density": 0.30,
    "entity_gravity": 0.25,
    "sentiment_polarity": 0.20,
    "temporal_urgency": 0.15,
    "source_credibility": 0.10,
}

# Threat keywords — loaded from keywords.yaml for easy editing
def _load_keywords() -> dict:
    kw_path = PROJECT_ROOT / "keywords.yaml"
    if kw_path.exists():
        with open(kw_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # Ensure all three tiers exist
        return {
            "tier_3_critical": data.get("tier_3_critical", []),
            "tier_2_elevated": data.get("tier_2_elevated", []),
            "tier_1_watch": data.get("tier_1_watch", []),
        }
    # Fallback hard-coded defaults if YAML is missing
    logging.getLogger(__name__).warning("keywords.yaml not found; using built-in defaults")
    return {
        "tier_3_critical": [
            "strike", "attack", "missile", "bomb", "evacuate", "imminent",
            "war", "invasion", "nuclear", "chemical", "biological",
        ],
        "tier_2_elevated": [
            "threat", "sanctions", "military", "deploy", "mobilize",
            "closure", "shutdown", "shelter", "work from home", "wfh",
            "suspend operations", "travel ban", "no-fly zone",
        ],
        "tier_1_watch": [
            "tensions", "advisory", "warning", "caution", "monitor",
            "escalation", "rhetoric", "posturing", "drills", "exercises",
        ],
    }

THREAT_KEYWORDS = _load_keywords()

# Entity gravity: how much weight a named entity adds to severity
ENTITY_GRAVITY = {
    "countries": {
        "iran": 0.9, "israel": 0.9, "russia": 0.8, "china": 0.7,
        "uae": 0.6, "saudi arabia": 0.6, "qatar": 0.5,
    },
    "cities": {
        "dubai": 0.8, "abu dhabi": 0.7, "riyadh": 0.7,
        "tehran": 0.8, "doha": 0.5, "manama": 0.5,
    },
    "organizations": {
        "goldman sachs": 0.7, "citi": 0.7, "citigroup": 0.7,
        "jpmorgan": 0.7, "hsbc": 0.6, "standard chartered": 0.6,
        "difc": 0.8, "adgm": 0.6, "irgc": 0.9,
        "pentagon": 0.8, "nato": 0.7,
    },
}

# ── Market Correlation ─────────────────────────────────────────────────
MARKET_SYMBOLS = {
    "safe_havens": ["GLD", "TLT", "JPY=X", "CHF=X"],
    "risk_assets": ["EWU", "EWG", "QQQ"],  # regional / risk ETFs
    "volatility": ["^VIX"],
    "me_exposure": ["UAE.L", "KSA", "GULF"],  # ME-specific ETFs
    "bank_stocks": ["GS", "C", "JPM", "HSBC"],
}

CORRELATION_LAG_HOURS = [0, 1, 4, 8, 24, 48]  # lag windows to test

# Minimum data points required for correlation to be considered valid
CORRELATION_MIN_POINTS = 3

# ── Temporal Urgency ───────────────────────────────────────────────────
URGENCY_MARKERS = [
    "immediately", "now", "today", "tonight", "within hours",
    "effective immediately", "until further notice", "as of",
    "breaking", "just in", "developing",
]

# ── Source Credibility ─────────────────────────────────────────────────
SOURCE_CREDIBILITY = {
    "reuters": 0.95,
    "bloomberg": 0.93,
    "bbc": 0.90,
    "al jazeera": 0.85,
    "financial times": 0.92,
    "wall street journal": 0.91,
    "associated press": 0.94,
    "cnbc": 0.80,
    "twitter": 0.40,
    "telegram": 0.35,
    "unknown": 0.30,
}

# ── Display ────────────────────────────────────────────────────────────
SEVERITY_THRESHOLDS = {
    "critical": 0.80,
    "high": 0.60,
    "elevated": 0.40,
    "guarded": 0.20,
    "low": 0.00,
}

SEVERITY_COLORS = {
    "critical": "red",
    "high": "orange1",
    "elevated": "yellow",
    "guarded": "cyan",
    "low": "green",
}
