# Crisis Communication Analyzer

Analyze how corporate crisis communications (WFH directives, office closures, travel bans) propagate through financial markets. Uses NLP to score severity of geopolitical advisories and correlates them with asset price movements, CDS spreads, and trading volume anomalies.

## Architecture

```
ingestion/       → Async scrapers for news feeds, corporate advisories, gov alerts
analysis/        → NLP pipeline: sentiment, entity extraction, severity scoring
market/          → Market impact tracker: correlates events with price action
models/          → Domain models (Event, CrisisSignal, MarketSnapshot)
visualization/   → Terminal-based timeline and impact plots
data/            → Sample dataset: Iran-Dubai threat scenario (March 2026)
```

## Quickstart

```bash
pip install -r requirements.txt
python main.py                    # Run full pipeline on sample data
python main.py --mode ingest      # Ingest only
python main.py --mode analyze     # Analyze cached events
python main.py --mode correlate   # Market correlation only
```

## Key Features

- **Severity Scoring**: Multi-signal NLP scorer combining keyword density, named entity gravity, and temporal urgency
- **Propagation Tracking**: Maps how a single geopolitical event cascades into corporate actions across firms and geographies
- **Market Correlation**: Lag-adjusted correlation between crisis severity scores and market indicators (VIX, sector ETFs, CDS spreads)
- **Async Pipeline**: All I/O-bound ingestion is async-first for real-time monitoring use cases

## Configuration

Edit `config.py` to set API keys, RSS feeds, and market data sources. The project ships with a fully functional offline mode using the bundled sample dataset.

## Sample Scenario

The included dataset models the **Iran-Dubai banking threat (March 2026)**:
- Iranian military threats against financial infrastructure in Dubai
- Goldman Sachs, Citi, and other firms issuing WFH directives
- DIFC advisory requiring office attendance approval
- Regional escalation signals from government and military sources
