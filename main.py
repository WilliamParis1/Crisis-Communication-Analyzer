#!/usr/bin/env python3
"""
Crisis Communication Analyzer — Main Entry Point

Analyze how corporate crisis communications propagate through
financial markets using NLP severity scoring and market correlation.

Usage:
    python main.py                           # Full pipeline
    python main.py --mode ingest             # Ingest only
    python main.py --mode analyze            # NLP analysis only
    python main.py --mode correlate          # Market correlation only
    python main.py --mode visualize          # Visualization only
    python main.py --output json             # Export results to JSON
    python main.py --output csv              # Export results to CSV
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

# Logging is configured by importing config (sets up handlers)
import config  # noqa: F401 — side-effect import for logging setup

logger = logging.getLogger(__name__)
console = Console()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crisis Communication Analyzer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--mode",
        choices=["full", "ingest", "analyze", "correlate", "visualize"],
        default="full",
        help="Pipeline mode (default: full)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Override data directory",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Focus on a specific market symbol (e.g., GS, C, ^VIX)",
    )
    parser.add_argument(
        "--no-charts",
        action="store_true",
        help="Skip terminal charts",
    )
    parser.add_argument(
        "--output",
        choices=["json", "csv"],
        default=None,
        help="Export analysis results to a file (json or csv)",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Path for exported results (defaults to crisis_analysis.{json|csv})",
    )
    return parser.parse_args()


async def run_ingest():
    """Stage 1: Load or fetch crisis events."""
    from ingestion import load_sample_data

    console.print("\n[bold cyan]═══ STAGE 1: INGESTION ═══[/bold cyan]\n")
    events = await load_sample_data()
    console.print(f"  Loaded [bold]{len(events)}[/bold] events from sample dataset")

    for evt in events:
        console.print(
            f"  [dim]{evt.timestamp.strftime('%H:%M')}[/dim]  "
            f"[bold]{evt.event_type.value:25s}[/bold]  {evt.headline[:60]}"
        )

    logger.info("Ingestion complete: %d events loaded", len(events))
    return events


def run_analyze(events):
    """Stage 2: NLP analysis — sentiment, entities, severity."""
    from analysis import analyze_all, get_propagation_summary

    console.print("\n[bold cyan]═══ STAGE 2: NLP ANALYSIS ═══[/bold cyan]\n")
    events = analyze_all(events)

    for evt in events:
        s = evt.severity
        level_str = s.level.value.upper() if s else "N/A"
        score_str = f"{s.overall:.3f}" if s else "N/A"
        console.print(
            f"  [{evt.id}] severity={score_str}  level={level_str:10s}  "
            f"entities={len(evt.entities)}  {evt.headline[:50]}"
        )

    chains, edges = get_propagation_summary(events)
    console.print(f"\n  Propagation chains found: [bold]{len(chains)}[/bold]")
    for root_id, chain in chains.items():
        console.print(f"    Root [{root_id}] → {len(chain)} event(s) in chain")
    console.print(f"  Propagation edges computed: [bold]{len(edges)}[/bold]")

    logger.info("Analysis complete: %d events, %d propagation edges", len(events), len(edges))
    return events


def run_correlate(events, symbol=None):
    """Stage 3: Market correlation analysis."""
    from market import generate_impact_summary, load_market_data, run_correlation_sweep

    console.print("\n[bold cyan]═══ STAGE 3: MARKET CORRELATION ═══[/bold cyan]\n")

    market_df = load_market_data()
    console.print(f"  Loaded [bold]{len(market_df)}[/bold] market data points")
    console.print(f"  Symbols: {', '.join(market_df['symbol'].unique())}")

    symbols = [symbol] if symbol else None
    corr_df = run_correlation_sweep(events, market_df, symbols=symbols)
    summary = generate_impact_summary(events, market_df)

    significant = corr_df[corr_df.get("is_significant", False) == True] if "is_significant" in corr_df.columns else corr_df
    console.print(f"  Significant correlations (p<0.05): [bold]{len(significant)}[/bold]")

    return corr_df, summary, market_df


def run_visualize(events, corr_df=None, summary=None, market_df=None, symbol=None, no_charts=False):
    """Stage 4: Render all visualizations."""
    from visualization import (
        console,
        plot_market_impact,
        plot_severity_over_time,
        print_correlation_table,
        print_impact_summary,
        print_propagation_tree,
        print_severity_table,
        print_timeline,
    )

    console.print("\n[bold cyan]═══ STAGE 4: VISUALIZATION ═══[/bold cyan]\n")

    print_timeline(events)
    print_severity_table(events)
    print_propagation_tree(events)

    if summary:
        print_impact_summary(summary)

    if corr_df is not None:
        print_correlation_table(corr_df)

    if not no_charts:
        plot_severity_over_time(events)
        if market_df is not None:
            target_sym = symbol or "GS"
            plot_market_impact(market_df, target_sym)


def export_results(
    events,
    corr_df=None,
    summary=None,
    output_format: str = "json",
    output_path: Path | None = None,
) -> Path:
    """Export analysis results to JSON or CSV."""
    output_path = output_path or Path(f"crisis_analysis.{output_format}")

    if output_format == "json":
        data = {
            "events": [
                {
                    "id": e.id,
                    "timestamp": e.timestamp.isoformat(),
                    "event_type": e.event_type.value,
                    "source": e.source,
                    "headline": e.headline,
                    "severity": e.severity.overall if e.severity else None,
                    "level": e.severity.level.value if e.severity else None,
                    "keyword_density": e.severity.keyword_density if e.severity else None,
                    "entity_gravity": e.severity.entity_gravity if e.severity else None,
                    "sentiment_polarity": e.severity.sentiment_polarity if e.severity else None,
                    "temporal_urgency": e.severity.temporal_urgency if e.severity else None,
                    "source_credibility": e.severity.source_credibility if e.severity else None,
                    "entities": [{"name": ent.name, "type": ent.entity_type, "gravity": ent.gravity} for ent in e.entities],
                    "parent_event_id": e.parent_event_id,
                }
                for e in events
            ],
            "correlations": corr_df.to_dict(orient="records") if corr_df is not None else None,
            "summary": summary,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, default=str)

    elif output_format == "csv":
        fieldnames = [
            "id", "timestamp", "event_type", "source", "headline",
            "severity", "level", "keyword_density", "entity_gravity",
            "sentiment_polarity", "temporal_urgency", "source_credibility",
            "parent_event_id",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for e in events:
                s = e.severity
                writer.writerow({
                    "id": e.id,
                    "timestamp": e.timestamp.isoformat(),
                    "event_type": e.event_type.value,
                    "source": e.source,
                    "headline": e.headline,
                    "severity": s.overall if s else "",
                    "level": s.level.value if s else "",
                    "keyword_density": s.keyword_density if s else "",
                    "entity_gravity": s.entity_gravity if s else "",
                    "sentiment_polarity": s.sentiment_polarity if s else "",
                    "temporal_urgency": s.temporal_urgency if s else "",
                    "source_credibility": s.source_credibility if s else "",
                    "parent_event_id": e.parent_event_id or "",
                })

    logger.info("Exported results to %s", output_path)
    return output_path


async def main():
    args = parse_args()
    logger.info("Pipeline starting in mode=%s", args.mode)

    console.print(Panel.fit(
        "[bold red]CRISIS COMMUNICATION ANALYZER[/bold red]\n"
        "[dim]Iran-Dubai Banking Threat — March 2026[/dim]",
        border_style="red",
    ))

    if args.mode in ("full", "ingest"):
        events = await run_ingest()
    else:
        from ingestion import load_sample_data
        events = await load_sample_data()

    if args.mode in ("full", "analyze"):
        events = run_analyze(events)
    elif args.mode != "ingest":
        from analysis import analyze_all
        events = analyze_all(events)

    corr_df, summary, market_df = None, None, None
    if args.mode in ("full", "correlate"):
        corr_df, summary, market_df = run_correlate(events, args.symbol)

    if args.mode in ("full", "visualize"):
        run_visualize(
            events, corr_df, summary, market_df,
            symbol=args.symbol, no_charts=args.no_charts,
        )

    if args.output:
        out_path = export_results(
            events,
            corr_df=corr_df,
            summary=summary,
            output_format=args.output,
            output_path=args.output_path,
        )
        console.print(f"\n[bold green]✓ Results exported to {out_path}[/bold green]")

    console.print("\n[bold green]✓ Pipeline complete.[/bold green]\n")
    logger.info("Pipeline complete")


if __name__ == "__main__":
    asyncio.run(main())
