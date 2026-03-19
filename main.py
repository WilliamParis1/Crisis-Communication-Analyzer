#!/usr/bin/env python3
"""
Crisis Communication Analyzer — Main Entry Point

Analyze how corporate crisis communications propagate through
financial markets using NLP severity scoring and market correlation.

Usage:
    python main.py                    # Full pipeline
    python main.py --mode ingest      # Ingest only
    python main.py --mode analyze     # NLP analysis only
    python main.py --mode correlate   # Market correlation only
    python main.py --mode visualize   # Visualization only (requires prior run)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from rich.console import Console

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

    # Propagation summary
    chains = get_propagation_summary(events)
    console.print(f"\n  Propagation chains found: [bold]{len(chains)}[/bold]")
    for root_id, chain in chains.items():
        console.print(f"    Root [{root_id}] → {len(chain)} events in chain")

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

    # Timeline
    print_timeline(events)

    # Severity breakdown
    print_severity_table(events)

    # Propagation tree
    print_propagation_tree(events)

    # Impact summary
    if summary:
        print_impact_summary(summary)

    # Correlation table
    if corr_df is not None:
        print_correlation_table(corr_df)

    # Terminal charts
    if not no_charts:
        plot_severity_over_time(events)
        if market_df is not None:
            target_sym = symbol or "GS"
            plot_market_impact(market_df, target_sym)


async def main():
    args = parse_args()

    console.print(Panel.fit(
        "[bold red]CRISIS COMMUNICATION ANALYZER[/bold red]\n"
        "[dim]Iran-Dubai Banking Threat — March 2026[/dim]",
        border_style="red",
    ))

    if args.mode in ("full", "ingest"):
        events = await run_ingest()
    else:
        # Need events for other modes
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

    console.print("\n[bold green]✓ Pipeline complete.[/bold green]\n")


if __name__ == "__main__":
    from rich.panel import Panel
    asyncio.run(main())
