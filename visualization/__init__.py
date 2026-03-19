"""
Terminal-based visualization for crisis analysis output.
Uses Rich for formatted tables/panels and Plotext for inline charts.
"""

from __future__ import annotations

from datetime import datetime

import plotext as plt
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from config import SEVERITY_COLORS, SEVERITY_THRESHOLDS
from models import CrisisEvent

console = Console()


# ═══════════════════════════════════════════════════════════════════════
#  Severity Color Helper
# ═══════════════════════════════════════════════════════════════════════

def _severity_style(level: str) -> str:
    return SEVERITY_COLORS.get(level, "white")


def _severity_bar(score: float, width: int = 20) -> Text:
    """Create a colored progress bar for severity."""
    filled = int(score * width)
    empty = width - filled

    level = "low"
    for lv, threshold in sorted(SEVERITY_THRESHOLDS.items(), key=lambda x: -x[1]):
        if score >= threshold:
            level = lv
            break

    bar = Text()
    bar.append("█" * filled, style=_severity_style(level))
    bar.append("░" * empty, style="dim")
    bar.append(f" {score:.2f}", style="bold")
    return bar


# ═══════════════════════════════════════════════════════════════════════
#  Timeline View
# ═══════════════════════════════════════════════════════════════════════

def print_timeline(events: list[CrisisEvent]) -> None:
    """Print a chronological timeline of crisis events with severity."""
    console.print()
    console.rule("[bold]Crisis Timeline[/bold]")
    console.print()

    sorted_events = sorted(events, key=lambda e: e.timestamp)

    for event in sorted_events:
        severity = event.severity
        level = severity.level.value if severity else "unknown"
        score = severity.overall if severity else 0.0
        style = _severity_style(level)

        time_str = event.timestamp.strftime("%H:%M UTC")
        type_badge = f"[bold {style}][{event.event_type.value.upper()}][/bold {style}]"

        console.print(
            f"  [dim]{time_str}[/dim]  {type_badge}  "
            f"[bold]{event.headline}[/bold]"
        )
        console.print(f"           Source: [italic]{event.source}[/italic]  │  ", end="")
        console.print(_severity_bar(score))

        if event.entities:
            entity_names = ", ".join(e.name for e in event.entities[:5])
            console.print(f"           Entities: [cyan]{entity_names}[/cyan]")
        console.print()


# ═══════════════════════════════════════════════════════════════════════
#  Severity Breakdown Table
# ═══════════════════════════════════════════════════════════════════════

def print_severity_table(events: list[CrisisEvent]) -> None:
    """Print a detailed severity breakdown for all events."""
    table = Table(title="Severity Score Breakdown", show_lines=True)
    table.add_column("Event", style="bold", max_width=40)
    table.add_column("Overall", justify="center")
    table.add_column("Keywords", justify="center")
    table.add_column("Entities", justify="center")
    table.add_column("Sentiment", justify="center")
    table.add_column("Urgency", justify="center")
    table.add_column("Source", justify="center")
    table.add_column("Level", justify="center")

    sorted_events = sorted(
        events, key=lambda e: e.severity.overall if e.severity else 0, reverse=True
    )

    for event in sorted_events:
        s = event.severity
        if not s:
            continue
        style = _severity_style(s.level.value)
        table.add_row(
            event.headline[:40],
            f"[bold {style}]{s.overall:.3f}[/bold {style}]",
            f"{s.keyword_density:.3f}",
            f"{s.entity_gravity:.3f}",
            f"{s.sentiment_polarity:.3f}",
            f"{s.temporal_urgency:.3f}",
            f"{s.source_credibility:.3f}",
            f"[{style}]{s.level.value.upper()}[/{style}]",
        )

    console.print()
    console.print(table)


# ═══════════════════════════════════════════════════════════════════════
#  Propagation Tree
# ═══════════════════════════════════════════════════════════════════════

def print_propagation_tree(events: list[CrisisEvent]) -> None:
    """Visualize event propagation as a tree structure."""
    console.print()
    console.rule("[bold]Event Propagation Tree[/bold]")
    console.print()

    event_map = {e.id: e for e in events}
    children_map: dict[str, list[str]] = {}
    for e in events:
        if e.parent_event_id:
            children_map.setdefault(e.parent_event_id, []).append(e.id)

    roots = [e for e in events if e.parent_event_id is None]

    for root in roots:
        level = root.severity.level.value if root.severity else "unknown"
        style = _severity_style(level)
        tree = Tree(
            f"[bold {style}]⚡ {root.headline}[/bold {style}]"
            f"  [dim]({root.source})[/dim]"
        )
        _build_tree(tree, root.id, children_map, event_map)
        console.print(tree)
        console.print()


def _build_tree(
    tree: Tree,
    parent_id: str,
    children_map: dict[str, list[str]],
    event_map: dict[str, CrisisEvent],
) -> None:
    """Recursively build the tree branches."""
    for child_id in children_map.get(parent_id, []):
        child = event_map.get(child_id)
        if not child:
            continue
        level = child.severity.level.value if child.severity else "unknown"
        style = _severity_style(level)
        score = child.severity.overall if child.severity else 0.0

        time_str = child.timestamp.strftime("%H:%M")
        label = (
            f"[{style}]→ {child.headline[:60]}[/{style}]"
            f"  [dim]{time_str} │ {child.event_type.value}[/dim]"
            f"  [{style}]{score:.2f}[/{style}]"
        )
        branch = tree.add(label)
        _build_tree(branch, child.id, children_map, event_map)


# ═══════════════════════════════════════════════════════════════════════
#  Market Impact Charts (terminal)
# ═══════════════════════════════════════════════════════════════════════

def plot_severity_over_time(events: list[CrisisEvent]) -> None:
    """Plot severity scores over time using plotext."""
    sorted_events = sorted(events, key=lambda e: e.timestamp)
    analyzed = [e for e in sorted_events if e.severity]

    if not analyzed:
        console.print("[yellow]No analyzed events to plot.[/yellow]")
        return

    times = [e.timestamp.strftime("%H:%M") for e in analyzed]
    scores = [e.severity.overall for e in analyzed]

    plt.clear_figure()
    plt.theme("dark")
    plt.title("Crisis Severity Over Time")
    plt.xlabel("Time (UTC)")
    plt.ylabel("Severity Score")
    plt.plot(scores, marker="braille", label="Severity")
    plt.xticks(list(range(len(times))), times)
    plt.ylim(0, 1)
    plt.show()
    print()


def plot_market_impact(market_df, symbol: str = "GS") -> None:
    """Plot price change for a symbol over time."""
    import pandas as pd

    sym_data = market_df[market_df["symbol"] == symbol].sort_values("timestamp")
    if sym_data.empty:
        console.print(f"[yellow]No market data for {symbol}.[/yellow]")
        return

    times = [t.strftime("%H:%M") for t in sym_data["timestamp"]]
    changes = sym_data["change_pct"].tolist()

    plt.clear_figure()
    plt.theme("dark")
    plt.title(f"{symbol} Price Change (%) During Crisis")
    plt.xlabel("Time (UTC)")
    plt.ylabel("Change %")
    plt.plot(changes, marker="braille", label=symbol, color="red")
    plt.xticks(list(range(len(times))), times)
    plt.show()
    print()


# ═══════════════════════════════════════════════════════════════════════
#  Impact Summary Panel
# ═══════════════════════════════════════════════════════════════════════

def print_impact_summary(summary: dict) -> None:
    """Print a formatted impact summary panel."""
    console.print()

    text = Text()
    text.append("CRISIS IMPACT SUMMARY\n\n", style="bold underline")
    text.append(f"  Total events tracked:    {summary['total_events']}\n")
    text.append(f"  Corporate actions:       {summary['corporate_actions']}\n")
    text.append(f"  Escalation events:       {summary['escalation_events']}\n")
    text.append(f"  Crisis span:             {summary['crisis_span_hours']}h\n")
    text.append(f"  Mean severity:           {summary['mean_severity']:.3f}\n")
    text.append(f"  Peak severity:           {summary['max_severity']:.3f}\n\n")
    text.append("  MARKET IMPACT:\n", style="bold")

    for sym, data in summary.get("market_impact", {}).items():
        decline = data["max_decline_pct"]
        color = "red" if decline < 0 else "green"
        text.append(f"    {sym:6s}  max decline: ", style="dim")
        text.append(f"{decline:+.2f}%", style=color)
        text.append(f"  │  close: {data['final_change_pct']:+.2f}%\n")

    console.print(Panel(text, border_style="red", expand=False))


# ═══════════════════════════════════════════════════════════════════════
#  Correlation Results Table
# ═══════════════════════════════════════════════════════════════════════

def print_correlation_table(corr_df) -> None:
    """Print correlation sweep results as a Rich table."""
    table = Table(title="Event-Market Correlation Analysis", show_lines=True)
    table.add_column("Symbol", style="bold")
    table.add_column("Lag (h)", justify="center")
    table.add_column("N", justify="center")
    table.add_column("Correlation", justify="center")
    table.add_column("Avg Severity", justify="center")
    table.add_column("Avg Δ Price", justify="center")
    table.add_column("Max Drawdown", justify="center")

    for _, row in corr_df.iterrows():
        if row.get("insufficient_data"):
            continue
        corr = row.get("correlation")
        if corr is None:
            continue

        corr_color = "red" if abs(corr) > 0.5 else "yellow" if abs(corr) > 0.3 else "dim"
        table.add_row(
            str(row["symbol"]),
            str(row["lag_hours"]),
            str(row["n"]),
            f"[{corr_color}]{corr:+.4f}[/{corr_color}]",
            f"{row.get('mean_severity', 0):.3f}",
            f"{row.get('mean_price_change', 0):+.2f}%",
            f"{row.get('max_drawdown', 0):+.2f}%",
        )

    console.print()
    console.print(table)
