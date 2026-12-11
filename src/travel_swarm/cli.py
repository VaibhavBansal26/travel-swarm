"""Interactive console for the Emergency Travel Response swarm."""

from __future__ import annotations

import argparse
import sys
import uuid

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .agents import ALL_SPECS, mermaid_diagram
from .config import Settings
from .scenarios import SCENARIOS, SCENARIOS_BY_KEY
from .swarm import TraceEvent, build_app, build_model, open_checkpointer, run_turn

console = Console()

HELP = """[bold]Commands[/bold]
  /agents   list the agents in the swarm
  /trace    toggle live agent trace (on by default)
  /new      start a new incident (fresh conversation)
  /help     show this help
  /quit     exit"""


def _print_event(event: TraceEvent) -> None:
    if event.kind == "handoff":
        console.print(f"  [magenta]↪ {event.agent} → {event.detail}[/magenta]")
    elif event.kind == "tool":
        console.print(f"  [dim]⚙ {event.agent}: {event.detail}[/dim]")


def _agents_table() -> Table:
    table = Table(title="Swarm agents", show_lines=False)
    table.add_column("Agent", style="cyan")
    table.add_column("Handles")
    table.add_column("Tools", style="dim")
    for spec in ALL_SPECS:
        table.add_row(spec.title, spec.description, ", ".join(t.name for t in spec.tools))
    return table


def _scenario_menu() -> str | None:
    table = Table(title="Emergency scenarios")
    table.add_column("#", style="bold")
    table.add_column("Scenario")
    for s in SCENARIOS:
        table.add_row(s.key, s.title)
    table.add_row("c", "Describe your own emergency")
    console.print(table)
    while True:
        choice = console.input("Choose a scenario [bold](1-6 or c)[/bold]: ").strip().lower()
        if choice in SCENARIOS_BY_KEY:
            return choice
        if choice == "c":
            return None
        console.print("[red]Invalid choice.[/red]")


def _ask(app, text: str, thread_id: str, settings: Settings, show_trace: bool) -> None:
    console.print(Panel(text, title="Traveller", border_style="blue"))
    try:
        with console.status("Agents are working…", spinner="dots"):
            result = run_turn(app, text, thread_id, settings, _print_event if show_trace else None)
    except Exception as exc:  # surface a friendly error but keep the session alive
        console.print(f"[red]Error:[/red] {exc}")
        console.print("[dim]Check your API key, model name (SWARM_MODEL) and network.[/dim]")
        return
    console.print(
        Panel(
            Markdown(result.reply),
            title=f"{result.agent}",
            subtitle=f"{len(result.trace)} steps · {result.elapsed_s:.1f}s",
            border_style="green",
        )
    )


def interactive(app, settings: Settings) -> None:
    console.print(
        Panel.fit(
            "[bold]Emergency Travel Response Swarm[/bold]\n"
            f"model: {settings.model} · memory: {settings.db_path or 'in-memory'}",
            border_style="red",
        )
    )
    show_trace = True
    while True:
        key = _scenario_menu()
        thread_id = f"incident-{uuid.uuid4().hex[:8]}"
        if key:
            scenario = SCENARIOS_BY_KEY[key]
            _ask(app, scenario.initial, thread_id, settings, show_trace)
            console.print(f"[dim]Suggested follow-up:[/dim] {scenario.followup}")
            console.print("[dim]Press Enter to send it, or type your own.[/dim]")
            pending: str | None = scenario.followup
        else:
            pending = None
        console.print(HELP)
        while True:
            try:
                text = console.input("[bold blue]you ›[/bold blue] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                return
            if not text and pending:
                text = pending
            pending = None
            if not text:
                continue
            if text in ("/quit", "/exit"):
                return
            if text == "/help":
                console.print(HELP)
            elif text == "/agents":
                console.print(_agents_table())
            elif text == "/trace":
                show_trace = not show_trace
                console.print(f"trace {'on' if show_trace else 'off'}")
            elif text == "/new":
                break
            else:
                _ask(app, text, thread_id, settings, show_trace)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="travel-swarm", description=__doc__)
    parser.add_argument("message", nargs="*", help="Send one message and exit (non-interactive)")
    parser.add_argument("--scenario", choices=list(SCENARIOS_BY_KEY), help="Run a built-in scenario and exit")
    parser.add_argument("--model", help="provider:model, e.g. anthropic:claude-sonnet-5-5 or openai:gpt-4o")
    parser.add_argument("--db", help="SQLite file for persistent conversation memory")
    parser.add_argument("--thread", help="Conversation id to continue (useful with --db)")
    parser.add_argument("--no-trace", action="store_true", help="Hide agent handoffs and tool calls")
    parser.add_argument("--diagram", action="store_true", help="Print the handoff graph as Mermaid and exit")
    args = parser.parse_args(argv)

    if args.diagram:
        print(mermaid_diagram())
        return 0

    settings = Settings.from_env(model=args.model, db_path=args.db)
    with open_checkpointer(settings.db_path) as checkpointer:
        app = build_app(build_model(settings), checkpointer)
        thread_id = args.thread or f"incident-{uuid.uuid4().hex[:8]}"
        if args.scenario:
            scenario = SCENARIOS_BY_KEY[args.scenario]
            for text in (scenario.initial, scenario.followup):
                _ask(app, text, thread_id, settings, not args.no_trace)
        elif args.message:
            _ask(app, " ".join(args.message), thread_id, settings, not args.no_trace)
        else:
            interactive(app, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
