"""Typer CLI entry point (``logsage``). Commands are added phase by phase."""

from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from logsage import __version__
from logsage.config import get_settings

app = typer.Typer(help="LogSage: GenAI CI-failure triage.", no_args_is_help=True)
console = Console()


@app.command()
def version() -> None:
    """Print the LogSage version."""
    console.print(f"logsage {__version__}")


@app.command()
def config() -> None:
    """Show the effective configuration (secrets masked)."""
    table = Table("setting", "value")
    for name, value in get_settings().model_dump().items():
        table.add_row(name, str(value))  # SecretStr dumps as '**********'
    console.print(table)


if __name__ == "__main__":
    app()
