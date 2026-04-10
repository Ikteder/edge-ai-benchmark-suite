from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from edge_ai_benchmark.pipeline import run_suite

app = typer.Typer(help="Edge AI benchmark suite for accuracy-efficiency trade-offs.")
console = Console()


@app.callback()
def main() -> None:
    """Run benchmark commands."""


@app.command("run-demo")
def run_demo(config_path: Path) -> None:
    result = run_suite(config_path)
    table = Table(title=result.run.title)
    table.add_column("Dataset")
    table.add_column("Model")
    table.add_column("Family")
    table.add_column("Accuracy")
    table.add_column("F1")
    table.add_column("AUROC")
    table.add_column("Latency (ms)")
    for record in result.run.records:
        table.add_row(
            record.dataset,
            record.model_name,
            record.family,
            f"{record.accuracy:.3f}",
            f"{record.f1:.3f}",
            f"{record.auroc:.3f}",
            f"{record.latency_ms:.3f}",
        )
    console.print(table)
    for label, artifact in result.artifacts.items():
        console.print(f"[green]{label}:[/green] {artifact}")


if __name__ == "__main__":
    app()
