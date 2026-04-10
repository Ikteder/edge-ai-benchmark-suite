from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from jinja2 import Template

from edge_ai_benchmark.types import SuiteRun
from edge_ai_benchmark.utils import ensure_dir, write_json


sns.set_theme(style="whitegrid")

HTML_TEMPLATE = Template(
    """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{{ title }}</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; background: #f7f5ef; color: #1f2430; }
    .hero { background: linear-gradient(135deg, #1d3557, #2a9d8f); color: white; padding: 28px; border-radius: 18px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; margin-top: 20px; }
    .card { background: white; padding: 18px; border-radius: 14px; box-shadow: 0 8px 18px rgba(0,0,0,0.08); }
    img { max-width: 100%; border-radius: 12px; }
    table { border-collapse: collapse; width: 100%; margin-top: 12px; }
    th, td { border-bottom: 1px solid #e7e0d3; text-align: left; padding: 8px; }
  </style>
</head>
<body>
  <div class="hero">
    <h1>{{ title }}</h1>
    <p>Generated at {{ generated_at }}</p>
  </div>
  <div class="grid">
    {% for artifact in artifact_images %}
    <div class="card">
      <h3>{{ artifact.label }}</h3>
      <img src="{{ artifact.path }}" alt="{{ artifact.label }}" />
    </div>
    {% endfor %}
  </div>
  <div class="card" style="margin-top: 20px;">
    <h2>Benchmark Table</h2>
    {{ table_html | safe }}
  </div>
  <div class="card" style="margin-top: 20px;">
    <h2>Failure Cases</h2>
    {{ failure_html | safe }}
  </div>
</body>
</html>
"""
)


def create_plots(records: pd.DataFrame, output_dir: Path) -> dict[str, str]:
    artifacts: dict[str, str] = {}
    plt.figure(figsize=(9, 6))
    ax = sns.scatterplot(
        data=records,
        x="latency_ms",
        y="composite_score",
        hue="family",
        size="memory_mb",
        style="dataset",
        sizes=(70, 220),
        palette="crest",
    )
    ax.set_title("Accuracy-efficiency trade-off")
    ax.set_xlabel("Latency per sample (ms)")
    ax.set_ylabel("Composite quality score")
    plt.tight_layout()
    path = output_dir / "accuracy_latency_tradeoff.png"
    plt.savefig(path, dpi=180)
    plt.close()
    artifacts["accuracy_latency_tradeoff"] = str(path)

    plt.figure(figsize=(9, 6))
    ax = sns.scatterplot(
        data=records,
        x="energy_proxy",
        y="composite_score",
        hue="family",
        style="dataset",
        size="model_size_mb",
        sizes=(70, 220),
        palette="rocket",
    )
    ax.set_title("Energy proxy vs predictive quality")
    ax.set_xlabel("Energy proxy")
    ax.set_ylabel("Composite quality score")
    plt.tight_layout()
    path = output_dir / "energy_tradeoff.png"
    plt.savefig(path, dpi=180)
    plt.close()
    artifacts["energy_tradeoff"] = str(path)

    plt.figure(figsize=(10, 5))
    table = records.sort_values(["dataset", "composite_score"], ascending=[True, False])
    ax = sns.barplot(data=table, x="model_name", y="latency_ms", hue="dataset", palette="mako")
    ax.set_title("Latency comparison across models")
    ax.tick_params(axis="x", rotation=28)
    ax.set_ylabel("Latency per sample (ms)")
    plt.tight_layout()
    path = output_dir / "latency_comparison.png"
    plt.savefig(path, dpi=180)
    plt.close()
    artifacts["latency_comparison"] = str(path)

    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=table, x="model_name", y="memory_mb", hue="dataset", palette="viridis")
    ax.set_title("Peak memory comparison")
    ax.tick_params(axis="x", rotation=28)
    ax.set_ylabel("Peak RSS (MB)")
    plt.tight_layout()
    path = output_dir / "memory_comparison.png"
    plt.savefig(path, dpi=180)
    plt.close()
    artifacts["memory_comparison"] = str(path)
    return artifacts


def pareto_front(records: pd.DataFrame) -> pd.DataFrame:
    ordered = records.sort_values(["latency_ms", "composite_score"], ascending=[True, False]).copy()
    running_best = -1.0
    flags = []
    for _, row in ordered.iterrows():
        is_pareto = row["composite_score"] > running_best
        flags.append(is_pareto)
        running_best = max(running_best, row["composite_score"])
    ordered["is_pareto"] = flags
    return ordered


def write_suite_outputs(run: SuiteRun, output_dir: str | Path) -> dict[str, str]:
    directory = ensure_dir(output_dir)
    records = pd.DataFrame([record.to_dict() for record in run.records])
    records["composite_score"] = (records["accuracy"] + records["f1"] + records["auroc"]) / 3.0
    plots = create_plots(records, directory)
    pareto = pareto_front(records)
    records_path = directory / "benchmark_results.csv"
    pareto_path = directory / "pareto_front.csv"
    failure_path = directory / "failure_cases.csv"
    json_path = directory / "suite_report.json"
    markdown_path = directory / "suite_report.md"
    html_path = directory / "suite_report.html"
    records.to_csv(records_path, index=False)
    pareto.to_csv(pareto_path, index=False)
    failure_frame = pd.DataFrame([case.to_dict() for case in run.failure_cases])
    failure_frame.to_csv(failure_path, index=False)
    payload = run.to_dict()
    payload["artifacts"] = {**payload["artifacts"], **plots}
    write_json(json_path, payload)
    markdown = [
        f"# {run.title}",
        "",
        f"Generated at: `{run.generated_at}`",
        "",
        "## Benchmark Table",
        "",
        records.sort_values("composite_score", ascending=False).to_markdown(index=False),
        "",
        "## Pareto Front",
        "",
        pareto[pareto["is_pareto"]].sort_values("latency_ms").to_markdown(index=False),
        "",
        "## Failure Case Analysis",
        "",
        failure_frame.head(12).to_markdown(index=False) if not failure_frame.empty else "No failure cases recorded.",
    ]
    markdown_path.write_text("\n".join(markdown), encoding="utf-8")
    artifact_images = [{"label": key.replace("_", " ").title(), "path": Path(value).name} for key, value in plots.items()]
    html_path.write_text(
        HTML_TEMPLATE.render(
            title=run.title,
            generated_at=run.generated_at,
            artifact_images=artifact_images,
            table_html=records.sort_values("composite_score", ascending=False).to_html(index=False),
            failure_html=failure_frame.head(20).to_html(index=False) if not failure_frame.empty else "<p>No failure cases recorded.</p>",
        ),
        encoding="utf-8",
    )
    return {
        "benchmark_results": str(records_path),
        "pareto_front": str(pareto_path),
        "failure_cases": str(failure_path),
        "suite_report_json": str(json_path),
        "suite_report_md": str(markdown_path),
        "suite_report_html": str(html_path),
        **plots,
    }
