from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "demo"
GRAPHICS = ROOT / "docs" / "graphics"

sns.set_theme(style="whitegrid")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_banner() -> None:
    plt.figure(figsize=(13, 4))
    plt.axis("off")
    plt.text(0.02, 0.72, "Edge AI Benchmark Suite", fontsize=28, weight="bold", color="#1d3557")
    plt.text(0.02, 0.42, "Accuracy, Latency, Memory, and Energy Trade-offs", fontsize=24, weight="bold", color="#2a9d8f")
    plt.text(
        0.02,
        0.14,
        "A systems-style benchmark across tabular, vision, and lightweight transformer workloads.",
        fontsize=12,
        color="#264653",
    )
    plt.tight_layout()
    plt.savefig(GRAPHICS / "benchmark_banner.png", dpi=180, bbox_inches="tight")
    plt.close()


def build_score_chart(frame: pd.DataFrame) -> None:
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(data=frame.sort_values("composite_score", ascending=False), x="model_name", y="composite_score", hue="dataset", palette="crest")
    ax.set_title("Composite quality score by model")
    ax.tick_params(axis="x", rotation=28)
    plt.tight_layout()
    plt.savefig(GRAPHICS / "composite_scores.png", dpi=180)
    plt.close()


def build_family_chart(frame: pd.DataFrame) -> None:
    summary = frame.groupby("family", as_index=False).agg(
        composite_score=("composite_score", "mean"),
        latency_ms=("latency_ms", "mean"),
        memory_mb=("memory_mb", "mean"),
    )
    plt.figure(figsize=(8, 5))
    ax = sns.scatterplot(data=summary, x="latency_ms", y="composite_score", hue="family", size="memory_mb", sizes=(100, 300), palette="rocket")
    ax.set_title("Family-level trade-off snapshot")
    ax.set_xlabel("Mean latency (ms)")
    ax.set_ylabel("Mean composite score")
    plt.tight_layout()
    plt.savefig(GRAPHICS / "family_tradeoffs.png", dpi=180)
    plt.close()


def main() -> None:
    ensure_dir(GRAPHICS)
    records = pd.read_csv(OUTPUT / "benchmark_results.csv")
    records["composite_score"] = (records["accuracy"] + records["f1"] + records["auroc"]) / 3.0
    build_banner()
    build_score_chart(records)
    build_family_chart(records)
    print(f"Generated README graphics in {GRAPHICS}")


if __name__ == "__main__":
    main()
