# Edge AI Benchmark Suite for Accuracy-Efficiency Trade-offs

[![CI](https://github.com/Ikteder/edge-ai-benchmark-suite/actions/workflows/ci.yml/badge.svg)](https://github.com/Ikteder/edge-ai-benchmark-suite/actions/workflows/ci.yml)

![Benchmark Banner](docs/graphics/benchmark_banner.png)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Edge%20Benchmark-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-Lightweight%20Encoder-F4A261?style=for-the-badge)
![XGBoost](https://img.shields.io/badge/XGBoost-Tabular%20Baseline-264653?style=for-the-badge)
![Systems](https://img.shields.io/badge/Focus-Systems%20Tradeoffs-2A9D8F?style=for-the-badge)

This project benchmarks predictive quality against deployment cost under realistic edge constraints. Instead of treating accuracy as the only outcome, it compares model families across latency, throughput, memory, model size, parameter count, FLOPs where measurable, and an estimated energy proxy.

## Research question

**Which model families provide the best trade-off between predictive quality and deployment cost under realistic edge constraints?**

## What the suite compares

### Tabular / classical ML

- Logistic Regression
- Random Forest
- XGBoost

### Vision / deep learning

- ResNet18
- MobileNetV3
- EfficientNet-B0
- ConvNeXt-Tiny

### NLP / lightweight transformer

- DistilBERT encoder workload

## Datasets used in the demo run

| Dataset | Modality | Why it is included |
| --- | --- | --- |
| `Synthetic Churn` | tabular | controlled binary edge-classification baseline |
| `CIFAR-10 Subset` | vision | realistic image classification trade-offs |
| `20 Newsgroups Binary` | text | lightweight transformer deployment benchmark |

## Benchmark metrics

- Accuracy
- F1
- AUROC
- Latency per sample
- Throughput
- Peak memory
- Model size
- Parameter count
- FLOPs where measurable
- Estimated energy proxy

## Methodology

- Classical ML models are trained directly on the tabular churn workload.
- Vision models use frozen pretrained backbones with a logistic-regression linear probe on extracted features.
- The NLP workload uses a frozen DistilBERT encoder with a logistic-regression linear probe.
- This keeps the training recipe controlled and makes the benchmark focus on inference-time edge trade-offs rather than on full fine-tuning budgets.

## Demo snapshot

![Composite Scores](docs/graphics/composite_scores.png)

![Family Tradeoffs](docs/graphics/family_tradeoffs.png)

![Accuracy-Latency Tradeoff](outputs/demo/accuracy_latency_tradeoff.png)

![Energy Tradeoff](outputs/demo/energy_tradeoff.png)

### Headline findings from the generated benchmark

- `XGBoost` was the strongest edge-ready tabular model with `0.982` AUROC, `0.136 ms` latency, and an energy proxy of `0.067`.
- `MobileNetV3` was the best compact vision trade-off, reaching `0.860` accuracy with `18.829 ms` latency and much lower cost than `ConvNeXt-Tiny`.
- `ConvNeXt-Tiny` delivered the best vision accuracy at `0.940`, but with the highest vision latency (`84.127 ms`) and a much larger memory footprint.
- `DistilBERT Encoder` produced the strongest text quality score (`0.956` composite) but was the most expensive overall model family on memory and energy proxy.
- The Pareto front from the demo run contained `Logistic Regression`, `XGBoost`, and `ConvNeXt-Tiny`, which is a useful reminder that "best" changes depending on whether speed or predictive quality matters more.

## Key tables

### Top-level benchmark table

| Model | Dataset | Accuracy | F1 | AUROC | Latency (ms) | Memory (MB) | Model size (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| XGBoost | Synthetic Churn | 0.928 | 0.904 | 0.982 | 0.136 | 492.401 | 0.402 |
| MobileNetV3 | CIFAR-10 Subset | 0.860 | 0.860 | 0.987 | 18.829 | 1429.852 | 16.911 |
| EfficientNet-B0 | CIFAR-10 Subset | 0.890 | 0.891 | 0.993 | 31.252 | 1828.135 | 16.133 |
| ConvNeXt-Tiny | CIFAR-10 Subset | 0.940 | 0.941 | 0.998 | 84.127 | 2362.016 | 111.343 |
| DistilBERT Encoder | 20 Newsgroups Binary | 0.938 | 0.939 | 0.991 | 84.153 | 2598.232 | 265.459 |

## Confusion matrices and failure analysis

### Tabular benchmark

![XGBoost Confusion Matrix](outputs/demo/tabular/xgboost_confusion.png)

### Vision benchmark

![MobileNetV3 Confusion Matrix](outputs/demo/vision/mobilenetv3_confusion.png)

### Text benchmark

![DistilBERT Confusion Matrix](outputs/demo/text/distilbert_confusion.png)

The suite also exports a failure-case table with the hardest mistakes for each model so the report can go beyond averages and show where each architecture breaks down.

## Pareto front

The benchmark writes a Pareto front table to [outputs/demo/pareto_front.csv](outputs/demo/pareto_front.csv) and includes it in the paper-style report. In the current demo run:

- `Logistic Regression` is the extreme low-latency baseline.
- `XGBoost` dominates the rest of the tabular models on quality without giving up edge efficiency.
- `ConvNeXt-Tiny` becomes a Pareto point only because it pushes vision accuracy far enough to justify its cost.

## Project structure

| Path | Purpose |
| --- | --- |
| `src/edge_ai_benchmark/datasets.py` | dataset loading and subset preparation |
| `src/edge_ai_benchmark/models.py` | model registry and feature-extractor setup |
| `src/edge_ai_benchmark/pipeline.py` | end-to-end benchmark orchestration |
| `src/edge_ai_benchmark/reporting.py` | plots, CSVs, Markdown, and HTML report generation |
| `src/edge_ai_benchmark/cli.py` | CLI entrypoint |
| `configs/demo-benchmark.yaml` | reproducible demo config |
| `outputs/demo/` | generated benchmark tables, plots, reports, and confusion matrices |

## CLI usage

```bash
edge-ai-benchmark run-demo configs/demo-benchmark.yaml
```

## Local setup

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m edge_ai_benchmark.cli run-demo configs\demo-benchmark.yaml
```

## Testing

```powershell
$env:PYTHONPATH='src'
.venv\Scripts\python.exe -m pytest
```

## Docker

```powershell
docker build -t edge-ai-benchmark-suite .
docker run --rm edge-ai-benchmark-suite
```

## Demo outputs in this repo

- Benchmark CSV: [outputs/demo/benchmark_results.csv](outputs/demo/benchmark_results.csv)
- Pareto front CSV: [outputs/demo/pareto_front.csv](outputs/demo/pareto_front.csv)
- Failure case CSV: [outputs/demo/failure_cases.csv](outputs/demo/failure_cases.csv)
- Markdown report: [outputs/demo/suite_report.md](outputs/demo/suite_report.md)
- HTML report: [outputs/demo/suite_report.html](outputs/demo/suite_report.html)

## Resume-ready framing

**Edge AI Benchmark Suite for Accuracy-Efficiency Trade-offs**  
Built a systems-style benchmark harness that compares classical ML, pretrained vision backbones, and a lightweight transformer encoder across accuracy, latency, throughput, memory, model size, parameter count, and energy proxy, then exports Pareto plots, confusion matrices, failure analysis, and paper-style reports.

## Limitations

- Timing, memory, and energy-proxy values are environment-specific and must be remeasured on a target device.
- The energy value is a proxy, not direct power instrumentation.
- Included workloads are compact demonstrations and do not cover every mobile or edge runtime.
- Model and dataset licenses remain separate from the source-code license.

## License

Released under the [MIT License](LICENSE).
