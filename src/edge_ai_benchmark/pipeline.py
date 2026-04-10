from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from transformers import BatchEncoding

from edge_ai_benchmark.benchmark import benchmark_predictor
from edge_ai_benchmark.config import SuiteConfig, load_config
from edge_ai_benchmark.datasets import TextDataset, VisionDataset, load_tabular_dataset, load_text_dataset, load_vision_dataset
from edge_ai_benchmark.models import (
    TextEncoder,
    VisionBackbone,
    build_tabular_models,
    build_text_encoder,
    build_vision_backbones,
    classical_model_params,
    linear_probe_model,
    object_size_mb,
)
from edge_ai_benchmark.reporting import write_suite_outputs
from edge_ai_benchmark.types import BenchmarkRecord, FailureCase, SuiteRun, utc_now_iso
from edge_ai_benchmark.utils import ensure_dir, set_seed


@dataclass
class PipelineResult:
    run: SuiteRun
    artifacts: dict[str, str]


def run_suite(config_path: str | Path) -> PipelineResult:
    config = load_config(config_path)
    set_seed(config.random_seed)
    output_dir = ensure_dir(config.output_dir)
    records: list[BenchmarkRecord] = []
    failures: list[FailureCase] = []

    if config.tabular.enabled:
        tabular_records, tabular_failures = run_tabular_benchmarks(config, output_dir / "tabular")
        records.extend(tabular_records)
        failures.extend(tabular_failures)

    if config.vision.enabled:
        vision_records, vision_failures = run_vision_benchmarks(config, output_dir / "vision")
        records.extend(vision_records)
        failures.extend(vision_failures)

    if config.text.enabled:
        text_records, text_failures = run_text_benchmarks(config, output_dir / "text")
        records.extend(text_records)
        failures.extend(text_failures)

    run = SuiteRun(title=config.report_title, generated_at=utc_now_iso(), records=records, failure_cases=failures)
    artifacts = write_suite_outputs(run, output_dir)
    run.artifacts.update(artifacts)
    return PipelineResult(run=run, artifacts=artifacts)


def _binary_metrics(y_true, probabilities) -> tuple[float, float, float]:
    predicted = (probabilities >= 0.5).astype(int)
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted)),
        float(roc_auc_score(y_true, probabilities)),
    )


def _multiclass_metrics(y_true, probabilities) -> tuple[float, float, float]:
    predicted = probabilities.argmax(axis=1)
    auroc = roc_auc_score(y_true, probabilities, multi_class="ovr")
    return (
        float(accuracy_score(y_true, predicted)),
        float(f1_score(y_true, predicted, average="macro")),
        float(auroc),
    )


def run_tabular_benchmarks(config: SuiteConfig, output_dir: Path) -> tuple[list[BenchmarkRecord], list[FailureCase]]:
    dataset = load_tabular_dataset(config)
    records: list[BenchmarkRecord] = []
    failures: list[FailureCase] = []
    ensure_dir(output_dir)
    for model_name, family, model in build_tabular_models(config.random_seed):
        model.fit(dataset.X_train, dataset.y_train)
        probabilities = model.predict_proba(dataset.X_test)[:, 1]
        accuracy, f1, auroc = _binary_metrics(dataset.y_test, probabilities)
        sample_batches = [
            [dataset.X_test.iloc[index].to_dict() for index in range(start, min(start + config.benchmark.batch_size, len(dataset.X_test)))]
            for start in range(0, min(len(dataset.X_test), config.benchmark.batch_size * 3), config.benchmark.batch_size)
        ]

        def predict_fn(batch: list[dict]) -> np.ndarray:
            return model.predict_proba(pd.DataFrame(batch))[:, 1]

        latency_ms, throughput, memory_mb = benchmark_predictor(
            predict_fn=predict_fn,
            sample_batches=sample_batches,
            repeats=config.benchmark.repeats,
            warmup=config.benchmark.warmup,
        )
        records.append(
            BenchmarkRecord(
                dataset="Synthetic Churn",
                modality="tabular",
                model_name=model_name,
                family=family,
                primary_metric="auroc",
                accuracy=round(accuracy, 4),
                f1=round(f1, 4),
                auroc=round(auroc, 4),
                latency_ms=round(latency_ms, 4),
                throughput_samples_s=round(throughput, 3),
                memory_mb=round(memory_mb, 3),
                model_size_mb=object_size_mb(model),
                params_m=classical_model_params(model),
                flops_g=None,
                energy_proxy=round(latency_ms * memory_mb / 1000.0, 4),
            )
        )
        _save_confusion(
            dataset.y_test,
            (probabilities >= 0.5).astype(int),
            output_dir / f"{model_name.lower().replace(' ', '_')}_confusion.png",
            labels=["stay", "churn"],
            title=f"Synthetic Churn - {model_name}",
        )
        failures.extend(_tabular_failures(dataset.X_test, dataset.y_test, probabilities, model_name))
    return records, failures


def _tabular_failures(features: pd.DataFrame, y_true: np.ndarray, probabilities: np.ndarray, model_name: str) -> list[FailureCase]:
    predicted = (probabilities >= 0.5).astype(int)
    mismatches = np.where(predicted != y_true)[0][:6]
    cases: list[FailureCase] = []
    for idx in mismatches:
        row = features.iloc[idx]
        context = ", ".join(f"{column}={round(float(row[column]), 2)}" for column in features.columns[:4])
        cases.append(
            FailureCase(
                dataset="Synthetic Churn",
                model_name=model_name,
                sample_id=f"tabular-{idx}",
                actual=str(int(y_true[idx])),
                predicted=str(int(predicted[idx])),
                confidence=float(probabilities[idx]),
                context=context,
            )
        )
    return cases


def run_vision_benchmarks(config: SuiteConfig, output_dir: Path) -> tuple[list[BenchmarkRecord], list[FailureCase]]:
    dataset = load_vision_dataset(config)
    records: list[BenchmarkRecord] = []
    failures: list[FailureCase] = []
    ensure_dir(output_dir)
    for backbone in build_vision_backbones(config.vision.image_size):
        train_features = _extract_vision_features(backbone, dataset.train_images, config.vision.batch_size)
        test_features = _extract_vision_features(backbone, dataset.test_images, config.vision.batch_size)
        head = linear_probe_model(config.random_seed)
        head.fit(train_features, dataset.train_labels)
        probabilities = head.predict_proba(test_features)
        accuracy, f1, auroc = _multiclass_metrics(dataset.test_labels, probabilities)
        sample_batches = [
            dataset.test_images[start : min(start + config.benchmark.batch_size, len(dataset.test_images))]
            for start in range(0, min(len(dataset.test_images), config.benchmark.batch_size * 3), config.benchmark.batch_size)
        ]

        def predict_fn(batch: list) -> np.ndarray:
            features = _extract_vision_features(backbone, batch, config.vision.batch_size)
            return head.predict_proba(features)

        latency_ms, throughput, memory_mb = benchmark_predictor(
            predict_fn=predict_fn,
            sample_batches=sample_batches,
            repeats=config.benchmark.repeats,
            warmup=config.benchmark.warmup,
        )
        records.append(
            BenchmarkRecord(
                dataset="CIFAR-10 Subset",
                modality="vision",
                model_name=backbone.name,
                family=backbone.family,
                primary_metric="accuracy",
                accuracy=round(accuracy, 4),
                f1=round(f1, 4),
                auroc=round(auroc, 4),
                latency_ms=round(latency_ms, 4),
                throughput_samples_s=round(throughput, 3),
                memory_mb=round(memory_mb, 3),
                model_size_mb=round(backbone.model_size_mb + object_size_mb(head), 3),
                params_m=backbone.params_m,
                flops_g=backbone.flops_g,
                energy_proxy=round(latency_ms * memory_mb / 1000.0, 4),
                notes="Frozen pretrained backbone with logistic regression probe.",
            )
        )
        predicted = probabilities.argmax(axis=1)
        _save_confusion(
            dataset.test_labels,
            predicted,
            output_dir / f"{backbone.name.lower().replace('-', '_').replace(' ', '_')}_confusion.png",
            labels=dataset.class_names,
            title=f"CIFAR-10 Subset - {backbone.name}",
            size=(8, 7),
        )
        failures.extend(_vision_failures(dataset, probabilities, backbone.name))
    return records, failures


def _extract_vision_features(backbone: VisionBackbone, images: list, batch_size: int) -> np.ndarray:
    tensors = [backbone.transform(image) for image in images]
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start : start + batch_size])
            rows.append(backbone.model(batch).cpu().numpy())
    return np.vstack(rows)


def _vision_failures(dataset: VisionDataset, probabilities: np.ndarray, model_name: str) -> list[FailureCase]:
    predicted = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    mismatches = np.where(predicted != dataset.test_labels)[0]
    hardest = sorted(mismatches, key=lambda idx: confidences[idx], reverse=True)[:8]
    return [
        FailureCase(
            dataset="CIFAR-10 Subset",
            model_name=model_name,
            sample_id=f"cifar-{idx}",
            actual=dataset.class_names[int(dataset.test_labels[idx])],
            predicted=dataset.class_names[int(predicted[idx])],
            confidence=float(confidences[idx]),
            context=f"High-confidence confusion on CIFAR sample index {idx}",
        )
        for idx in hardest
    ]


def run_text_benchmarks(config: SuiteConfig, output_dir: Path) -> tuple[list[BenchmarkRecord], list[FailureCase]]:
    dataset = load_text_dataset(config)
    encoder = build_text_encoder()
    ensure_dir(output_dir)
    train_embeddings = _encode_texts(encoder, dataset.train_texts, config.vision.batch_size, config.text.max_length)
    test_embeddings = _encode_texts(encoder, dataset.test_texts, config.vision.batch_size, config.text.max_length)
    head = linear_probe_model(config.random_seed)
    head.fit(train_embeddings, dataset.y_train)
    probabilities = head.predict_proba(test_embeddings)[:, 1]
    accuracy, f1, auroc = _binary_metrics(dataset.y_test, probabilities)
    sample_batches = [
        dataset.test_texts[start : min(start + config.benchmark.batch_size, len(dataset.test_texts))]
        for start in range(0, min(len(dataset.test_texts), config.benchmark.batch_size * 3), config.benchmark.batch_size)
    ]

    def predict_fn(batch: list[str]) -> np.ndarray:
        embeddings = _encode_texts(encoder, batch, config.vision.batch_size, config.text.max_length)
        return head.predict_proba(embeddings)[:, 1]

    latency_ms, throughput, memory_mb = benchmark_predictor(
        predict_fn=predict_fn,
        sample_batches=sample_batches,
        repeats=config.benchmark.repeats,
        warmup=config.benchmark.warmup,
    )
    record = BenchmarkRecord(
        dataset="20 Newsgroups Binary",
        modality="text",
        model_name=encoder.name,
        family=encoder.family,
        primary_metric="auroc",
        accuracy=round(accuracy, 4),
        f1=round(f1, 4),
        auroc=round(auroc, 4),
        latency_ms=round(latency_ms, 4),
        throughput_samples_s=round(throughput, 3),
        memory_mb=round(memory_mb, 3),
        model_size_mb=round(encoder.model_size_mb + object_size_mb(head), 3),
        params_m=encoder.params_m,
        flops_g=encoder.flops_g,
        energy_proxy=round(latency_ms * memory_mb / 1000.0, 4),
        notes="Frozen encoder with logistic regression head.",
    )
    _save_confusion(
        dataset.y_test,
        (probabilities >= 0.5).astype(int),
        output_dir / "distilbert_confusion.png",
        labels=dataset.target_names,
        title="20 Newsgroups Binary - DistilBERT",
    )
    failures = _text_failures(dataset, probabilities, encoder.name)
    return [record], failures


def _encode_texts(encoder: TextEncoder, texts: list[str], batch_size: int, max_length: int) -> np.ndarray:
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start : start + batch_size]
            tokens: BatchEncoding = encoder.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            outputs = encoder.model(**tokens)
            rows.append(outputs.last_hidden_state[:, 0, :].cpu().numpy())
    return np.vstack(rows)


def _text_failures(dataset: TextDataset, probabilities: np.ndarray, model_name: str) -> list[FailureCase]:
    predicted = (probabilities >= 0.5).astype(int)
    mismatches = np.where(predicted != dataset.y_test)[0][:8]
    cases: list[FailureCase] = []
    for idx in mismatches:
        cases.append(
            FailureCase(
                dataset="20 Newsgroups Binary",
                model_name=model_name,
                sample_id=f"text-{idx}",
                actual=dataset.target_names[int(dataset.y_test[idx])],
                predicted=dataset.target_names[int(predicted[idx])],
                confidence=float(probabilities[idx]),
                context=dataset.test_texts[idx][:180].replace("\n", " "),
            )
        )
    return cases


def _save_confusion(y_true, y_pred, output_path: Path, labels: list[str], title: str, size: tuple[int, int] = (6, 5)) -> None:
    matrix = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=size)
    ax = sns.heatmap(matrix, annot=True, fmt=".0f", cmap="YlOrRd", xticklabels=labels, yticklabels=labels)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
