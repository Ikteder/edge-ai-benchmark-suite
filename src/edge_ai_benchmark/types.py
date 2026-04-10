from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class BenchmarkRecord:
    dataset: str
    modality: str
    model_name: str
    family: str
    primary_metric: str
    accuracy: float
    f1: float
    auroc: float
    latency_ms: float
    throughput_samples_s: float
    memory_mb: float
    model_size_mb: float
    params_m: float
    flops_g: float | None
    energy_proxy: float
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FailureCase:
    dataset: str
    model_name: str
    sample_id: str
    actual: str
    predicted: str
    confidence: float
    context: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SuiteRun:
    title: str
    generated_at: str
    records: list[BenchmarkRecord]
    failure_cases: list[FailureCase] = field(default_factory=list)
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "generated_at": self.generated_at,
            "records": [record.to_dict() for record in self.records],
            "failure_cases": [case.to_dict() for case in self.failure_cases],
            "artifacts": self.artifacts,
        }

