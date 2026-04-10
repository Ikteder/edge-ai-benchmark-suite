from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel


class TabularConfig(BaseModel):
    enabled: bool = True
    train_samples: int = 1400
    test_samples: int = 500
    class_sep: float = 1.2


class VisionConfig(BaseModel):
    enabled: bool = True
    train_limit: int = 1200
    test_limit: int = 300
    batch_size: int = 32
    image_size: int = 224


class TextConfig(BaseModel):
    enabled: bool = True
    train_limit: int = 1200
    test_limit: int = 400
    max_length: int = 128


class BenchmarkConfig(BaseModel):
    repeats: int = 12
    warmup: int = 2
    batch_size: int = 16


class SuiteConfig(BaseModel):
    report_title: str
    output_dir: Path
    random_seed: int = 42
    tabular: TabularConfig = TabularConfig()
    vision: VisionConfig = VisionConfig()
    text: TextConfig = TextConfig()
    benchmark: BenchmarkConfig = BenchmarkConfig()


def load_config(path: str | Path) -> SuiteConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return SuiteConfig.model_validate(raw)

