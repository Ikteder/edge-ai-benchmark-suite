from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from typing import Callable

import timm
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from thop import profile
from transformers import AutoModel, AutoTokenizer
from xgboost import XGBClassifier


@dataclass
class VisionBackbone:
    name: str
    family: str
    model: torch.nn.Module
    transform: Callable
    params_m: float
    flops_g: float | None
    model_size_mb: float


@dataclass
class TextEncoder:
    name: str
    family: str
    tokenizer: AutoTokenizer
    model: torch.nn.Module
    params_m: float
    model_size_mb: float
    flops_g: float | None = None


def build_tabular_models(random_seed: int) -> list[tuple[str, str, object]]:
    return [
        (
            "Logistic Regression",
            "classical_ml",
            Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000, random_state=random_seed))]),
        ),
        (
            "Random Forest",
            "classical_ml",
            RandomForestClassifier(n_estimators=260, max_depth=10, random_state=random_seed, n_jobs=-1),
        ),
        (
            "XGBoost",
            "classical_ml",
            XGBClassifier(
                n_estimators=220,
                max_depth=5,
                learning_rate=0.06,
                subsample=0.9,
                colsample_bytree=0.85,
                eval_metric="logloss",
                random_state=random_seed,
                n_jobs=4,
            ),
        ),
    ]


def build_vision_backbones(image_size: int) -> list[VisionBackbone]:
    specs = [
        ("resnet18", "vision_backbone", "ResNet18"),
        ("mobilenetv3_large_100", "vision_backbone", "MobileNetV3"),
        ("efficientnet_b0", "vision_backbone", "EfficientNet-B0"),
        ("convnext_tiny", "vision_backbone", "ConvNeXt-Tiny"),
    ]
    backbones: list[VisionBackbone] = []
    for timm_name, family, label in specs:
        model = timm.create_model(timm_name, pretrained=True, num_classes=0, global_pool="avg")
        model.eval()
        params_m = round(sum(parameter.numel() for parameter in model.parameters()) / 1_000_000, 3)
        model_size_mb = round(sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()) / 1_000_000, 3)
        try:
            sample = torch.randn(1, 3, image_size, image_size)
            flops, _ = profile(model, inputs=(sample,), verbose=False)
            flops_g = round(flops / 1_000_000_000, 3)
        except Exception:
            flops_g = None
        transform = timm.data.create_transform(**timm.data.resolve_model_data_config(model), is_training=False)
        backbones.append(
            VisionBackbone(
                name=label,
                family=family,
                model=model,
                transform=transform,
                params_m=params_m,
                flops_g=flops_g,
                model_size_mb=model_size_mb,
            )
        )
    return backbones


def build_text_encoder() -> TextEncoder:
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    params_m = round(sum(parameter.numel() for parameter in model.parameters()) / 1_000_000, 3)
    model_size_mb = round(sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()) / 1_000_000, 3)
    return TextEncoder(
        name="DistilBERT Encoder",
        family="lightweight_transformer",
        tokenizer=tokenizer,
        model=model,
        params_m=params_m,
        model_size_mb=model_size_mb,
    )


def linear_probe_model(random_seed: int) -> LogisticRegression:
    return LogisticRegression(max_iter=1600, random_state=random_seed)


def classical_model_params(model: object) -> float:
    if isinstance(model, Pipeline):
        return classical_model_params(model.named_steps["model"])
    if isinstance(model, LogisticRegression):
        coef_count = model.coef_.size + model.intercept_.size
        return round(coef_count / 1_000_000, 6)
    if isinstance(model, RandomForestClassifier):
        node_count = sum(estimator.tree_.node_count for estimator in model.estimators_)
        return round(node_count / 1_000_000, 6)
    if isinstance(model, XGBClassifier):
        tree_frame = model.get_booster().trees_to_dataframe()
        return round(len(tree_frame) / 1_000_000, 6)
    return math.nan


def object_size_mb(model: object) -> float:
    return round(len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)) / 1_000_000, 3)
