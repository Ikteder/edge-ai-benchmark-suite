from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_20newsgroups, make_classification
from sklearn.model_selection import train_test_split
from torchvision.datasets import CIFAR10

from edge_ai_benchmark.config import SuiteConfig
from edge_ai_benchmark.utils import ensure_dir, stable_id


@dataclass
class TabularDataset:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]


@dataclass
class VisionDataset:
    train_images: list
    train_labels: np.ndarray
    test_images: list
    test_labels: np.ndarray
    class_names: list[str]


@dataclass
class TextDataset:
    train_texts: list[str]
    test_texts: list[str]
    y_train: np.ndarray
    y_test: np.ndarray
    target_names: list[str]


def load_tabular_dataset(config: SuiteConfig) -> TabularDataset:
    total_samples = config.tabular.train_samples + config.tabular.test_samples
    X, y = make_classification(
        n_samples=total_samples,
        n_features=12,
        n_informative=8,
        n_redundant=2,
        weights=[0.62, 0.38],
        class_sep=config.tabular.class_sep,
        random_state=config.random_seed,
    )
    feature_names = [
        "tenure_months",
        "monthly_charges",
        "support_tickets",
        "contract_score",
        "engagement_index",
        "payment_consistency",
        "usage_growth",
        "nps_signal",
        "discount_exposure",
        "service_mix",
        "interaction_gap",
        "retention_risk",
    ]
    frame = pd.DataFrame(X, columns=feature_names)
    frame["monthly_charges"] = frame["monthly_charges"] * 24 + 78
    frame["support_tickets"] = np.abs(frame["support_tickets"] * 1.8 + 3)
    frame["tenure_months"] = np.abs(frame["tenure_months"] * 10 + 24)
    X_train, X_test, y_train, y_test = train_test_split(
        frame,
        y,
        test_size=config.tabular.test_samples,
        random_state=config.random_seed,
        stratify=y,
    )
    return TabularDataset(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, feature_names=feature_names)


def load_vision_dataset(config: SuiteConfig) -> VisionDataset:
    data_root = ensure_dir(Path("data") / "cifar10")
    train_set = CIFAR10(root=data_root, train=True, download=True)
    test_set = CIFAR10(root=data_root, train=False, download=True)
    train_images, train_labels = _balanced_subset(train_set, config.vision.train_limit, config.random_seed)
    test_images, test_labels = _balanced_subset(test_set, config.vision.test_limit, config.random_seed + 1)
    return VisionDataset(
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        class_names=train_set.classes,
    )


def _balanced_subset(dataset, limit: int, seed: int) -> tuple[list, np.ndarray]:
    rng = np.random.default_rng(seed)
    targets = np.asarray(dataset.targets)
    classes = np.unique(targets)
    per_class = max(limit // len(classes), 1)
    selected_indices: list[int] = []
    for class_id in classes:
        class_indices = np.where(targets == class_id)[0]
        chosen = rng.choice(class_indices, size=min(per_class, len(class_indices)), replace=False)
        selected_indices.extend(chosen.tolist())
    selected_indices = sorted(selected_indices[:limit])
    images = [dataset[idx][0] for idx in selected_indices]
    labels = targets[selected_indices]
    return images, labels


def load_text_dataset(config: SuiteConfig) -> TextDataset:
    categories = ["sci.space", "rec.sport.baseball"]
    train = fetch_20newsgroups(subset="train", categories=categories, remove=("headers", "footers", "quotes"))
    test = fetch_20newsgroups(subset="test", categories=categories, remove=("headers", "footers", "quotes"))
    train_texts, y_train = _subset_text(train.data, train.target, config.text.train_limit, config.random_seed)
    test_texts, y_test = _subset_text(test.data, test.target, config.text.test_limit, config.random_seed + 1)
    return TextDataset(
        train_texts=train_texts,
        test_texts=test_texts,
        y_train=y_train,
        y_test=y_test,
        target_names=train.target_names,
    )


def _subset_text(texts: list[str], labels, limit: int, seed: int) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    labels_array = np.asarray(labels)
    classes = np.unique(labels_array)
    per_class = max(limit // len(classes), 1)
    selected_indices: list[int] = []
    for class_id in classes:
        class_indices = np.where(labels_array == class_id)[0]
        chosen = rng.choice(class_indices, size=min(per_class, len(class_indices)), replace=False)
        selected_indices.extend(chosen.tolist())
    selected_indices = sorted(selected_indices[:limit])
    cleaned_texts = []
    for idx in selected_indices:
        text = " ".join(texts[idx].split())
        cleaned_texts.append(text[:1200] if text else f"empty sample {stable_id('txt', [idx])}")
    return cleaned_texts, labels_array[selected_indices]
