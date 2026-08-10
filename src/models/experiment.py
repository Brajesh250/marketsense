"""The core experiment: does news sentiment add anything to market features?

Two feature groups are trained on **identical rows**, with an identical
chronological split and identical hyper-parameters:

``market``
    price, momentum, volatility, volume and broad-market context only.

``market + sentiment``
    the same columns plus the daily news aggregates.

Because the only difference between the two is the sentiment block, the change
in ROC-AUC is attributable to the news layer. A paired bootstrap over the test
rows says whether that change is distinguishable from noise.

A third group, ``sentiment`` alone, is trained as a diagnostic: if sentiment on
its own scores at chance, then any gain in the combined model is interaction
rather than standalone signal.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from src.evaluation.metrics import (
    ClassificationMetrics,
    bootstrap_auc_difference,
    compute_metrics,
    confusion,
    majority_class_baseline,
)
from src.features.dataset import ModellingDataset
from src.models.registry import ModelSpec, available_models
from src.models.splits import DateSplit, assert_no_overlap, split_by_date
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "market_only": ("market",),
    "market_plus_sentiment": ("market", "sentiment"),
    "sentiment_only": ("sentiment",),
}
GROUP_LABELS: dict[str, str] = {
    "market_only": "Market features only",
    "market_plus_sentiment": "Market + news sentiment",
    "sentiment_only": "News sentiment only",
}


@dataclass
class GroupModelResult:
    """One (feature group, model) combination, fitted and scored."""

    group: str
    model_key: str
    model_name: str
    pipeline: Pipeline
    feature_names: list[str]
    validation_metrics: ClassificationMetrics
    test_metrics: ClassificationMetrics
    test_probabilities: pd.Series
    test_predictions: pd.Series
    confusion_matrix: np.ndarray
    fit_seconds: float

    def as_row(self) -> dict[str, Any]:
        """Flatten the headline numbers into one record."""
        return {
            "feature_group": GROUP_LABELS.get(self.group, self.group),
            "group_key": self.group,
            "model": self.model_name,
            "model_key": self.model_key,
            "n_features": len(self.feature_names),
            "val_roc_auc": self.validation_metrics.roc_auc,
            "test_accuracy": self.test_metrics.accuracy,
            "test_precision": self.test_metrics.precision,
            "test_recall": self.test_metrics.recall,
            "test_f1": self.test_metrics.f1,
            "test_roc_auc": self.test_metrics.roc_auc,
        }


@dataclass
class ExperimentResult:
    """Everything produced by one end-to-end experiment run."""

    dataset_rows: int
    n_tickers: int
    horizon: int
    split: DateSplit
    results: dict[str, dict[str, GroupModelResult]]
    baseline: ClassificationMetrics
    comparisons: dict[str, dict[str, float]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        """Return a tidy comparison table sorted by test ROC-AUC."""
        rows = [
            result.as_row()
            for group in self.results.values()
            for result in group.values()
        ]
        rows.append(
            {
                "feature_group": "Baseline",
                "group_key": "baseline",
                "model": "Majority class",
                "model_key": "baseline_majority",
                "n_features": 0,
                "val_roc_auc": None,
                "test_accuracy": self.baseline.accuracy,
                "test_precision": self.baseline.precision,
                "test_recall": self.baseline.recall,
                "test_f1": self.baseline.f1,
                "test_roc_auc": None,
            }
        )
        return pd.DataFrame(rows).sort_values(
            "test_roc_auc", ascending=False, na_position="last"
        ).reset_index(drop=True)

    def best_in_group(self, group: str) -> GroupModelResult:
        """Return the strongest model within one feature group by test ROC-AUC."""
        candidates = self.results[group]
        return max(
            candidates.values(),
            key=lambda r: (r.test_metrics.roc_auc or 0.0, r.test_metrics.accuracy),
        )


def _predict_proba(pipeline: Pipeline, features: pd.DataFrame) -> np.ndarray:
    """Return P(class = 1), tolerating estimators without ``predict_proba``."""
    if hasattr(pipeline, "predict_proba"):
        return pipeline.predict_proba(features)[:, 1]
    scores = pipeline.decision_function(features)
    return 1.0 / (1.0 + np.exp(-scores))


def train_group_model(
    spec: ModelSpec, split: DateSplit, group: str, feature_names: list[str]
) -> GroupModelResult:
    """Fit one model on one feature group and score it."""
    started = time.perf_counter()

    pipeline = spec.factory()
    pipeline.fit(split.X_train, split.y_train)
    valid_proba = _predict_proba(pipeline, split.X_valid)
    valid_metrics = compute_metrics(
        split.y_valid, (valid_proba >= 0.5).astype(int), valid_proba
    )

    X_fit, y_fit = split.train_plus_validation
    final_pipeline = clone(pipeline)
    final_pipeline.fit(X_fit, y_fit)

    test_proba = _predict_proba(final_pipeline, split.X_test)
    test_pred = (test_proba >= 0.5).astype(int)
    test_metrics = compute_metrics(split.y_test, test_pred, test_proba)
    elapsed = time.perf_counter() - started

    logger.info(
        "%-22s | %-24s test AUC=%s acc=%.4f (%.1fs)",
        GROUP_LABELS.get(group, group),
        spec.display_name,
        f"{test_metrics.roc_auc:.4f}" if test_metrics.roc_auc else "n/a",
        test_metrics.accuracy,
        elapsed,
    )

    return GroupModelResult(
        group=group,
        model_key=spec.key,
        model_name=spec.display_name,
        pipeline=final_pipeline,
        feature_names=feature_names,
        validation_metrics=valid_metrics,
        test_metrics=test_metrics,
        test_probabilities=pd.Series(test_proba, index=split.X_test.index, name="p_up"),
        test_predictions=pd.Series(test_pred, index=split.X_test.index, name="prediction"),
        confusion_matrix=confusion(split.y_test, test_pred),
        fit_seconds=elapsed,
    )


def run_experiment(
    dataset: ModellingDataset,
    model_keys: list[str] | None = None,
    groups: tuple[str, ...] = ("market_only", "market_plus_sentiment", "sentiment_only"),
    n_bootstrap: int = 2000,
) -> ExperimentResult:
    """Run the full market-only versus market-plus-sentiment comparison.

    Args:
        dataset: The joined modelling panel.
        model_keys: Subset of registry keys; defaults to every available model.
        groups: Which feature groups to train.
        n_bootstrap: Resamples for the paired ROC-AUC confidence interval.

    Returns:
        A populated :class:`ExperimentResult`.

    Raises:
        RuntimeError: If nothing trained successfully.
    """
    specs = available_models()
    keys = model_keys or list(specs)
    warnings: list[str] = []

    # The split is computed once, on the full feature frame, and reused for every
    # group so all models see identical rows in identical partitions.
    reference_split = split_by_date(
        dataset.features(("market", "sentiment")), dataset.target, dataset.dates
    )
    assert_no_overlap(reference_split)
    logger.info("Split: %s | periods %s", reference_split.sizes, reference_split.bounds)

    results: dict[str, dict[str, GroupModelResult]] = {}
    for group in groups:
        feature_groups = FEATURE_GROUPS[group]
        features = dataset.features(feature_groups)
        split = split_by_date(features, dataset.target, dataset.dates)
        assert_no_overlap(split)

        group_results: dict[str, GroupModelResult] = {}
        for key in keys:
            if key not in specs:
                warnings.append(f"model '{key}' unavailable in this environment")
                continue
            try:
                group_results[key] = train_group_model(
                    specs[key], split, group, list(features.columns)
                )
            except Exception as exc:  # noqa: BLE001 - one failure must not stop the run
                logger.exception("Training failed for %s / %s", group, key)
                warnings.append(f"{group}/{key} failed: {exc}")
        if group_results:
            results[group] = group_results

    if not results:
        raise RuntimeError("No model trained successfully.")

    baseline = majority_class_baseline(reference_split.y_train, reference_split.y_test)

    comparisons: dict[str, dict[str, float]] = {}
    if "market_only" in results and "market_plus_sentiment" in results:
        y_true = reference_split.y_test.to_numpy()
        for key in results["market_plus_sentiment"]:
            if key not in results["market_only"]:
                continue
            enriched = results["market_plus_sentiment"][key]
            control = results["market_only"][key]
            comparisons[key] = bootstrap_auc_difference(
                y_true,
                enriched.test_probabilities.to_numpy(),
                control.test_probabilities.to_numpy(),
                n_resamples=n_bootstrap,
            )
            comparisons[key]["model_name"] = enriched.model_name
            comparisons[key]["market_only_auc"] = control.test_metrics.roc_auc
            comparisons[key]["market_plus_sentiment_auc"] = enriched.test_metrics.roc_auc

    return ExperimentResult(
        dataset_rows=len(dataset),
        n_tickers=int(dataset.frame["ticker"].nunique()),
        horizon=dataset.horizon,
        split=reference_split,
        results=results,
        baseline=baseline,
        comparisons=comparisons,
        warnings=warnings,
    )
