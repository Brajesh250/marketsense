"""Classification metrics, baselines, and a significance test for the experiment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Standard binary-classification scorecard."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    support: int
    positive_rate: float
    predicted_positive_rate: float

    def as_dict(self) -> dict[str, Any]:
        """Return the scorecard as a plain dictionary."""
        return asdict(self)


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    y_proba: pd.Series | np.ndarray | None = None,
) -> ClassificationMetrics:
    """Compute accuracy, precision, recall, F1 and ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)

    auc: float | None = None
    if y_proba is not None and len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, np.asarray(y_proba, dtype=float)))

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=auc,
        support=int(len(y_true)),
        positive_rate=float(y_true.mean()),
        predicted_positive_rate=float(y_pred.mean()),
    )


def confusion(y_true, y_pred) -> np.ndarray:
    """Return the 2x2 confusion matrix with a fixed [0, 1] label order."""
    return confusion_matrix(
        np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int), labels=[0, 1]
    )


def roc_points(y_true, y_proba) -> tuple[np.ndarray, np.ndarray]:
    """Return false-positive and true-positive rates for an ROC curve."""
    fpr, tpr, _ = roc_curve(np.asarray(y_true).astype(int), np.asarray(y_proba, dtype=float))
    return fpr, tpr


def majority_class_baseline(y_train: pd.Series, y_test: pd.Series) -> ClassificationMetrics:
    """Always predict the class that dominated the training window."""
    majority = int(pd.Series(y_train).mode().iloc[0])
    return compute_metrics(y_test, np.full(len(y_test), majority, dtype=int))


def bootstrap_auc_difference(
    y_true: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    n_resamples: int = 2000,
    random_state: int = 42,
) -> dict[str, float]:
    """Bootstrap the ROC-AUC difference between two models on the same rows.

    Both models are scored on identical observations, so resampling the *rows*
    (rather than each model independently) preserves the pairing and gives a
    confidence interval for the difference itself. This is what turns "0.53 versus
    0.52" into a statement about whether the gap is distinguishable from noise.

    Args:
        y_true: Shared ground-truth labels.
        proba_a: Predicted probabilities from model A (the enriched model).
        proba_b: Predicted probabilities from model B (the control).
        n_resamples: Number of bootstrap resamples.
        random_state: Seed, so the interval is reproducible.

    Returns:
        Observed difference, percentile confidence bounds, and the share of
        resamples in which A scored above B.
    """
    y_true = np.asarray(y_true).astype(int)
    proba_a = np.asarray(proba_a, dtype=float)
    proba_b = np.asarray(proba_b, dtype=float)

    observed = float(roc_auc_score(y_true, proba_a) - roc_auc_score(y_true, proba_b))

    if n_resamples <= 0:
        return {
            "observed_difference": observed,
            "ci_lower_2.5pct": float("nan"),
            "ci_upper_97.5pct": float("nan"),
            "share_positive": float("nan"),
            "n_resamples": 0,
        }

    rng = np.random.default_rng(random_state)
    n = len(y_true)
    differences: list[float] = []
    for _ in range(n_resamples):
        index = rng.integers(0, n, size=n)
        labels = y_true[index]
        if len(np.unique(labels)) < 2:
            continue
        differences.append(
            float(
                roc_auc_score(labels, proba_a[index]) - roc_auc_score(labels, proba_b[index])
            )
        )

    array = np.asarray(differences)
    if array.size == 0:  # pragma: no cover - only if every resample is single-class
        return {
            "observed_difference": observed,
            "ci_lower_2.5pct": float("nan"),
            "ci_upper_97.5pct": float("nan"),
            "share_positive": float("nan"),
            "n_resamples": 0,
        }
    return {
        "observed_difference": observed,
        "ci_lower_2.5pct": float(np.percentile(array, 2.5)),
        "ci_upper_97.5pct": float(np.percentile(array, 97.5)),
        "share_positive": float((array > 0).mean()),
        "n_resamples": int(len(array)),
    }
