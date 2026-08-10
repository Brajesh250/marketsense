"""Model explainability for the news-and-markets models."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from config.settings import RANDOM_STATE
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


def _final_estimator(pipeline: Pipeline):
    """Return the estimator at the end of a pipeline."""
    return pipeline.steps[-1][1]


def native_importance(pipeline: Pipeline, feature_names: list[str]) -> pd.DataFrame | None:
    """Return native importances or signed coefficients, when available."""
    estimator = _final_estimator(pipeline)

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
        return (
            pd.DataFrame(
                {"feature": feature_names, "importance": values, "signed_value": values}
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )

    if hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float).ravel()
        return (
            pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": np.abs(coefficients),
                    "signed_value": coefficients,
                }
            )
            .sort_values("importance", ascending=False)
            .reset_index(drop=True)
        )
    return None


def permutation_feature_importance(
    pipeline: Pipeline,
    features: pd.DataFrame,
    target: pd.Series,
    n_repeats: int = 10,
    scoring: str = "roc_auc",
) -> pd.DataFrame:
    """Measure importance by shuffling each column on the held-out window."""
    result = permutation_importance(
        pipeline, features, target, n_repeats=n_repeats,
        random_state=RANDOM_STATE, scoring=scoring, n_jobs=1,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(features.columns),
                "importance": result.importances_mean,
                "std": result.importances_std,
                "signed_value": result.importances_mean,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def top_features(
    pipeline: Pipeline,
    feature_names: list[str],
    features: pd.DataFrame | None = None,
    target: pd.Series | None = None,
    top_n: int = 15,
) -> tuple[pd.DataFrame, str]:
    """Return the ``top_n`` most influential features and the method used."""
    frame = native_importance(pipeline, feature_names)
    method = "native"

    if frame is None:
        if features is None or target is None:
            raise ValueError(
                "This estimator exposes no native importances; supply features "
                "and target so permutation importance can be computed."
            )
        frame = permutation_feature_importance(pipeline, features, target)
        method = "permutation"

    return frame.head(top_n).copy(), method


def group_importance_share(
    importance: pd.DataFrame, sentiment_features: list[str]
) -> dict[str, float]:
    """Share of total importance attributable to each feature group."""
    total = float(importance["importance"].sum())
    if total <= 0:
        return {"market": 0.0, "sentiment": 0.0}
    sentiment_mask = importance["feature"].isin(set(sentiment_features))
    sentiment_share = float(importance.loc[sentiment_mask, "importance"].sum() / total)
    return {"market": 1.0 - sentiment_share, "sentiment": sentiment_share}


def feature_correlation(features: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Return the correlation matrix of the ``top_n`` highest-variance features."""
    if features.shape[1] <= top_n:
        subset = features
    else:
        subset = features[features.std().sort_values(ascending=False).head(top_n).index]
    return subset.corr()
