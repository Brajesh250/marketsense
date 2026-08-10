"""Model zoo for the news-and-markets experiment."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import RANDOM_STATE
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    """A named, constructible model with a short description."""

    key: str
    display_name: str
    description: str
    factory: Callable[[], Pipeline]
    supports_coefficients: bool = False
    supports_feature_importance: bool = False


def _logistic_regression() -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    C=0.1, max_iter=2000, class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _random_forest() -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                RandomForestClassifier(
                    n_estimators=400, max_depth=6, min_samples_leaf=20,
                    max_features="sqrt", class_weight="balanced_subsample",
                    n_jobs=-1, random_state=RANDOM_STATE,
                ),
            )
        ]
    )


def _gradient_boosting() -> Pipeline:
    return Pipeline(
        [
            (
                "model",
                GradientBoostingClassifier(
                    n_estimators=200, learning_rate=0.03, max_depth=3,
                    subsample=0.8, min_samples_leaf=20, random_state=RANDOM_STATE,
                ),
            )
        ]
    )


def _xgboost() -> Pipeline:
    from xgboost import XGBClassifier

    return Pipeline(
        [
            (
                "model",
                XGBClassifier(
                    n_estimators=300, learning_rate=0.03, max_depth=3,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
                    min_child_weight=10, eval_metric="logloss",
                    random_state=RANDOM_STATE, n_jobs=-1,
                ),
            )
        ]
    )


_BASE_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="logistic_regression",
        display_name="Logistic Regression",
        description=(
            "Linear baseline. Signed coefficients make the direction of each "
            "sentiment feature's contribution directly readable."
        ),
        factory=_logistic_regression,
        supports_coefficients=True,
    ),
    ModelSpec(
        key="random_forest",
        display_name="Random Forest",
        description="Bagged shallow trees, constrained because the target is very noisy.",
        factory=_random_forest,
        supports_feature_importance=True,
    ),
    ModelSpec(
        key="gradient_boosting",
        display_name="Gradient Boosting",
        description="Sequentially boosted shallow trees with a low learning rate.",
        factory=_gradient_boosting,
        supports_feature_importance=True,
    ),
)

_XGBOOST_SPEC = ModelSpec(
    key="xgboost",
    display_name="XGBoost",
    description="Regularised gradient boosting; included when the package is installed.",
    factory=_xgboost,
    supports_feature_importance=True,
)


def xgboost_available() -> bool:
    """Return True when the optional ``xgboost`` package can be imported."""
    try:
        import xgboost  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True


def available_models() -> dict[str, ModelSpec]:
    """Return every model constructible in this environment."""
    specs = {spec.key: spec for spec in _BASE_SPECS}
    if xgboost_available():
        specs[_XGBOOST_SPEC.key] = _XGBOOST_SPEC
    else:
        logger.info("xgboost not importable; continuing without it.")
    return specs


def get_model_spec(key: str) -> ModelSpec:
    """Look up one model spec by key.

    Raises:
        KeyError: If the key is unknown in this environment.
    """
    specs = available_models()
    if key not in specs:
        raise KeyError(f"Unknown model '{key}'. Available: {sorted(specs)}")
    return specs[key]


def build_model(key: str) -> Pipeline:
    """Construct a fresh, unfitted pipeline for ``key``."""
    return get_model_spec(key).factory()
