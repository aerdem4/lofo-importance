from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target

from lofo.utils import flatten_list

_CLASSIFICATION_SCORERS: frozenset[str] = frozenset({
    "accuracy",
    "balanced_accuracy",
    "top_k_accuracy",
    "average_precision",
    "neg_brier_score",
    "brier_score_loss",
    "f1",
    "f1_micro",
    "f1_macro",
    "f1_weighted",
    "f1_samples",
    "neg_log_loss",
    "precision",
    "precision_micro",
    "precision_macro",
    "precision_weighted",
    "precision_samples",
    "recall",
    "recall_micro",
    "recall_macro",
    "recall_weighted",
    "recall_samples",
    "jaccard",
    "jaccard_micro",
    "jaccard_macro",
    "jaccard_weighted",
    "jaccard_samples",
    "roc_auc",
    "roc_auc_ovr",
    "roc_auc_ovo",
    "roc_auc_ovr_weighted",
    "roc_auc_ovo_weighted",
    "matthews_corrcoef",
    "positive_likelihood_ratio",
    "neg_negative_likelihood_ratio",
    "d2_log_loss_score",
})

_REGRESSION_SCORERS: frozenset[str] = frozenset({
    "explained_variance",
    "max_error",
    "neg_mean_absolute_error",
    "neg_mean_squared_error",
    "neg_root_mean_squared_error",
    "neg_mean_squared_log_error",
    "neg_root_mean_squared_log_error",
    "neg_median_absolute_error",
    "r2",
    "neg_mean_poisson_deviance",
    "neg_mean_gamma_deviance",
    "neg_mean_absolute_percentage_error",
    "d2_absolute_error_score",
    "d2_pinball_score",
    "d2_tweedie_score",
})

_MAX_INT_CLASSES_WITHOUT_SCORER: int = 20


def _is_classification_target(
    y: NDArray[Any],
    scoring: str | Callable[..., float] | None = None,
) -> bool:
    if isinstance(scoring, str):
        if scoring in _CLASSIFICATION_SCORERS:
            return True
        if scoring in _REGRESSION_SCORERS:
            return False

    target_type = type_of_target(y)
    if target_type == "binary":
        return True
    if target_type == "multiclass":
        if y.dtype.kind not in ("i", "u", "f"):
            return True
        if y.dtype.kind in ("i", "u") and len(np.unique(y)) <= _MAX_INT_CLASSES_WITHOUT_SCORER:
            return True
    return False


def infer_model(
    df: pd.DataFrame,
    features: Sequence[Sequence[str]],
    y: ArrayLike,
    n_jobs: int | None,
    scoring: str | Callable[..., float] | None = None,
) -> tuple[Any, pd.DataFrame, list[str], NDArray[Any]]:
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required for the default model when `model=None`. "
            "Install it with `pip install 'lofo-importance[lightgbm]'` or pass an explicit `model`."
        ) from exc

    df_copy = df.copy()
    y_arr = np.asarray(y)

    if _is_classification_target(y_arr, scoring=scoring):
        y_encoded: NDArray[Any] = np.asarray(LabelEncoder().fit_transform(y_arr))
        model_class: type[Any] = LGBMClassifier
    else:
        y_encoded = y_arr
        model_class = LGBMRegressor

    categoricals: list[str] = (
        df_copy[flatten_list(features)].select_dtypes(exclude=[np.number]).columns.tolist()
    )
    for feature in categoricals:
        df_copy[feature] = LabelEncoder().fit_transform(df_copy[feature].astype(str))

    min_child_samples = max(1, int(0.01 * df_copy.shape[0]))
    model = model_class(min_child_samples=min_child_samples, n_jobs=n_jobs, verbose=-1)

    return model, df_copy, categoricals, y_encoded
