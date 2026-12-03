from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target

from lofo.utils import flatten_list


def _is_classification_target(y: NDArray[Any], max_int_classes: int = 5) -> bool:
    target_type = type_of_target(y)
    if target_type == "binary":
        return True
    if target_type == "multiclass":
        if y.dtype.kind not in ("i", "u", "f"):
            return True
        if y.dtype.kind in ("i", "u") and len(np.unique(y)) <= max_int_classes:
            return True
    return False


def infer_model(
    df: pd.DataFrame,
    features: Sequence[Sequence[str]],
    y: ArrayLike,
    n_jobs: int | None,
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

    if _is_classification_target(y_arr):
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
