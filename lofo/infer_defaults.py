from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target

from lofo.dataset import Dataset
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
    dataset: Dataset,
    n_jobs: int | None,
) -> tuple[Any, Dataset, list[str]]:
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor
    except ImportError as exc:
        raise ImportError(
            "LightGBM is required for the default model when `model=None`. "
            "Install it with `pip install lightgbm` (or `pip install 'lofo-importance[all]'`), "
            "or pass an explicit `model`."
        ) from exc

    y_arr = np.asarray(dataset.y)

    if _is_classification_target(y_arr):
        dataset.y = np.asarray(LabelEncoder().fit_transform(y_arr))
        model_class: type[Any] = LGBMClassifier
    else:
        dataset.y = y_arr
        model_class = LGBMRegressor

    categoricals = (
        dataset.df[flatten_list(dataset.features)].select_dtypes(exclude=[np.number]).columns.tolist()
    )
    for feature in categoricals:
        dataset.df[feature] = LabelEncoder().fit_transform(dataset.df[feature].astype(str))

    min_child_samples = max(1, int(0.01 * dataset.num_rows))
    model = model_class(min_child_samples=min_child_samples, n_jobs=n_jobs, verbose=-1)

    return model, dataset, categoricals
