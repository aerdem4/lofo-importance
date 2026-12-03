from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from numpy.typing import NDArray

T = TypeVar("T")
R = TypeVar("R")


def lofo_to_df(
    lofo_scores: NDArray[np.floating[Any]],
    feature_list: Sequence[str],
) -> pd.DataFrame:
    importance_df = pd.DataFrame()
    importance_df["feature"] = list(feature_list)
    importance_df["importance_mean"] = lofo_scores.mean(axis=1)
    importance_df["importance_std"] = lofo_scores.std(axis=1)

    for val_score_idx in range(lofo_scores.shape[1]):
        importance_df[f"val_imp_{val_score_idx}"] = lofo_scores[:, val_score_idx]

    return importance_df.sort_values("importance_mean", ascending=False)


def parallel_apply(
    func: Callable[[T], R],
    items: Sequence[T],
    n_jobs: int,
) -> list[tuple[T, R]]:
    results = Parallel(n_jobs=n_jobs)(delayed(func)(item) for item in items)
    return list(zip(items, results))


def flatten_list(nested_list: Sequence[Sequence[T]]) -> list[T]:
    return [item for sublist in nested_list for item in sublist]
