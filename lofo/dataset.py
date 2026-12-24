from __future__ import annotations

import itertools
import warnings
from collections.abc import Sequence
from typing import Any, Union

import numpy as np
import pandas as pd
import scipy.sparse as ss
from numpy.typing import NDArray
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr

from lofo.utils import flatten_list

FeatureMatrix = Union[NDArray[Any], ss.csr_matrix]


class Dataset:
    """Dataset for LOFO.

    Parameters
    ----------
    df : pandas.DataFrame
        Input dataframe containing features and target.
    target : str
        Column name for target within ``df``.
    features : Sequence[str]
        List of column names within ``df``.
    feature_groups : dict[str, numpy.ndarray | scipy.sparse.csr_matrix], optional
        Name-to-matrix dictionary of feature groups.
    auto_group_threshold : float, optional
        Threshold for grouping correlated features together, must be between 0 and 1.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target: str,
        features: Sequence[str],
        feature_groups: dict[str, FeatureMatrix] | None = None,
        auto_group_threshold: float = 1.0,
    ) -> None:
        self.df = df.copy()
        raw_features = list(features)
        self.feature_groups = dict(feature_groups) if feature_groups else {}

        self.num_rows = df.shape[0]
        self.target_name = target
        self.y = df[self.target_name].to_numpy()

        constant_features = [
            feature for feature in raw_features
            if df[feature].nunique(dropna=False) <= 1
        ]
        if constant_features:
            raw_features = [feature for feature in raw_features if feature not in constant_features]
            self.df.drop(columns=constant_features, inplace=True)
            warnings.warn(f"Dropped constant features: {constant_features}", UserWarning, stacklevel=2)

        grouped_features, auto_groups = self._auto_group_features(raw_features, auto_group_threshold)
        grouped_set = set(grouped_features)
        ungrouped = list(dict.fromkeys(f for f in raw_features if f not in grouped_set))
        self.features = [[f] for f in ungrouped] + auto_groups
        self.feature_names = [" & ".join(feature_list) for feature_list in self.features]

        if len(self.feature_names) + len(self.feature_groups) < 2:
            raise ValueError("Dataset must have at least 2 features (including feature_groups) after auto-grouping!")

        if len(auto_groups) > 0:
            print("Automatically grouped features by correlation:")
            for i, group in enumerate(auto_groups, start=1):
                print(i, group)

        for feature_name, feature_matrix in self.feature_groups.items():
            if not (isinstance(feature_matrix, np.ndarray) or isinstance(feature_matrix, ss.csr_matrix)):
                raise TypeError(f"Data type {type(feature_matrix)} is not a valid type!")

            if feature_matrix.shape[0] != self.num_rows:
                raise ValueError(
                    f"Expected {self.num_rows} rows but got {feature_matrix.shape[0]} rows!"
                )

            if feature_name in self.feature_names:
                raise ValueError(f"Feature group name '{feature_name}' is the same with one of the features!")

    def auto_group_features(self, auto_group_threshold: float) -> tuple[list[str], list[list[str]]]:
        if self.features and isinstance(self.features[0], list):
            raw_features = flatten_list(self.features)
        else:
            raw_features = list(self.features)  # type: ignore[arg-type]
        return self._auto_group_features(raw_features, auto_group_threshold)

    def _auto_group_features(
        self,
        raw_features: list[str],
        auto_group_threshold: float,
    ) -> tuple[list[str], list[list[str]]]:
        if not (0 <= auto_group_threshold <= 1):
            raise ValueError("auto_group_threshold must be between 0 and 1 (inclusive)!")
        if auto_group_threshold == 1.0 or len(raw_features) < 2:
            return [], []
        if auto_group_threshold == 0.0:
            grouped_features = list(raw_features)
            auto_groups = [sorted(raw_features)]
            return grouped_features, auto_groups

        feature_matrix = np.empty((self.num_rows, len(raw_features)), dtype=np.float64)

        for i, feature in enumerate(raw_features):
            feature_series = self._get_grouping_values(feature)
            feature_series = feature_series.astype(np.float64)
            feature_matrix[:, i] = feature_series.fillna(feature_series.mean()).fillna(0).to_numpy()

        if self.num_rows < 2:
            return [], []
        corr_matrix, _ = spearmanr(feature_matrix)
        corr_matrix = np.abs(corr_matrix)
        if np.ndim(corr_matrix) == 0:
            corr_matrix = np.array([[1.0, float(corr_matrix)], [float(corr_matrix), 1.0]])

        adjacency = np.nan_to_num(corr_matrix, nan=0.0) > auto_group_threshold
        np.fill_diagonal(adjacency, False)
        _, labels = connected_components(adjacency, directed=False)

        components: dict[int, list[str]] = {}
        for idx, label in enumerate(labels):
            components.setdefault(int(label), []).append(raw_features[idx])

        auto_groups = [sorted(group) for group in components.values() if len(group) > 1]
        grouped_features = list(itertools.chain.from_iterable(auto_groups))
        return grouped_features, auto_groups

    def _get_grouping_values(self, feature: str) -> pd.Series:
        """Return numeric values for a feature used in auto-group correlation."""
        feature_series = self.df[feature]
        if feature_series.nunique(dropna=True) == 1 and feature_series.isna().any():
            return feature_series.notna().astype(np.float64)
        if not pd.api.types.is_numeric_dtype(feature_series):
            target_encoded = self.df.groupby(
                feature,
                observed=True,
                dropna=False,
            )[self.target_name].transform("mean")
            if target_encoded.nunique(dropna=False) <= 1:
                return feature_series.astype("category").cat.codes
            return target_encoded
        return feature_series

    def getX(
        self,
        feature_to_remove: str | None,
        fit_params: dict[str, Any],
    ) -> tuple[FeatureMatrix, dict[str, Any]]:
        """Get feature matrix and fit_params after removing a feature.

        Parameters
        ----------
        feature_to_remove : str or None
            Feature name to remove, or ``None`` to keep all features.
        fit_params : dict
            Fit parameters for the model.

        Returns
        -------
        X : numpy.ndarray or scipy.sparse.csr_matrix
            Feature matrix.
        fit_params : dict
            Updated fit_params after feature removal.
        """
        feature_lists = [
            self.features[i]
            for i, feature_name in enumerate(self.feature_names)
            if feature_name != feature_to_remove
        ]
        feature_list = flatten_list(feature_lists)
        concat_list: list[FeatureMatrix] = [self.df[feature_list].to_numpy()]

        for feature_name, feature_matrix in self.feature_groups.items():
            if feature_name != feature_to_remove:
                concat_list.append(feature_matrix)

        updated_fit_params = fit_params.copy()
        if "categorical_feature" in updated_fit_params:
            cat_features = [f for f in updated_fit_params["categorical_feature"] if f != feature_to_remove]
            updated_fit_params["categorical_feature"] = [
                ix for ix, f in enumerate(feature_list) if f in cat_features
            ]

        has_sparse = any(
            feature_name != feature_to_remove and isinstance(feature_matrix, ss.csr_matrix)
            for feature_name, feature_matrix in self.feature_groups.items()
        )

        if has_sparse:
            return ss.hstack(concat_list).tocsr(), updated_fit_params
        return np.hstack(concat_list), updated_fit_params
