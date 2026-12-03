from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import BaseCrossValidator, cross_validate
from tqdm.autonotebook import tqdm

from lofo.dataset import Dataset
from lofo.infer_defaults import infer_model
from lofo.utils import lofo_to_df, parallel_apply


class LOFOImportance:
    """Leave One Feature Out Importance.

    Given a model and cross-validation scheme, calculates the feature importances.

    Parameters
    ----------
    dataset : Dataset
        LOFO Dataset object.
    scoring : str or callable
        Same as ``scoring`` in scikit-learn API.
    model : estimator, optional
        Untrained scikit-learn compatible estimator. If ``None``, a default LightGBM model is inferred.
    fit_params : dict, optional
        Fit parameters for the model.
    cv : int, cross-validation generator, or iterable, optional
        Same as ``cv`` in scikit-learn API.
    n_jobs : int, optional
        Number of jobs for parallel computation (uses joblib; supports ``-1`` for all CPUs).
    cv_groups : array-like of shape (n_samples,), optional
        Group labels for the samples used while splitting the dataset into train/test sets.
        Only used in conjunction with a "Group" cv instance (e.g., ``GroupKFold``).
    """

    def __init__(
        self,
        dataset: Dataset,
        scoring: str | Callable[..., float],
        model: Any = None,
        fit_params: dict[str, Any] | None = None,
        cv: int | BaseCrossValidator | Iterable[tuple[ArrayLike, ArrayLike]] = 4,
        n_jobs: int | None = None,
        cv_groups: ArrayLike | None = None,
    ) -> None:
        self.fit_params: dict[str, Any] = dict(fit_params) if fit_params else {}
        if model is None:
            model, dataset.df, categoricals, dataset.y = infer_model(
                dataset.df, dataset.features, dataset.y, n_jobs, scoring=scoring
            )
            self.fit_params["categorical_feature"] = categoricals
            n_jobs = 1

        self.model: Any = model
        self.dataset: Dataset = dataset
        self.scoring: str | Callable[..., float] = scoring
        self.cv = cv
        self.cv_groups = cv_groups
        self.n_jobs: int | None = n_jobs

        sklearn_version = tuple(map(int, sklearn.__version__.split(".")[:2]))
        self._cv_param_name: str = "params" if sklearn_version >= (1, 4) else "fit_params"

    def _get_cv_score(self, feature_to_remove: str | None) -> NDArray[np.floating[Any]]:
        X, fit_params = self.dataset.getX(feature_to_remove=feature_to_remove, fit_params=self.fit_params)
        y = self.dataset.y

        kwargs: dict[str, Any] = {
            self._cv_param_name: fit_params,
            "cv": self.cv,
            "scoring": self.scoring,
            "groups": self.cv_groups,
        }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cv_results = cross_validate(self.model, X, y, **kwargs)
        return cv_results["test_score"]

    def get_importance(self) -> pd.DataFrame:
        """Run LOFO to get feature importances.

        Returns
        -------
        importance_df : pandas.DataFrame
            DataFrame with feature names and corresponding importance mean and std (sorted by importance).
        """
        base_cv_score = self._get_cv_score(feature_to_remove=None)
        feature_list = self.dataset.feature_names + list(self.dataset.feature_groups.keys())

        if self.n_jobs is not None and self.n_jobs != 1:
            lofo_cv_result = parallel_apply(self._get_cv_score, feature_list, self.n_jobs)
            lofo_cv_scores_normalized = np.array(
                [base_cv_score - lofo_cv_score for _, lofo_cv_score in lofo_cv_result]
            )
            feature_list = [feature for feature, _ in lofo_cv_result]
        else:
            lofo_cv_scores = [self._get_cv_score(feature_to_remove=f) for f in tqdm(feature_list)]
            lofo_cv_scores_normalized = np.array(
                [base_cv_score - lofo_cv_score for lofo_cv_score in lofo_cv_scores]
            )

        return lofo_to_df(lofo_cv_scores_normalized, feature_list)
