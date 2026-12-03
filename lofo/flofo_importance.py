from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import check_scoring
from tqdm.autonotebook import tqdm

from lofo.utils import lofo_to_df, parallel_apply


def _default_shuffle(values: Any) -> Any:
    return np.random.permutation(values)


class FLOFOImportance:
    """Fast LOFO Importance.

    Applies an already trained model on a validation set by conditionally permuting one feature at a time.

    Parameters
    ----------
    trained_model : estimator
        An already trained scikit-learn compatible estimator.
    validation_df : pandas.DataFrame
        Validation dataframe containing features and target.
    features : Sequence[str]
        List of column names for features within ``validation_df``.
    target : str
        Column name for target within ``validation_df``.
    scoring : str or callable
        Same as ``scoring`` in scikit-learn API.
    n_jobs : int, optional
        Number of jobs for parallel computation (uses joblib; supports ``-1`` for all CPUs).
    """

    def __init__(
        self,
        trained_model: Any,
        validation_df: pd.DataFrame,
        features: Sequence[str],
        target: str,
        scoring: str | Callable[..., float],
        n_jobs: int | None = None,
    ) -> None:
        self.trained_model: Any = trained_model
        self.df: pd.DataFrame = validation_df.copy()
        self.features: list[str] = list(features)
        self.target: str = target
        self.n_jobs: int | None = n_jobs
        self.scorer = check_scoring(estimator=self.trained_model, scoring=scoring)

        # FLOFO defaults
        self.num_bins: int = 10
        self.shuffle_func: Callable[[Any], Any] = _default_shuffle
        self.feature_group_len: int = 2
        self.num_sampling: int = 10

        min_data_needed = 10 * (self.num_bins ** self.feature_group_len)
        if self.df.shape[0] < min_data_needed:
            raise ValueError(f"Small validation set (<{min_data_needed})")
        if len(self.features) <= self.feature_group_len:
            raise ValueError(f"FLOFO needs more than {self.feature_group_len} features")

        self._bin_features()

    def _bin_features(self) -> None:
        epsilon = 1e-10
        self.bin_df = pd.DataFrame(index=self.df.index)
        for feature in self.features:
            filled = self.df[feature].fillna(self.df[feature].median())
            self.bin_df[feature] = (filled.rank(pct=True) * (self.num_bins - epsilon)).astype(np.int32)

    def _get_score(self, updated_df: pd.DataFrame) -> float:
        return float(self.scorer(self.trained_model, updated_df[self.features], self.df[self.target]))

    def _run(self, feature_name: str, n: int, seed: int | None = None) -> NDArray[np.float64]:
        rng = np.random.RandomState(seed) if seed is not None else None
        other_features = [feature for feature in self.features if feature != feature_name]
        use_rng_shuffle = rng is not None and self.shuffle_func is _default_shuffle
        shuffle_fn = rng.permutation if use_rng_shuffle else self.shuffle_func
        feature_values = self.df[feature_name].to_numpy()
        scores = np.zeros(n, dtype=np.float64)

        for i in range(n):
            choice_fn = rng.choice if rng is not None else np.random.choice
            feature_list = choice_fn(other_features, size=self.feature_group_len, replace=False).tolist()
            group_df = self.bin_df[feature_list].copy()
            group_df["__f__"] = feature_values
            mutated_df = self.df.copy()
            mutated_df[feature_name] = group_df.groupby(feature_list)["__f__"].transform(shuffle_fn).to_numpy()
            scores[i] = self._get_score(mutated_df)
        return scores

    def _run_seeded(self, feature_and_seed: tuple[str, int]) -> NDArray[np.float64]:
        feature_name, seed = feature_and_seed
        return self._run(feature_name, self.num_sampling, seed=seed)

    def get_importance(self, num_sampling: int = 10, random_state: int = 0) -> pd.DataFrame:
        """Run FLOFO to get feature importances.

        Parameters
        ----------
        num_sampling : int, optional
            Number of times features are shuffled.
        random_state : int, optional
            Random seed.

        Returns
        -------
        importance_df : pandas.DataFrame
            DataFrame with feature names and corresponding importance mean and std (sorted by importance).
        """
        seed_rng = np.random.RandomState(random_state)
        seeds = seed_rng.randint(0, 2**31 - 1, size=len(self.features)).tolist()
        feature_seeds = list(zip(self.features, seeds))

        base_score = self._get_score(self.df)
        self.num_sampling = num_sampling

        if self.n_jobs is not None and self.n_jobs != 1:
            lofo_cv_scores = parallel_apply(self._run_seeded, feature_seeds, self.n_jobs)
            lofo_cv_scores_normalized = np.array(
                [base_score - lofo_cv_score for _, lofo_cv_score in lofo_cv_scores]
            )
            feature_order = [feature_seed[0] for feature_seed, _ in lofo_cv_scores]
        else:
            lofo_cv_scores_list = [
                self._run(feature_name, num_sampling, seed=seed)
                for feature_name, seed in tqdm(feature_seeds)
            ]
            lofo_cv_scores_normalized = np.array(
                [base_score - lofo_cv_score for lofo_cv_score in lofo_cv_scores_list]
            )
            feature_order = list(self.features)

        return lofo_to_df(lofo_cv_scores_normalized, feature_order)
