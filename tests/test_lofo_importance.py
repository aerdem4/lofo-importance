from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, accuracy_score, mean_absolute_error
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import KFold
import pandas as pd
from lofo import LOFOImportance, Dataset, plot_importance
from data.test_data import generate_test_data, generate_unstructured_test_data


def test_lofo_importance():
    df = generate_test_data(1000)
    features = ["A", "B", "C", "D"]
    dataset = Dataset(df=df, target="binary_target", features=features)

    lgbm = LGBMClassifier(random_state=0, n_jobs=4)

    lofo = LOFOImportance(dataset, model=lgbm, cv=4, scoring='roc_auc')

    importance_df = lofo.get_importance()

    plot_importance(importance_df)

    assert len(features) == importance_df.shape[0], "Missing importance value for some features!"
    assert importance_df["feature"].values[0] == "B", "Most important feature is different than B!"


def test_multithreading():
    df = generate_test_data(100000)
    features = ["A", "B", "C", "D"]
    dataset = Dataset(df=df, target="binary_target", features=features)

    lr = LogisticRegression(solver='liblinear')
    cv = KFold(n_splits=4, shuffle=True, random_state=0)

    lofo = LOFOImportance(dataset, model=lr, cv=cv, scoring='roc_auc', n_jobs=3)

    importance_df = lofo.get_importance()

    assert len(features) == importance_df.shape[0], "Missing importance value for some features!"
    assert importance_df["feature"].values[0] == "B", "Most important feature is different than B!"


def test_cv_split_iterator():
    df = generate_test_data(200)
    features = ["A", "B", "C", "D"]
    dataset = Dataset(df=df, target="binary_target", features=features)
    model = LogisticRegression(solver="liblinear")
    splits = KFold(n_splits=3, shuffle=True, random_state=0).split(df)
    split_list = list(splits)

    expected = LOFOImportance(dataset, model=model, cv=split_list, scoring="accuracy").get_importance()
    lofo = LOFOImportance(dataset, model=model, cv=iter(split_list), scoring="accuracy")

    pd.testing.assert_frame_equal(lofo.get_importance(), expected)


def test_default_model():
    df = generate_unstructured_test_data(1000)
    features = ["A", "B", "C", "D", "E"]
    dataset = Dataset(df=df, target="target", features=features)

    lofo = LOFOImportance(dataset, cv=4, scoring='neg_mean_absolute_error')
    importance_df = lofo.get_importance()
    assert "E" in lofo.fit_params["categorical_feature"], "Categorical feature is not detected!"
    assert len(features) == importance_df.shape[0], "Missing importance value for some features!"

    df_checkpoint = df.copy()

    dataset = Dataset(df=df, target="binary_target", features=features)
    lofo = LOFOImportance(dataset, cv=4, scoring='roc_auc')
    importance_df = lofo.get_importance()

    assert "E" in lofo.fit_params["categorical_feature"], "Categorical feature is not detected!"
    assert df.equals(df_checkpoint), "LOFOImportance mutated the dataframe!"
    assert importance_df["feature"].values[0] == "E", "Most important feature is different than E!"


def test_feature_groups():
    df = generate_test_data(1000, text=True)
    features = ["A", "B", "C", "D"]

    cv = CountVectorizer(ngram_range=(3, 3), analyzer="char")
    feature_groups = dict()
    feature_groups["names"] = cv.fit_transform(df["T"])
    feature_groups["interactions"] = df[["A", "B"]].values*df[["C", "D"]].values

    dataset = Dataset(df=df, target="binary_target", features=features, feature_groups=feature_groups)

    lgbm = LGBMClassifier(random_state=0, n_jobs=4)

    lofo = LOFOImportance(dataset, model=lgbm, cv=4, scoring='roc_auc')

    importance_df = lofo.get_importance()

    assert len(features) + len(feature_groups) == importance_df.shape[0], "Missing importance value for some features!"
    assert importance_df["feature"].values[0] == "names", "Most important feature is different than 'names'!"


def test_default_model_multiclass():
    df = generate_unstructured_test_data(1000)
    features = ["A", "B", "C", "D", "E"]
    df["multiclass_int"] = pd.qcut(df["target"].rank(method="first"), q=3, labels=[0, 1, 2]).astype(int)
    df["multiclass_str"] = pd.qcut(df["target"].rank(method="first"), q=3, labels=["low", "mid", "high"]).astype(str)
    df["int_regression"] = (df["target"] * 1000).astype(int)
    df_checkpoint = df.copy()

    # Integer multiclass target with classification scorer
    dataset_int = Dataset(df=df, target="multiclass_int", features=features)
    lofo_int = LOFOImportance(dataset_int, cv=4, scoring="accuracy")
    assert isinstance(lofo_int.model, LGBMClassifier)
    imp_int = lofo_int.get_importance()
    assert len(features) == imp_int.shape[0]

    # String multiclass target with custom callable scorer
    custom_acc = make_scorer(accuracy_score)
    dataset_str = Dataset(df=df, target="multiclass_str", features=features)
    lofo_str = LOFOImportance(dataset_str, cv=4, scoring=custom_acc)
    assert isinstance(lofo_str.model, LGBMClassifier)
    imp_str = lofo_str.get_importance()
    assert len(features) == imp_str.shape[0]

    # High-cardinality integer regression target should stay regressor
    custom_mae = make_scorer(mean_absolute_error, greater_is_better=False)
    dataset_reg = Dataset(df=df, target="int_regression", features=features)
    lofo_reg = LOFOImportance(dataset_reg, cv=4, scoring=custom_mae)
    assert isinstance(lofo_reg.model, LGBMRegressor)

    assert df.equals(df_checkpoint), "LOFOImportance mutated the dataframe!"


def test_joblib_n_jobs_all_cpus():
    df = generate_test_data(2000)
    features = ["A", "B", "C", "D"]
    dataset = Dataset(df=df, target="binary_target", features=features)

    lr = LogisticRegression(solver="liblinear")
    cv = KFold(n_splits=4, shuffle=True, random_state=0)

    lofo_seq = LOFOImportance(dataset, model=lr, cv=cv, scoring="roc_auc", n_jobs=1)
    lofo_par = LOFOImportance(dataset, model=lr, cv=cv, scoring="roc_auc", n_jobs=-1)

    imp_seq = lofo_seq.get_importance().reset_index(drop=True)
    imp_par = lofo_par.get_importance().reset_index(drop=True)

    assert imp_seq["feature"].tolist() == imp_par["feature"].tolist()
    assert imp_seq["feature"].iloc[0] == "B"


def test_default_model_missing_lightgbm(monkeypatch):
    import sys
    import pytest

    df = generate_test_data(200)
    dataset = Dataset(df=df, target="binary_target", features=["A", "B", "C", "D"])
    monkeypatch.setitem(sys.modules, "lightgbm", None)

    with pytest.raises(ImportError, match="lofo-importance\\[all\\]"):
        LOFOImportance(dataset, cv=4, scoring="roc_auc")


def test_is_classification_target():
    import numpy as np
    from lofo.infer_defaults import _is_classification_target

    assert _is_classification_target(np.array([0, 1, 0, 1])) is True
    assert _is_classification_target(np.array(["a", "b", "c", "a"])) is True
    assert _is_classification_target(np.array([0, 1, 2, 3, 4] * 10)) is True
    assert _is_classification_target(np.array([0, 1, 2, 3, 4, 5] * 10)) is False
    assert _is_classification_target(np.array([0, 1, 2, 3, 4, 5] * 10), max_int_classes=6) is True
    assert _is_classification_target(np.linspace(0.0, 1.0, 50)) is False
