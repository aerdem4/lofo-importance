import numpy as np
import pandas as pd
import pytest
from data.test_data import generate_test_data, generate_unstructured_test_data
from lofo import Dataset


def test_dataset():
    df = generate_unstructured_test_data(1000, text=True)
    features = ["A", "B", "C", "D", "D2", "E"]

    # Exception: feature group row count is not equal to the features' row count
    feature_groups = {"interactions": df[["A", "B"]].values[:10]*df[["C", "D"]].values[:10]}
    with pytest.raises(Exception):
        assert Dataset(df=df, target="binary_target", features=features, feature_groups=feature_groups)

    # Exception: Feature group name A is in use by other features
    feature_groups = {"A": df[["A", "B"]].values*df[["C", "D"]].values}
    with pytest.raises(Exception):
        assert Dataset(df=df, target="binary_target", features=features, feature_groups=feature_groups)

    # Exception: Feature group type is not numpy.ndarray or scipy.csr_matrix
    feature_groups = {"F": df[["A", "B"]]}
    with pytest.raises(Exception):
        assert Dataset(df=df, target="binary_target", features=features, feature_groups=feature_groups)

    # Exception: Fewer than 2 total features
    with pytest.raises(ValueError):
        Dataset(df=df, target="binary_target", features=["D"])

    d = Dataset(df=df, target="binary_target", features=features, feature_groups={"F": df[["A", "B"]].values},
                auto_group_threshold=0.5)
    assert "D" not in d.feature_names and "D2" not in d.feature_names
    assert "D & D2" in d.feature_names and "F" in d.feature_groups.keys()


@pytest.mark.parametrize("position", [0, 1, 2])
def test_auto_group_with_constant_feature(position):
    df = pd.DataFrame({
        "constant": [1, 1, 1, 1],
        "a": [1, 2, 3, 4],
        "b": [4, 3, 2, 1],
        "c": [1, 1, 2, 2],
        "target": [0, 1, 0, 1],
    })
    features = ["a", "b", "c"]
    features.insert(position, "constant")

    dataset = Dataset(df, target="target", features=features, auto_group_threshold=0.9)

    assert dataset.feature_names == ["c", "a & b"]


def test_dataset_auto_group_edge_cases():
    df = generate_test_data(200)

    # Collapsing to fewer than 2 total features after auto-grouping should raise ValueError
    with pytest.raises(ValueError):
        Dataset(df=df, target="binary_target", features=["D", "D2"], auto_group_threshold=0.5)

    # Single feature + feature_group is valid with auto-grouping enabled
    d_single_with_group = Dataset(
        df=df, target="binary_target", features=["D"],
        feature_groups={"F": df[["A", "B"]].values}, auto_group_threshold=0.5,
    )
    assert d_single_with_group.feature_names == ["D"]

    # Exactly two correlated features + feature_group (spearmanr returns scalar)
    d_pair = Dataset(
        df=df, target="binary_target", features=["D", "D2"],
        feature_groups={"F": df[["A", "B"]].values}, auto_group_threshold=0.5,
    )
    assert d_pair.feature_names == ["D & D2"]

    # Mixed integer, boolean, nullable Int64, and categorical features
    n_repeats = 20
    mixed_df = pd.DataFrame({
        "int_col": [1, 2, 3, 4, 5] * n_repeats,
        "nullable_int": pd.Series([1, 2, pd.NA, 4, 5] * n_repeats, dtype="Int64"),
        "bool_col": [True, False, True, False, True] * n_repeats,
        "cat_col": pd.Series(["x", "y", "z", "x", "y"] * n_repeats, dtype="category"),
        "target": [0, 1, 0, 1, 0] * n_repeats,
    })
    d_mixed = Dataset(
        df=mixed_df,
        target="target",
        features=["int_col", "nullable_int", "bool_col", "cat_col"],
        auto_group_threshold=0.5,
    )
    assert "int_col & nullable_int" in d_mixed.feature_names


def test_dataset_drops_truly_constant_features_and_reports_names(capsys):
    df = pd.DataFrame({
        "constant": [1, 1, 1, 1],
        "all_none": [None, None, None, None],
        "varying": [1, 2, 3, 4],
        "other": [0, 0, 1, 1],
        "target": [0, 1, 0, 1],
    })

    dataset = Dataset(df, "target", ["constant", "varying", "all_none", "other"])

    assert dataset.features == [["varying"], ["other"]]
    assert "constant" not in dataset.df.columns
    assert "all_none" not in dataset.df.columns
    output = capsys.readouterr().out
    assert "constant" in output
    assert "all_none" in output


@pytest.mark.parametrize("value", [1, 0, -np.inf])
def test_auto_group_uses_missingness_for_single_value_feature(value):
    df = pd.DataFrame({
        "presence": [0, 1, 0, 1, 0, 1],
        "sparse_value": [None, value, None, value, None, value],
        "other": [0, 0, 1, 1, 2, 2],
        "target": [0, 1, 0, 1, 0, 1],
    })

    dataset = Dataset(df, "target", ["presence", "sparse_value", "other"], auto_group_threshold=0.9)

    assert dataset.feature_names == ["other", "presence & sparse_value"]


def test_auto_group_falls_back_to_category_codes_for_constant_target_encoding():
    df = pd.DataFrame({
        "category": pd.Series(["a", "a", "b", "b", "c", "c"], dtype="category"),
        "a": [0, 0, 1, 1, 2, 2],
        "b": [1, 1, 0, 0, -1, -1],
        "other": [0, 1, 2, 0, 1, 2],
        "target": [0, 1, 0, 1, 0, 1],
    })

    dataset = Dataset(df, "target", ["category", "a", "b", "other"], auto_group_threshold=0.8)

    assert dataset.feature_names == ["other", "a & b & category"]


def test_auto_group_includes_missing_category_in_target_means():
    df = pd.DataFrame({
        "category": pd.Series(["a", "a", "b", "b", None, None], dtype="category"),
        "mean": [0, 0, 1, 1, 2, 2],
        "other": [0, 1, 0, 1, 0, 1],
        "target": [0, 0, 1, 1, 2, 2],
    })

    dataset = Dataset(df, "target", ["category", "mean", "other"], auto_group_threshold=0.9)

    assert dataset.feature_names == ["other", "category & mean"]
