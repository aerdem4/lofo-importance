import importlib.util
import warnings

import pandas as pd
import pytest

from lofo.plotting import plot_importance


def _sample_importance_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature": ["B", "A", "C", "D"],
            "importance_mean": [0.25, 0.08, 0.01, -0.04],
            "importance_std": [0.02, 0.01, 0.005, 0.015],
            "val_imp_0": [0.24, 0.07, 0.005, -0.03],
            "val_imp_1": [0.27, 0.09, 0.015, -0.055],
            "val_imp_2": [0.23, 0.08, 0.01, -0.035],
        }
    )


def test_plot_matplotlib_kinds():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    df = _sample_importance_df()
    ax_default = plot_importance(df, kind="default")
    assert ax_default is not None
    plt.close("all")

    ax_box = plot_importance(df, kind="box")
    assert ax_box is not None
    plt.close("all")


def test_plot_table_kind():
    df = _sample_importance_df()
    if importlib.util.find_spec("rich") is None:
        with pytest.raises(ImportError, match="lofo-importance\\[rich\\]"):
            plot_importance(df, kind="table")
        return

    from rich.table import Table

    table = plot_importance(df, kind="table")
    assert isinstance(table, Table)
    assert table.row_count == len(df)
    assert [col.header for col in table.columns] == [
        "Feature",
        "Importance (mean ± std)",
        "Folds (min / med / max)",
    ]

    # Without val_imp_* columns, only Feature and Importance columns are shown
    table_no_folds = plot_importance(df[["feature", "importance_mean", "importance_std"]], kind="table")
    assert [col.header for col in table_no_folds.columns] == ["Feature", "Importance (mean ± std)"]


def test_plot_invalid_kind():
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    df = _sample_importance_df()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ax = plot_importance(df, kind="invalid")  # type: ignore[arg-type]
    assert ax is not None
    assert any("Setting to default" in str(w.message) for w in caught)
    plt.close("all")
