from __future__ import annotations

import inspect
import warnings
from typing import Any, Literal

import pandas as pd

PlotKind = Literal["default", "box", "table"]


def _plot_matplotlib(
    importance_df: pd.DataFrame,
    figsize: tuple[int | float, int | float],
    kind: Literal["default", "box"],
) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ImportError(
            "Matplotlib is required for plotting. "
            "Install it with `pip install matplotlib` (or `pip install 'lofo-importance[all]'`)."
        ) from exc

    df = importance_df.copy()
    df["color"] = (df["importance_mean"] > 0).map({True: "g", False: "r"})
    df.sort_values("importance_mean", inplace=True)

    if kind == "default":
        return df.plot(
            x="feature",
            y="importance_mean",
            xerr="importance_std",
            kind="barh",
            color=df["color"],
            figsize=figsize,
        )

    lofo_score_cols = [col for col in df.columns if col.startswith("val_imp")]
    features = df["feature"].tolist()
    values = [df.loc[idx, lofo_score_cols].astype(float).to_numpy() for idx in df.index]

    _, ax = plt.subplots(figsize=figsize)
    bp_params = inspect.signature(ax.boxplot).parameters
    bp_kwargs: dict[str, Any] = {}
    if "orientation" in bp_params:
        bp_kwargs["orientation"] = "horizontal"
    else:
        bp_kwargs["vert"] = False
    if "tick_labels" in bp_params:
        bp_kwargs["tick_labels"] = features
    else:
        bp_kwargs["labels"] = features

    ax.boxplot(values, **bp_kwargs)
    ax.grid(True)
    return ax


def _plot_table(importance_df: pd.DataFrame) -> Any:
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text
    except ImportError as exc:
        raise ImportError(
            "Rich is required for `kind='table'`. "
            "Install it with `pip install rich` (or `pip install 'lofo-importance[all]'`)."
        ) from exc

    df = importance_df.sort_values("importance_mean", ascending=False).copy()
    lofo_score_cols = [col for col in df.columns if col.startswith("val_imp")]

    table = Table(title="LOFO Feature Importance", show_lines=False)
    table.add_column("Feature", style="bold")
    table.add_column("Importance (mean ± std)", justify="right", no_wrap=True)
    if lofo_score_cols:
        table.add_column("Folds (min / med / max)", justify="right", style="dim", no_wrap=True)

    for _, row in df.iterrows():
        mean_val = float(row["importance_mean"])
        std_val = float(row["importance_std"])
        style = "green" if mean_val > 0 else "red"
        score_text = Text(f"{mean_val:+.5f} ± {std_val:.5f}", style=style)

        if lofo_score_cols:
            fold_vals = row[lofo_score_cols].astype(float)
            folds_str = f"{fold_vals.min():+.4f} / {fold_vals.median():+.4f} / {fold_vals.max():+.4f}"
            table.add_row(str(row["feature"]), score_text, folds_str)
        else:
            table.add_row(str(row["feature"]), score_text)

    console = Console()
    if not console.is_jupyter:
        console.print(table)
    return table


def plot_importance(
    importance_df: pd.DataFrame,
    figsize: tuple[int | float, int | float] = (8, 8),
    kind: PlotKind = "default",
) -> Any:
    """Plot feature importance.

    Parameters
    ----------
    importance_df : pandas.DataFrame
        Output dataframe from LOFO/FLOFO ``get_importance``.
    figsize : tuple of (float, float), optional
        Figure size in inches. Ignored for ``kind="table"``.
    kind : {"default", "box", "table"}, optional
        Plot type: ``"default"`` (mean ± std bar plot), ``"box"`` (per-fold distribution),
        or ``"table"`` (Rich summary table).

    Returns
    -------
    Any
        Matplotlib ``Axes`` or Rich ``Table``.
    """
    available_kinds = {"default", "box", "table"}
    if kind not in available_kinds:
        warnings.warn(f"{kind} not in {available_kinds}. Setting to default")
        kind = "default"

    if kind == "table":
        return _plot_table(importance_df)

    return _plot_matplotlib(importance_df, figsize=figsize, kind=kind)
