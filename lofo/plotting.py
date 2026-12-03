from __future__ import annotations

import inspect
import warnings
from typing import Any, Literal, get_args

import pandas as pd

PlotKind = Literal["default", "box", "table"]
AVAILABLE_KINDS = set(get_args(PlotKind))


def _missing_dependency_error(package: str, purpose: str) -> ImportError:
    return ImportError(
        f"{package.capitalize()} is required for {purpose}. "
        f"Install it with `pip install {package}` (or `pip install 'lofo-importance[all]'`)."
    )


def _get_fold_score_cols(importance_df: pd.DataFrame) -> list[str]:
    return [col for col in importance_df.columns if col.startswith("val_imp")]


def _importance_color(mean_importance: float) -> str:
    return "green" if mean_importance > 0 else "red"


def _plot_matplotlib(
    importance_df: pd.DataFrame,
    figsize: tuple[int | float, int | float],
    kind: Literal["default", "box"],
) -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise _missing_dependency_error("matplotlib", "plotting") from exc

    df = importance_df.sort_values("importance_mean", ascending=True)

    if kind == "default":
        colors = [_importance_color(val) for val in df["importance_mean"]]
        return df.plot(
            x="feature",
            y="importance_mean",
            xerr="importance_std",
            kind="barh",
            color=colors,
            figsize=figsize,
        )

    lofo_score_cols = _get_fold_score_cols(df)
    features = df["feature"].tolist()
    values = list(df[lofo_score_cols].astype(float).to_numpy())

    _, ax = plt.subplots(figsize=figsize)
    bp_params = inspect.signature(ax.boxplot).parameters
    orientation_kwargs = {"orientation": "horizontal"} if "orientation" in bp_params else {"vert": False}
    label_kwargs = {"tick_labels": features} if "tick_labels" in bp_params else {"labels": features}

    ax.boxplot(values, **orientation_kwargs, **label_kwargs)
    ax.grid(True)
    return ax


def _plot_table(importance_df: pd.DataFrame) -> Any:
    try:
        from rich.console import Console
        from rich.table import Table
        from rich.text import Text
    except ImportError as exc:
        raise _missing_dependency_error("rich", "`kind='table'`") from exc

    df = importance_df.sort_values("importance_mean", ascending=False)
    lofo_score_cols = _get_fold_score_cols(df)

    table = Table(title="LOFO Feature Importance", show_lines=False)
    table.add_column("Feature", style="bold")
    table.add_column("Importance (mean ± std)", justify="right", no_wrap=True)
    if lofo_score_cols:
        table.add_column("Folds (min / med / max)", justify="right", style="dim", no_wrap=True)

    for _, row in df.iterrows():
        mean_val = float(row["importance_mean"])
        std_val = float(row["importance_std"])
        score_text = Text(f"{mean_val:+.5f} ± {std_val:.5f}", style=_importance_color(mean_val))

        extra_cells = []
        if lofo_score_cols:
            fold_vals = row[lofo_score_cols].astype(float)
            extra_cells.append(f"{fold_vals.min():+.4f} / {fold_vals.median():+.4f} / {fold_vals.max():+.4f}")
        table.add_row(str(row["feature"]), score_text, *extra_cells)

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
    if kind not in AVAILABLE_KINDS:
        warnings.warn(f"{kind} not in {AVAILABLE_KINDS}. Setting to default")
        kind = "default"

    if kind == "table":
        return _plot_table(importance_df)

    return _plot_matplotlib(importance_df, figsize=figsize, kind=kind)
