"""Visualization functions for the pitcher level classifier."""

import numpy as np
import pandas as pd
from typing import Optional, List
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from ..config import FIGURES_DIR


def save_figure(fig: plt.Figure, filename: str, path: Optional[Path] = None, dpi: int = 150) -> str:
    """
    Save a matplotlib figure to disk.

    Parameters
    ----------
    fig : plt.Figure
        Matplotlib figure to save.
    filename : str
        Name for the saved file (with or without extension).
    path : Path, optional
        Directory to save the figure. Uses default figures directory if not provided.
    dpi : int, default=150
        Resolution for the saved figure.

    Returns
    -------
    str
        Path to the saved figure.
    """
    if path is None:
        path = FIGURES_DIR

    if not filename.endswith(".png"):
        filename = f"{filename}.png"

    filepath = path / filename
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight", facecolor="white")

    return str(filepath)


def plot_feature_importance(
    importance_df: pd.DataFrame,
    n_features: int = 20,
    title: str = "Top Feature Importances",
    importance_col: Optional[str] = None,
    figsize: tuple = (10, 8),
    color: str = "#2E86AB",
) -> plt.Figure:
    """
    Create horizontal bar chart of feature importances.

    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame with feature importances.
    n_features : int, default=20
        Number of top features to display.
    title : str, default="Top Feature Importances"
        Plot title.
    importance_col : str, optional
        Name of the importance column. Auto-detected if not provided.
    figsize : tuple, default=(10, 8)
        Figure size.
    color : str, default="#2E86AB"
        Bar color.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    if importance_col is None:
        possible_cols = ["importance", "importance_mean", "abs_coefficient", "mean_abs_shap"]
        for col in possible_cols:
            if col in importance_df.columns:
                importance_col = col
                break

    # Get top N features
    plot_df = importance_df.head(n_features).copy()

    fig, ax = plt.subplots(figsize=figsize)

    # Create horizontal bar chart (reversed order for top at top)
    y_pos = range(len(plot_df))
    bars = ax.barh(y_pos, plot_df[importance_col].values[::-1], color=color)

    # Set labels
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot_df["feature"].values[::-1])
    ax.set_xlabel("Importance")
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Add value labels on bars
    for bar, val in zip(bars, plot_df[importance_col].values[::-1]):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=9)

    plt.tight_layout()

    return fig


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    title: str = "Confusion Matrix",
    figsize: tuple = (8, 6),
    cmap: str = "Blues",
    normalize: bool = True,
) -> plt.Figure:
    """
    Create heatmap visualization of confusion matrix.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix (2x2 for binary classification).
    class_names : list of str, optional
        Names for classes. Defaults to ["Amateur", "Professional"].
    title : str, default="Confusion Matrix"
        Plot title.
    figsize : tuple, default=(8, 6)
        Figure size.
    cmap : str, default="Blues"
        Colormap for heatmap.
    normalize : bool, default=True
        Whether the confusion matrix is normalized.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    if class_names is None:
        class_names = ["Amateur", "Professional"]

    fig, ax = plt.subplots(figsize=figsize)

    # Create heatmap
    fmt = ".2f" if normalize else "d"
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap=cmap,
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar_kws={"label": "Proportion" if normalize else "Count"}
    )

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")

    plt.tight_layout()

    return fig


def plot_class_distribution(
    y: pd.Series,
    class_names: Optional[List[str]] = None,
    title: str = "Class Distribution",
    figsize: tuple = (8, 5),
    colors: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create bar chart showing class distribution.

    Parameters
    ----------
    y : pd.Series
        Target variable.
    class_names : list of str, optional
        Names for classes. Defaults to ["Amateur", "Professional"].
    title : str, default="Class Distribution"
        Plot title.
    figsize : tuple, default=(8, 5)
        Figure size.
    colors : list of str, optional
        Colors for each class.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    if class_names is None:
        class_names = ["Amateur", "Professional"]
    if colors is None:
        colors = ["#A8DADC", "#E63946"]

    counts = y.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=figsize)

    bars = ax.bar(class_names, counts.values, color=colors, edgecolor="black")

    # Add count and percentage labels
    total = counts.sum()
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                f"{count}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11)

    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, max(counts.values) * 1.2)

    plt.tight_layout()

    return fig


def plot_cv_scores(
    cv_results: dict,
    model_name: str = "Model",
    title: Optional[str] = None,
    figsize: tuple = (8, 5),
    color: str = "#2E86AB",
) -> plt.Figure:
    """
    Create bar chart of cross-validation fold scores.

    Parameters
    ----------
    cv_results : dict
        Dictionary with 'cv_scores' key containing array of fold scores.
    model_name : str, default="Model"
        Name of the model for labeling.
    title : str, optional
        Plot title. Auto-generated if not provided.
    figsize : tuple, default=(8, 5)
        Figure size.
    color : str, default="#2E86AB"
        Bar color.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    scores = cv_results["cv_scores"]
    mean_score = cv_results["mean_score"]
    std_score = cv_results["std_score"]

    if title is None:
        title = f"{model_name} Cross-Validation Scores"

    fig, ax = plt.subplots(figsize=figsize)

    folds = range(1, len(scores) + 1)
    bars = ax.bar(folds, scores, color=color, edgecolor="black", alpha=0.8)

    # Add mean line
    ax.axhline(y=mean_score, color="#E63946", linestyle="--", linewidth=2,
               label=f"Mean: {mean_score:.3f} (+/- {std_score:.3f})")

    # Add score labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{score:.3f}", ha="center", va="bottom", fontsize=10)

    ax.set_xlabel("Fold", fontsize=12)
    ax.set_ylabel("Balanced Accuracy", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xticks(folds)
    ax.legend(loc="lower right")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()

    return fig


def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "balanced_accuracy",
    title: str = "Model Comparison",
    figsize: tuple = (10, 6),
    colors: Optional[List[str]] = None,
) -> plt.Figure:
    """
    Create bar chart comparing models on a metric.

    Parameters
    ----------
    comparison_df : pd.DataFrame
        DataFrame from compare_models function.
    metric : str, default="balanced_accuracy"
        Metric to compare.
    title : str, default="Model Comparison"
        Plot title.
    figsize : tuple, default=(10, 6)
        Figure size.
    colors : list of str, optional
        Colors for each model.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    if colors is None:
        colors = ["#2E86AB", "#A23B72", "#F18F01"]

    fig, ax = plt.subplots(figsize=figsize)

    models = comparison_df["model"].values
    values = comparison_df[metric].values

    x_pos = range(len(models))
    bars = ax.bar(x_pos, values, color=colors[:len(models)], edgecolor="black")

    # Add CV error bars if available
    if "cv_std" in comparison_df.columns:
        cv_std = comparison_df["cv_std"].values
        ax.errorbar(x_pos, values, yerr=cv_std, fmt="none", color="black", capsize=5)

    # Add value labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, fontsize=11)
    ax.set_ylabel(metric.replace("_", " ").title(), fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylim(0, 1.1)

    plt.tight_layout()

    return fig


def plot_shap_summary(
    shap_values,
    X: pd.DataFrame,
    max_display: int = 20,
    title: str = "SHAP Feature Importance",
) -> plt.Figure:
    """
    Create SHAP summary plot.

    Parameters
    ----------
    shap_values : array-like
        SHAP values from get_shap_values function.
    X : pd.DataFrame
        Feature matrix.
    max_display : int, default=20
        Maximum number of features to display.
    title : str, default="SHAP Feature Importance"
        Plot title.

    Returns
    -------
    plt.Figure
        Matplotlib figure.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("shap is not installed. Install with: pip install shap")

    fig, ax = plt.subplots(figsize=(10, 8))

    # Handle different SHAP value formats
    if isinstance(shap_values, list):
        vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        vals = shap_values

    shap.summary_plot(vals, X, max_display=max_display, show=False)
    plt.title(title, fontsize=14, fontweight="bold")

    return plt.gcf()
