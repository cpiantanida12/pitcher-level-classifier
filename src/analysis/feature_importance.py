"""Feature importance analysis for the pitcher level classifier."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestClassifier

from ..config import RANDOM_SEED


def get_rf_importance(
    model: RandomForestClassifier,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Get Random Forest feature importances.

    Parameters
    ----------
    model : RandomForestClassifier
        Trained Random Forest model.
    feature_names : list of str
        Names of features.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature names and importances, sorted by importance.
    """
    importances = model.feature_importances_

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    })

    df = df.sort_values("importance", ascending=False).reset_index(drop=True)

    return df


def get_logistic_coefficients(
    model,
    feature_names: List[str],
) -> pd.DataFrame:
    """
    Get Logistic Regression coefficients.

    Parameters
    ----------
    model : LogisticRegression
        Trained Logistic Regression model.
    feature_names : list of str
        Names of features.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature names, coefficients, and absolute values,
        sorted by absolute coefficient value.
    """
    coefficients = model.coef_[0]

    df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients),
    })

    df = df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    return df


def get_permutation_importance(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: Optional[List[str]] = None,
    n_repeats: int = 10,
    random_state: int = RANDOM_SEED,
    scoring: str = "balanced_accuracy",
) -> pd.DataFrame:
    """
    Calculate permutation importance for a model.

    Parameters
    ----------
    model : estimator
        Trained model.
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    feature_names : list of str, optional
        Names of features. Uses column names from X if not provided.
    n_repeats : int, default=10
        Number of permutation repeats.
    random_state : int, default=42
        Random seed for reproducibility.
    scoring : str, default="balanced_accuracy"
        Scoring metric.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature names, mean importance, and std,
        sorted by mean importance.
    """
    if feature_names is None:
        feature_names = list(X.columns)

    result = permutation_importance(
        model, X, y,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring=scoring,
        n_jobs=-1,
    )

    df = pd.DataFrame({
        "feature": feature_names,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })

    df = df.sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return df


def get_shap_values(
    model,
    X: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> Tuple[Any, Any]:
    """
    Calculate SHAP values for a model.

    Parameters
    ----------
    model : estimator
        Trained model (works best with tree-based models).
    X : pd.DataFrame
        Feature matrix.
    feature_names : list of str, optional
        Names of features. Uses column names from X if not provided.

    Returns
    -------
    shap_values : np.ndarray
        SHAP values for each sample and feature.
    explainer : shap.Explainer
        SHAP explainer object.

    Raises
    ------
    ImportError
        If shap is not installed.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("shap is not installed. Install with: pip install shap")

    if feature_names is None:
        feature_names = list(X.columns)

    # Use TreeExplainer for tree-based models, otherwise use generic Explainer
    if hasattr(model, "feature_importances_"):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.Explainer(model, X)

    shap_values = explainer.shap_values(X)

    return shap_values, explainer


def get_shap_summary(
    model,
    X: pd.DataFrame,
    feature_names: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Get summary statistics from SHAP values.

    Parameters
    ----------
    model : estimator
        Trained model.
    X : pd.DataFrame
        Feature matrix.
    feature_names : list of str, optional
        Names of features.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature names and mean absolute SHAP values,
        sorted by importance.
    """
    shap_values, _ = get_shap_values(model, X, feature_names)

    if feature_names is None:
        feature_names = list(X.columns)

    # Handle different SHAP value formats
    if isinstance(shap_values, list):
        # For binary classification, use class 1 (professional)
        shap_vals = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_vals = shap_values

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": mean_abs_shap,
    })

    df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    return df


def get_top_features(
    importance_df: pd.DataFrame,
    n_features: int = 20,
    importance_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Get top N most important features.

    Parameters
    ----------
    importance_df : pd.DataFrame
        DataFrame with feature importances from any importance function.
    n_features : int, default=20
        Number of top features to return.
    importance_col : str, optional
        Name of the importance column. Auto-detected if not provided.

    Returns
    -------
    pd.DataFrame
        Top N features by importance.
    """
    if importance_col is None:
        # Auto-detect importance column
        possible_cols = ["importance", "importance_mean", "abs_coefficient", "mean_abs_shap"]
        for col in possible_cols:
            if col in importance_df.columns:
                importance_col = col
                break

        if importance_col is None:
            raise ValueError(
                f"Could not auto-detect importance column. "
                f"Available columns: {list(importance_df.columns)}"
            )

    return importance_df.head(n_features).copy()


def aggregate_feature_importance(
    rf_importance: pd.DataFrame,
    perm_importance: pd.DataFrame,
    lr_coefficients: Optional[pd.DataFrame] = None,
    shap_summary: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Aggregate feature importance from multiple methods.

    Parameters
    ----------
    rf_importance : pd.DataFrame
        Random Forest feature importances.
    perm_importance : pd.DataFrame
        Permutation importances.
    lr_coefficients : pd.DataFrame, optional
        Logistic Regression coefficients.
    shap_summary : pd.DataFrame, optional
        SHAP value summary.

    Returns
    -------
    pd.DataFrame
        Aggregated feature importance with rankings from each method.
    """
    # Start with RF importance
    df = rf_importance[["feature", "importance"]].copy()
    df = df.rename(columns={"importance": "rf_importance"})
    df["rf_rank"] = range(1, len(df) + 1)

    # Add permutation importance
    perm = perm_importance[["feature", "importance_mean"]].copy()
    perm["perm_rank"] = range(1, len(perm) + 1)
    df = df.merge(perm, on="feature", how="left")

    # Add LR coefficients if provided
    if lr_coefficients is not None:
        lr = lr_coefficients[["feature", "abs_coefficient"]].copy()
        lr["lr_rank"] = range(1, len(lr) + 1)
        df = df.merge(lr, on="feature", how="left")

    # Add SHAP summary if provided
    if shap_summary is not None:
        shap = shap_summary[["feature", "mean_abs_shap"]].copy()
        shap["shap_rank"] = range(1, len(shap) + 1)
        df = df.merge(shap, on="feature", how="left")

    # Calculate average rank
    rank_cols = [c for c in df.columns if c.endswith("_rank")]
    df["avg_rank"] = df[rank_cols].mean(axis=1)

    # Sort by average rank
    df = df.sort_values("avg_rank").reset_index(drop=True)

    return df
