"""Model evaluation functions for the pitcher level classifier."""

import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from sklearn.metrics import (
    balanced_accuracy_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

from ..config import TARGET_MAPPING, REPORTS_DIR


def _score_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric: str,
    beta: float,
) -> float:
    """Compute the chosen tuning metric for a set of binary predictions."""
    if metric == "balanced_accuracy":
        return balanced_accuracy_score(y_true, y_pred)
    if metric == "f1":
        return f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    if metric == "fbeta":
        return fbeta_score(y_true, y_pred, beta=beta, pos_label=1, zero_division=0)
    raise ValueError(
        f"Unknown metric '{metric}'. Use 'balanced_accuracy', 'f1', or 'fbeta'."
    )


def tune_threshold(
    y_true,
    y_prob,
    metric: str = "balanced_accuracy",
    beta: float = 2.0,
) -> Tuple[float, float]:
    """
    Find the decision threshold that maximizes a metric.

    The default 0.5 cutoff is a poor operating point under heavy class
    imbalance: a model can rank professionals correctly (high ROC AUC) yet
    never cross 0.5, giving zero recall on the minority class. This searches
    candidate thresholds and returns the one that maximizes ``metric``.

    IMPORTANT: only call this on held-out / out-of-fold probabilities, never
    on a model's predictions for its own training data (those are
    over-separated and yield an over-optimistic threshold).

    Parameters
    ----------
    y_true : array-like
        True binary labels (1 = professional, 0 = amateur).
    y_prob : array-like
        Predicted probabilities for the positive (professional) class.
    metric : str, default="balanced_accuracy"
        Metric to maximize. One of "balanced_accuracy", "f1", "fbeta".
    beta : float, default=2.0
        Beta for the "fbeta" metric (>1 favors recall).

    Returns
    -------
    best_threshold : float
        Threshold that maximizes the metric.
    best_score : float
        Metric value at the best threshold.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # Candidate thresholds: every distinct probability value. Predicting
    # ``y_prob >= t`` at each of these covers all achievable label splits.
    candidates = np.unique(y_prob)

    best_threshold, best_score = 0.5, -np.inf
    for t in candidates:
        y_pred = (y_prob >= t).astype(int)
        score = _score_at_threshold(y_true, y_pred, metric, beta)
        if score > best_score:
            best_score, best_threshold = score, float(t)

    return best_threshold, float(best_score)


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    """
    Evaluate a model on test data.

    Parameters
    ----------
    model : estimator
        Trained model.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        Test target variable.

    Returns
    -------
    dict
        Dictionary of evaluation metrics.
    """
    y_pred = model.predict(X_test)

    # Get probability predictions if available
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
    else:
        roc_auc = None

    metrics = {
        "balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_professional": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "recall_professional": recall_score(y_test, y_pred, pos_label=1, zero_division=0),
        "f1_professional": f1_score(y_test, y_pred, pos_label=1, zero_division=0),
        "precision_amateur": precision_score(y_test, y_pred, pos_label=0, zero_division=0),
        "recall_amateur": recall_score(y_test, y_pred, pos_label=0, zero_division=0),
        "f1_amateur": f1_score(y_test, y_pred, pos_label=0, zero_division=0),
    }

    if roc_auc is not None:
        metrics["roc_auc"] = roc_auc

    return metrics


def get_confusion_matrix(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    normalize: str = "true",
) -> np.ndarray:
    """
    Get confusion matrix for a model.

    Parameters
    ----------
    model : estimator
        Trained model.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        Test target variable.
    normalize : str, default="true"
        Normalization mode. Options: "true", "pred", "all", None.

    Returns
    -------
    np.ndarray
        Confusion matrix.
    """
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred, normalize=normalize)


def generate_classification_report(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    target_names: Optional[List[str]] = None,
    output_dict: bool = False,
) -> str | Dict:
    """
    Generate a classification report.

    Parameters
    ----------
    model : estimator
        Trained model.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        Test target variable.
    target_names : list of str, optional
        Names for target classes. Defaults to ["amateur", "professional"].
    output_dict : bool, default=False
        Whether to return as dictionary instead of string.

    Returns
    -------
    str or dict
        Classification report.
    """
    if target_names is None:
        target_names = ["amateur", "professional"]

    y_pred = model.predict(X_test)

    return classification_report(
        y_test, y_pred,
        target_names=target_names,
        output_dict=output_dict,
    )


def compare_models(
    models: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Compare multiple models on test data.

    Parameters
    ----------
    models : dict
        Dictionary mapping model names to trained models or
        dictionaries with 'model' key.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        Test target variable.

    Returns
    -------
    pd.DataFrame
        Comparison table with metrics for each model.
    """
    results = []

    for name, model_data in models.items():
        # Handle both raw models and dicts with 'model' key
        if isinstance(model_data, dict):
            model = model_data["model"]
            cv_results = model_data.get("cv_results", {})
        else:
            model = model_data
            cv_results = {}

        metrics = evaluate_model(model, X_test, y_test)

        row = {
            "model": name,
            **metrics,
        }

        # Add CV results if available
        if cv_results:
            row["cv_mean"] = cv_results.get("mean_score", np.nan)
            row["cv_std"] = cv_results.get("std_score", np.nan)

        results.append(row)

    df = pd.DataFrame(results)

    # Reorder columns for readability
    col_order = [
        "model", "balanced_accuracy", "accuracy",
        "precision_professional", "recall_professional", "f1_professional",
        "precision_amateur", "recall_amateur", "f1_amateur",
    ]
    if "roc_auc" in df.columns:
        col_order.append("roc_auc")
    if "cv_mean" in df.columns:
        col_order.extend(["cv_mean", "cv_std"])

    return df[[c for c in col_order if c in df.columns]]


def save_classification_report(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    path: Optional[str] = None,
) -> str:
    """
    Save classification report to a text file.

    Parameters
    ----------
    model : estimator
        Trained model.
    X_test : pd.DataFrame
        Test feature matrix.
    y_test : pd.Series
        Test target variable.
    model_name : str
        Name of the model for the filename.
    path : str, optional
        Directory to save the report. Uses default reports directory if not provided.

    Returns
    -------
    str
        Path to the saved report file.
    """
    if path is None:
        path = REPORTS_DIR

    report = generate_classification_report(model, X_test, y_test)
    metrics = evaluate_model(model, X_test, y_test)

    filepath = path / f"{model_name}_report.txt"

    with open(filepath, "w") as f:
        f.write(f"Classification Report: {model_name}\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
        f.write("\n\nAdditional Metrics:\n")
        f.write("-" * 30 + "\n")
        for metric, value in metrics.items():
            f.write(f"{metric}: {value:.4f}\n")

    return str(filepath)
