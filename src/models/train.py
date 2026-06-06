"""Model training functions for the pitcher level classifier."""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, Tuple, Callable
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import balanced_accuracy_score, recall_score, roc_auc_score
import joblib

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from ..config import RANDOM_SEED, CV_FOLDS, MODELS_DIR
from .evaluate import tune_threshold


def get_cv_splitter(n_splits: int = CV_FOLDS) -> StratifiedGroupKFold:
    """
    Get cross-validation splitter that respects athlete groups.

    Uses StratifiedGroupKFold to:
    1. Prevent athlete leakage (no athlete in both train and validation)
    2. Maintain class ratio in each fold

    Parameters
    ----------
    n_splits : int, default=5
        Number of cross-validation folds.

    Returns
    -------
    StratifiedGroupKFold
        Configured CV splitter.
    """
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
    **kwargs,
) -> LogisticRegression:
    """
    Train a Logistic Regression model.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    y_train : pd.Series
        Training target variable.
    random_state : int, default=42
        Random seed for reproducibility.
    **kwargs
        Additional arguments passed to LogisticRegression.

    Returns
    -------
    LogisticRegression
        Trained model.
    """
    default_params = {
        "class_weight": "balanced",
        "max_iter": 1000,
        "random_state": random_state,
        "solver": "lbfgs",
    }
    default_params.update(kwargs)

    model = LogisticRegression(**default_params)
    model.fit(X_train, y_train)

    return model


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
    **kwargs,
) -> RandomForestClassifier:
    """
    Train a Random Forest model.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    y_train : pd.Series
        Training target variable.
    random_state : int, default=42
        Random seed for reproducibility.
    **kwargs
        Additional arguments passed to RandomForestClassifier.

    Returns
    -------
    RandomForestClassifier
        Trained model.
    """
    default_params = {
        "n_estimators": 100,
        "class_weight": "balanced",
        "random_state": random_state,
        "n_jobs": -1,
        "max_depth": 10,
        "min_samples_leaf": 5,
    }
    default_params.update(kwargs)

    model = RandomForestClassifier(**default_params)
    model.fit(X_train, y_train)

    return model


def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_SEED,
    **kwargs,
) -> "XGBClassifier":
    """
    Train an XGBoost model.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    y_train : pd.Series
        Training target variable.
    random_state : int, default=42
        Random seed for reproducibility.
    **kwargs
        Additional arguments passed to XGBClassifier.

    Returns
    -------
    XGBClassifier
        Trained model.

    Raises
    ------
    ImportError
        If xgboost is not installed.
    """
    if not XGBOOST_AVAILABLE:
        raise ImportError("xgboost is not installed. Install with: pip install xgboost")

    # Calculate scale_pos_weight for imbalanced classes
    n_negative = (y_train == 0).sum()
    n_positive = (y_train == 1).sum()
    scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0

    default_params = {
        "n_estimators": 100,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_state,
        "max_depth": 5,
        "learning_rate": 0.1,
        "eval_metric": "logloss",
    }
    default_params.update(kwargs)

    model = XGBClassifier(**default_params)
    model.fit(X_train, y_train)

    return model


def cross_validate_model(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    cv: Optional[StratifiedGroupKFold] = None,
    scoring: str = "balanced_accuracy",
) -> Dict[str, Any]:
    """
    Perform cross-validation with group awareness.

    Parameters
    ----------
    model : estimator
        Scikit-learn compatible model.
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target variable.
    groups : pd.Series
        Athlete IDs for grouping.
    cv : StratifiedGroupKFold, optional
        Cross-validation splitter. Uses default if not provided.
    scoring : str, default="balanced_accuracy"
        Scoring metric.

    Returns
    -------
    dict
        Dictionary with cv_scores, mean_score, and std_score.
    """
    if cv is None:
        cv = get_cv_splitter()

    scores = cross_val_score(model, X, y, groups=groups, cv=cv, scoring=scoring)

    return {
        "cv_scores": scores,
        "mean_score": scores.mean(),
        "std_score": scores.std(),
    }


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Dict[str, Any]]:
    """
    Train all models and perform cross-validation.

    Parameters
    ----------
    X_train : pd.DataFrame
        Training feature matrix.
    y_train : pd.Series
        Training target variable.
    groups_train : pd.Series
        Athlete IDs for grouping.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    dict
        Dictionary with model names as keys, each containing:
        - model: Trained model
        - cv_results: Cross-validation results
    """
    results = {}

    # Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train, random_state)
    lr_cv = cross_validate_model(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state),
        X_train, y_train, groups_train
    )
    results["logistic_regression"] = {"model": lr_model, "cv_results": lr_cv}

    # Random Forest
    rf_model = train_random_forest(X_train, y_train, random_state)
    rf_cv = cross_validate_model(
        RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=random_state,
            max_depth=10, min_samples_leaf=5
        ),
        X_train, y_train, groups_train
    )
    results["random_forest"] = {"model": rf_model, "cv_results": rf_cv}

    # XGBoost
    if XGBOOST_AVAILABLE:
        xgb_model = train_xgboost(X_train, y_train, random_state)
        n_negative = (y_train == 0).sum()
        n_positive = (y_train == 1).sum()
        scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0
        xgb_cv = cross_validate_model(
            XGBClassifier(
                n_estimators=100, scale_pos_weight=scale_pos_weight,
                random_state=random_state, max_depth=5, learning_rate=0.1, eval_metric="logloss"
            ),
            X_train, y_train, groups_train
        )
        results["xgboost"] = {"model": xgb_model, "cv_results": xgb_cv}

    return results


# ---------------------------------------------------------------------------
# Repeated cross-validation with threshold tuning
#
# This is the project's headline evaluation. Preprocessing lives inside the
# Pipeline so the imputer/scaler are refit on each fold's training split (no
# leakage from validation rows). With only 6 professional athletes a single
# held-out test split is too small to trust, so we report repeated grouped CV
# instead. See README "Key Technical Decisions".
# ---------------------------------------------------------------------------


def make_pipeline(estimator) -> Pipeline:
    """
    Wrap a classifier with median imputation and robust scaling.

    Bundling preprocessing into the estimator means it is refit within each
    CV fold, which prevents validation-fold statistics from leaking into the
    fitted scaler/imputer.

    Parameters
    ----------
    estimator : sklearn classifier
        The model to place at the end of the pipeline.

    Returns
    -------
    Pipeline
        imputer -> scaler -> estimator.
    """
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            ("model", estimator),
        ]
    )


def get_estimators(
    y: Optional[pd.Series] = None,
    random_state: int = RANDOM_SEED,
) -> Dict[str, Pipeline]:
    """
    Build the set of unfitted model pipelines to evaluate.

    Parameters
    ----------
    y : pd.Series, optional
        Target vector, used to set XGBoost's ``scale_pos_weight`` from the
        class ratio. If omitted, scale_pos_weight defaults to 1.0.
    random_state : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    dict
        Mapping of model name to an unfitted Pipeline.
    """
    estimators: Dict[str, Pipeline] = {
        "logistic_regression": make_pipeline(
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
                solver="lbfgs",
            )
        ),
        "random_forest": make_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
                max_depth=10,
                min_samples_leaf=5,
            )
        ),
    }

    if XGBOOST_AVAILABLE:
        scale_pos_weight = 1.0
        if y is not None:
            n_negative = (y == 0).sum()
            n_positive = (y == 1).sum()
            scale_pos_weight = n_negative / n_positive if n_positive > 0 else 1.0
        estimators["xgboost"] = make_pipeline(
            XGBClassifier(
                n_estimators=100,
                scale_pos_weight=scale_pos_weight,
                random_state=random_state,
                max_depth=5,
                learning_rate=0.1,
                eval_metric="logloss",
            )
        )

    return estimators


def repeated_grouped_cv(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    n_splits: int = 3,
    n_repeats: int = 15,
    random_state: int = RANDOM_SEED,
    metric: str = "balanced_accuracy",
) -> Dict[str, Any]:
    """
    Repeated stratified group K-fold CV with per-repeat threshold tuning.

    For each repeat the athletes are partitioned into ``n_splits`` stratified
    group folds (no athlete in both train and validation; class ratio
    preserved). Every pitch receives one out-of-fold (OOF) predicted
    probability. The decision threshold that maximizes ``metric`` on the
    pooled OOF probabilities is selected, and the repeat is scored at that
    threshold. Repeating with different partitions averages out the large
    variance caused by having only a handful of professional athletes.

    Note: the threshold is tuned on the same OOF predictions that are scored
    (single-layer). Because only one scalar is tuned, the resulting optimism
    is small; a fully nested estimate would be unbiased but far noisier given
    the few professional athletes available.

    Parameters
    ----------
    estimator : sklearn estimator / Pipeline
        Unfitted estimator; cloned for every fold.
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Binary target (1 = professional).
    groups : pd.Series
        Athlete IDs for grouping.
    n_splits : int, default=3
        Folds per repeat. 3 keeps >=2 professional athletes per fold.
    n_repeats : int, default=15
        Number of independent CV partitions.
    random_state : int, default=42
        Base seed; repeat ``i`` uses ``random_state + i``.
    metric : str, default="balanced_accuracy"
        Metric the threshold is tuned to maximize.

    Returns
    -------
    dict
        Per-repeat arrays and aggregate mean/std for ROC AUC, balanced
        accuracy at 0.5, balanced accuracy at the tuned threshold, recall for
        each class, and the tuned threshold.
    """
    y_arr = np.asarray(y)

    auc, ba_default, ba_tuned = [], [], []
    recall_pro, recall_amateur, thresholds = [], [], []
    oof_sum = np.zeros(len(y_arr))
    oof_count = np.zeros(len(y_arr))

    for i in range(n_repeats):
        cv = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=random_state + i
        )

        oof_prob = np.full(len(y_arr), np.nan)
        for train_idx, val_idx in cv.split(X, y_arr, groups):
            est = clone(estimator)
            est.fit(X.iloc[train_idx], y_arr[train_idx])
            oof_prob[val_idx] = est.predict_proba(X.iloc[val_idx])[:, 1]

        # Accumulate OOF probabilities across repeats for a stable per-sample
        # estimate (used downstream for confusion matrices / reports).
        oof_sum += oof_prob
        oof_count += 1

        # Every sample is held out exactly once, so all of y is scored here.
        threshold, _ = tune_threshold(y_arr, oof_prob, metric=metric)

        pred_default = (oof_prob >= 0.5).astype(int)
        pred_tuned = (oof_prob >= threshold).astype(int)

        auc.append(roc_auc_score(y_arr, oof_prob))
        ba_default.append(balanced_accuracy_score(y_arr, pred_default))
        ba_tuned.append(balanced_accuracy_score(y_arr, pred_tuned))
        recall_pro.append(recall_score(y_arr, pred_tuned, pos_label=1, zero_division=0))
        recall_amateur.append(
            recall_score(y_arr, pred_tuned, pos_label=0, zero_division=0)
        )
        thresholds.append(threshold)

    def _agg(values):
        arr = np.asarray(values, dtype=float)
        return arr, float(arr.mean()), float(arr.std())

    auc_arr, auc_mean, auc_std = _agg(auc)
    bad_arr, bad_mean, bad_std = _agg(ba_default)
    bat_arr, bat_mean, bat_std = _agg(ba_tuned)
    rp_arr, rp_mean, rp_std = _agg(recall_pro)
    ra_arr, ra_mean, ra_std = _agg(recall_amateur)
    th_arr, th_mean, th_std = _agg(thresholds)

    return {
        "per_repeat": {
            "roc_auc": auc_arr,
            "bal_acc_default": bad_arr,
            "bal_acc_tuned": bat_arr,
            "recall_pro": rp_arr,
            "recall_amateur": ra_arr,
            "threshold": th_arr,
        },
        "oof_prob_mean": oof_sum / np.maximum(oof_count, 1),
        "y_true": y_arr,
        "auc_mean": auc_mean, "auc_std": auc_std,
        "ba_default_mean": bad_mean, "ba_default_std": bad_std,
        "ba_tuned_mean": bat_mean, "ba_tuned_std": bat_std,
        "recall_pro_mean": rp_mean, "recall_pro_std": rp_std,
        "recall_amateur_mean": ra_mean, "recall_amateur_std": ra_std,
        "threshold_mean": th_mean, "threshold_std": th_std,
        "n_splits": n_splits, "n_repeats": n_repeats, "metric": metric,
    }


def compare_models_cv(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series,
    estimators: Optional[Dict[str, Pipeline]] = None,
    n_splits: int = 3,
    n_repeats: int = 15,
    random_state: int = RANDOM_SEED,
    metric: str = "balanced_accuracy",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Evaluate every model with repeated grouped CV and build a summary table.

    Parameters
    ----------
    X, y, groups : pd.DataFrame / pd.Series
        Features, target, and athlete groups.
    estimators : dict, optional
        Name -> unfitted Pipeline. Defaults to :func:`get_estimators`.
    n_splits, n_repeats, random_state, metric
        Passed through to :func:`repeated_grouped_cv`.

    Returns
    -------
    summary : pd.DataFrame
        One row per model with ROC AUC, balanced accuracy at 0.5, balanced
        accuracy at the tuned threshold (with std), per-class recall, and the
        mean tuned threshold.
    details : dict
        Full :func:`repeated_grouped_cv` output per model.
    """
    if estimators is None:
        estimators = get_estimators(y, random_state=random_state)

    rows = []
    details: Dict[str, Any] = {}
    for name, est in estimators.items():
        res = repeated_grouped_cv(
            est, X, y, groups,
            n_splits=n_splits, n_repeats=n_repeats,
            random_state=random_state, metric=metric,
        )
        details[name] = res
        rows.append(
            {
                "model": name,
                "roc_auc": res["auc_mean"],
                "bal_acc_default": res["ba_default_mean"],
                "bal_acc_tuned": res["ba_tuned_mean"],
                "bal_acc_tuned_std": res["ba_tuned_std"],
                "recall_pro": res["recall_pro_mean"],
                "recall_amateur": res["recall_amateur_mean"],
                "threshold": res["threshold_mean"],
            }
        )

    summary = pd.DataFrame(rows).sort_values("bal_acc_tuned", ascending=False)
    return summary.reset_index(drop=True), details


def fit_final_models(
    X: pd.DataFrame,
    y: pd.Series,
    estimators: Optional[Dict[str, Pipeline]] = None,
    random_state: int = RANDOM_SEED,
    save: bool = True,
) -> Dict[str, Pipeline]:
    """
    Fit each model on the full dataset and (optionally) save it.

    With no held-out test split, the deployable artifact is trained on all
    available data. These fitted pipelines are also what feed feature-
    importance analysis.

    Parameters
    ----------
    X, y : pd.DataFrame / pd.Series
        Full feature matrix and target.
    estimators : dict, optional
        Name -> unfitted Pipeline. Defaults to :func:`get_estimators`.
    random_state : int, default=42
        Random seed.
    save : bool, default=True
        Whether to persist each fitted pipeline to ``MODELS_DIR``.

    Returns
    -------
    dict
        Name -> fitted Pipeline.
    """
    if estimators is None:
        estimators = get_estimators(y, random_state=random_state)

    fitted: Dict[str, Pipeline] = {}
    for name, est in estimators.items():
        model = clone(est)
        model.fit(X, y)
        fitted[name] = model
        if save:
            save_model(model, f"{name}_final")

    return fitted


def save_model(model, name: str, path: Optional[str] = None) -> str:
    """
    Save a trained model to disk.

    Parameters
    ----------
    model : estimator
        Trained model to save.
    name : str
        Name for the saved model file.
    path : str, optional
        Directory to save the model. Uses default models directory if not provided.

    Returns
    -------
    str
        Path to the saved model file.
    """
    if path is None:
        path = MODELS_DIR

    filepath = path / f"{name}.joblib"
    joblib.dump(model, filepath)

    return str(filepath)


def load_model(name: str, path: Optional[str] = None):
    """
    Load a trained model from disk.

    Parameters
    ----------
    name : str
        Name of the saved model file.
    path : str, optional
        Directory containing the model. Uses default models directory if not provided.

    Returns
    -------
    estimator
        Loaded model.
    """
    if path is None:
        path = MODELS_DIR

    filepath = path / f"{name}.joblib"
    return joblib.load(filepath)
